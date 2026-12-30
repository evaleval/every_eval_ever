"""Convert MathArena's published model outputs to the EvalEval schema.

Data source:
- MathArena: https://matharena.ai, code at https://github.com/eth-sri/matharena (MIT)
- One Hugging Face dataset per competition, ``MathArena/<competition>_outputs``,
  with every attempt of every model: the problem, the model's answer, whether
  it was correct (final-answer competitions) or the points a judge gave it
  (proof competitions), tokens and cost. Licences differ per dataset and are
  read from each dataset card.
- Model and competition configs from the code repository at a pinned commit:
  the model's API id, display name, release date, creator and whether its
  weights are open, and the competition's date.

MathArena runs each model several times (usually four) on every problem of a
competition held after the model's training data was collected, and ranks by
the mean over problems of each problem's mean score across attempts.
matharena.ai shows that with a 95% interval of 1.96 binomial standard errors
over the attempts. This adapter
recomputes both from the outputs, so every record matches the site.

Each (competition, model configuration) becomes one ``EvaluationLog`` with one
result. A model that did not attempt every problem is reported as a failure:
matharena.ai fills such gaps with item-response-theory estimates that are not
in the outputs. Training splits are skipped.

Usage:
    uv run python -m every_eval_ever.adapters.matharena.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationArgs,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataHf,
    SourceMetadata,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    fetch_json,
    get_developer,
    raw_capture,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod

HF_AUTHOR = 'MathArena'
REPO = 'eth-sri/matharena'
REPO_URL = f'https://github.com/{REPO}'
SITE_URL = 'https://matharena.ai'
PAPER_URL = 'https://arxiv.org/abs/2505.23281'

#: One collection for this source (fields.md §collection).
COLLECTION = 'matharena'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'

#: API backends that run a hosted model; anything else (vllm, custom) may be
#: self-hosted, so the deployment type is left unknown.
HOSTED_APIS = {
    'anthropic',
    'bigmodel',
    'deepseek',
    'deepseek_special',
    'glm',
    'google',
    'openai',
    'openrouter',
    'stepfun',
    'together',
    'xai',
}

#: API names that point at whichever model the provider currently serves; the
#: config's display name says which one MathArena ran.
API_ALIASES = {'deepseek-chat', 'deepseek-reasoner', 'gdm-eval-model-bcn'}
#: Route prefixes in config model names that name a provider, not a developer.
ROUTE_PREFIXES = ('google-ai-studio/', 'models/')
#: Config directories that are a model family rather than a developer.
CONFIG_DIR_DEVELOPER = {'gemini': 'google', 'gemma': 'google', 'llama': 'meta'}

_OUTPUTS = re.compile(rf'^{HF_AUTHOR}/(?P<name>.+)_outputs(?P<suffix>_\w+)?$')


def slugify(value: str) -> str:
    """Lowercase a display name into an id component, keeping dots."""
    return sanitize_filename(value.strip().lower().replace(' ', '-'))


def _details(values: dict[str, Any]) -> dict[str, str]:
    """Stringify a detail map; EEE string-maps reject non-strings."""
    return {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in values.items()
        if value not in (None, '', [])
    }


def competition_name(dataset_id: str) -> str | None:
    """``MathArena/aime_2026_outputs`` -> ``aime_2026``; None for other repos.

    Training splits (``*-training_outputs*``) and variants with a suffix after
    ``_outputs`` are not leaderboard competitions and give None.
    """
    match = _OUTPUTS.match(dataset_id)
    if not match or match.group('suffix'):
        return None
    name = match.group('name')
    if name.endswith('training'):
        return None
    return name


# --------------------------------------------------------------------- fetch


def _aggregate_query(source: str, judges: list[str]) -> str:
    """Per (model configuration, problem): attempts and summed score.

    A proof attempt scores each judge's points over that judge's own maximum,
    averaged over the judges that graded it; an attempt no judge could grade
    counts as zero, as on matharena.ai.
    """
    shares = ', '.join(
        f'points_{judge} / nullif(max_points_{judge}, 0)' for judge in judges
    )
    score = (
        f'coalesce(list_avg([{shares}]), 0)'
        if judges
        else 'coalesce(CAST(correct AS DOUBLE), 0)'
    )
    return f"""
        SELECT model_config, any_value(model_name) AS model_name,
               CAST(problem_idx AS VARCHAR) AS problem,
               count(*) AS attempts,
               count(DISTINCT idx_answer) AS runs,
               sum({score}) AS score_sum,
               sum(coalesce(cost, 0)) AS cost,
               sum(coalesce(output_tokens, 0)) AS output_tokens,
               sum(coalesce(input_tokens, 0)) AS input_tokens
        FROM read_parquet({source!r})
        GROUP BY 1, 3
        ORDER BY 1, 3
    """


def fetch_dataset(api: Any, con: Any, dataset_id: str) -> dict[str, Any]:
    """Aggregate one outputs dataset at its current revision.

    Only the columns the aggregate needs are read, through DuckDB's
    ``hf://`` reader, so the multi-gigabyte message columns never download.
    """
    info = api.dataset_info(dataset_id)
    files = sorted(
        s.rfilename for s in info.siblings if s.rfilename.endswith('.parquet')
    )
    if not files:
        raise ValueError('no parquet files')
    sources = [f'hf://datasets/{dataset_id}@{info.sha}/{f}' for f in files]
    columns = {
        row[0]
        for row in con.execute(
            'DESCRIBE SELECT * FROM read_parquet(?)', [sources[0]]
        ).fetchall()
    }
    graders = sorted(
        column.removeprefix('points_')
        for column in columns
        if column.startswith('points_judge_')
    )
    proof = bool(graders)
    judges = [judge for judge in graders if f'max_points_{judge}' in columns]
    # Proof datasets also have `correct`, which the query would score instead.
    if proof and not judges:
        raise ValueError('no judge has a maximum points column')
    rows = []
    cursor = con.execute(_aggregate_query(sources, judges))
    names = [d[0] for d in cursor.description]
    for values in cursor.fetchall():
        rows.append(dict(zip(names, values)))
    card = info.card_data.to_dict() if info.card_data else {}
    return {
        'dataset_id': dataset_id,
        'revision': info.sha,
        'last_modified': str(info.last_modified)
        if info.last_modified
        else None,
        'license': card.get('license'),
        'kind': 'proof' if proof else 'final_answer',
        'files': files,
        'rows': rows,
    }


def fetch_configs(commit: str) -> dict[str, dict[str, Any]]:
    """Model and competition YAML configs from the repository tarball."""
    import yaml

    url = f'https://codeload.github.com/{REPO}/tar.gz/{commit}'
    with urllib.request.urlopen(url, timeout=120) as response:
        body = response.read()
    models: dict[str, Any] = {}
    competitions: dict[str, Any] = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode='r:gz') as tar:
        for member in tar.getmembers():
            path = member.name.split('/', 1)[-1]
            if not member.isfile() or not path.endswith('.yaml'):
                continue
            for prefix, target in (
                ('configs/models/', models),
                ('configs/competitions/', competitions),
            ):
                if path.startswith(prefix):
                    handle = tar.extractfile(member)
                    if handle is None:
                        continue
                    try:
                        data = yaml.safe_load(handle.read()) or {}
                    except yaml.YAMLError:
                        continue
                    if isinstance(data, dict):
                        target[path[len(prefix) : -len('.yaml')]] = data
    return {'models': models, 'competitions': competitions}


def _github_headers() -> dict[str, str]:
    headers = {'Accept': 'application/vnd.github+json'}
    # Unauthenticated API calls share a 60/hour limit per runner IP.
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        headers['Authorization'] = f'Bearer {token}'
    return headers


def resolve_commit(ref: str) -> str:
    """Resolve a branch, tag or sha of the code repository to a commit sha.

    ``git ls-remote`` answers for branches and tags without touching the
    rate-limited REST API; the API is the fallback (for abbreviated shas, or
    where git is unavailable).
    """
    if re.fullmatch(r'[0-9a-f]{40}', ref):
        return ref
    try:
        listing = subprocess.run(
            [
                'git',
                'ls-remote',
                f'{REPO_URL}.git',
                ref,
                f'refs/tags/{ref}^{{}}',
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        listing = ''
    shas = {}
    for line in listing.splitlines():
        sha, _, name = line.partition('	')
        shas[name] = sha
    for name in (
        f'refs/tags/{ref}^{{}}',
        f'refs/heads/{ref}',
        f'refs/tags/{ref}',
    ):
        if re.fullmatch(r'[0-9a-f]{40}', shas.get(name, '')):
            return shas[name]
    payload = fetch_json(
        f'https://api.github.com/repos/{REPO}/commits/{ref}',
        headers=_github_headers(),
    )
    return require_identity(payload.get('sha'), 'commit sha')


def fetch_snapshot(
    ref: str = 'main', only: list[str] | None = None
) -> dict[str, Any]:
    """Everything the conversion needs, as one JSON-serialisable snapshot."""
    import duckdb
    from huggingface_hub import HfApi

    api = HfApi()
    commit = resolve_commit(ref)
    configs = fetch_configs(commit)
    ids = sorted(
        d.id
        for d in api.list_datasets(author=HF_AUTHOR)
        if competition_name(d.id)
        and (not only or competition_name(d.id) in only)
    )
    con = duckdb.connect()
    datasets, errors = [], []
    for dataset_id in ids:
        try:
            datasets.append(fetch_dataset(api, con, dataset_id))
        except Exception as error:
            errors.append({'dataset_id': dataset_id, 'reason': str(error)})
    snapshot = {
        'repo_commit': commit,
        'retrieved_timestamp': str(time.time()),
        'datasets': datasets,
        'dataset_errors': errors,
        **configs,
    }
    raw_capture.record(
        url=f'https://huggingface.co/{HF_AUTHOR}',
        content=json.dumps(snapshot, default=str).encode('utf-8'),
        content_type='application/json',
    )
    return snapshot


def source_version(snapshot: dict[str, Any]) -> str:
    """A token that changes when any outputs dataset or the configs change."""
    parts = [snapshot['repo_commit']] + [
        f'{d["dataset_id"]}@{d["revision"]}' for d in snapshot['datasets']
    ]
    digest = hashlib.sha256('\n'.join(parts).encode('utf-8')).hexdigest()
    return f'{len(snapshot["datasets"])}:{digest[:16]}'


# ------------------------------------------------------------------- convert


def competition_configs(
    competitions: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Competition configs keyed by the name of their outputs dataset."""
    by_name: dict[str, dict[str, Any]] = {}
    for path, config in competitions.items():
        hf_id = config.get('huggingface_id') or config.get('dataset_path')
        if isinstance(hf_id, str) and hf_id.startswith(f'{HF_AUTHOR}/'):
            by_name.setdefault(
                hf_id.split('/', 1)[1], {**config, '_path': path}
            )
    return by_name


def score_stats(problems: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of the per-problem means and its binomial standard error, in percent.

    This is matharena.ai's score: each problem counts once however many of
    its attempts completed, and the site's 95% interval is
    ``1.96 * sqrt(p * (1 - p) / n)`` over the n attempts, for proof scores
    too. The standard error here is the same quantity without the 1.96.
    """
    attempts = sum(p['attempts'] for p in problems)
    share = sum(p['score_sum'] / p['attempts'] for p in problems) / len(
        problems
    )
    return {
        'score': 100.0 * share,
        'standard_error': 100.0 * math.sqrt(share * (1.0 - share) / attempts),
        'problems': len(problems),
        'attempts': attempts,
        'min_attempts': min(p['attempts'] for p in problems),
        'max_attempts': max(p['attempts'] for p in problems),
        'runs': max(p['runs'] for p in problems),
        'mean_cost_usd': sum(p['cost'] for p in problems) / attempts,
        'mean_output_tokens': sum(p['output_tokens'] for p in problems)
        / attempts,
    }


def model_identity(
    config: dict[str, Any], outputs_name: str | None
) -> tuple[str, str | None]:
    """The model's name and the setting MathArena ran it at.

    Config ``model`` values look like ``gpt-5.5--xhigh`` (setting after a
    double dash), ``qwen/qwen3.5-397b-a17b`` (router path) or ``glm-5``. An
    alias such as ``deepseek-reasoner`` is replaced by the display name
    (``DeepSeek-v3.2``), since the alias has served several models. Without a
    usable config (agent scaffolds, configs not in the repository) the name
    is the one the outputs carry, e.g. ``GPT-6.2 Astra (max)``.
    """
    display = config.get('human_readable_id') or outputs_name or ''
    bracket = re.search(r'\(([^)]*)\)\s*$', display)
    shown = display[: bracket.start()].strip() if bracket else display.strip()
    raw = config.get('model')
    if not isinstance(raw, str) or not raw.strip():
        if not shown:
            raise ValueError('neither the config nor the outputs name a model')
        return shown, bracket.group(1).strip() if bracket else None
    name, _, setting = raw.strip().partition('--')
    for prefix in ROUTE_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
    if bracket:
        setting = setting or bracket.group(1).strip()
    if name in API_ALIASES:
        if not shown:
            raise ValueError(
                f'{raw!r} is an API alias and nothing names the model'
            )
        name = shown
    return name, setting or None


def _metric_config(kind: str) -> MetricConfig:
    if kind == 'proof':
        return MetricConfig(
            evaluation_description=(
                'Mean share of the available points a judge awarded, over '
                'every attempt at every problem'
            ),
            metric_id='matharena.proof_score',
            metric_name='proof score',
            metric_kind='score',
            metric_unit='percent',
            lower_is_better=False,
            score_type=ScoreType.continuous,
            min_score=0.0,
            max_score=100.0,
        )
    return MetricConfig(
        evaluation_description=(
            'Share of attempts whose final answer matched the gold answer, '
            'over every attempt at every problem'
        ),
        metric_id='matharena.accuracy',
        metric_name='accuracy',
        metric_kind='accuracy',
        metric_unit='percent',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0.0,
        max_score=100.0,
    )


_DISABLED_REASONING = frozenset({'none', 'off', 'false', '0'})


def _reasoning_fields(
    config: dict[str, Any],
) -> tuple[bool | None, str | None, str | None]:
    """Extract (reasoning, reasoning_effort, thinking_budget) from model config."""
    reasoning: bool | None = None
    effort: str | None = None
    budget: str | None = None

    val = config.get('reasoning')
    if isinstance(val, bool):
        reasoning = val
    elif isinstance(val, dict):
        if isinstance(val.get('enabled'), bool):
            reasoning = val['enabled']
        elif isinstance(val.get('effort'), str):
            reasoning = val['effort'].strip().lower() not in _DISABLED_REASONING
        elif val:
            reasoning = True
        if val.get('effort') is not None:
            effort = str(val['effort'])
        if val.get('max_tokens') is not None:
            budget = str(val['max_tokens'])

    val = config.get('thinking')
    if isinstance(val, bool) and reasoning is None:
        reasoning = val
    elif isinstance(val, dict):
        kind = val.get('type')
        if isinstance(kind, str) and reasoning is None:
            lower_kind = kind.strip().lower()
            if lower_kind in ('enabled', 'adaptive'):
                reasoning = True
            elif lower_kind == 'disabled':
                reasoning = False
        if budget is None:
            if val.get('budget_tokens') is not None:
                budget = str(val['budget_tokens'])
            elif val.get('thinking_budget') is not None:
                budget = str(val['thinking_budget'])
        if val.get('thinking_level') is not None:
            level = str(val['thinking_level'])
            if effort is None:
                effort = level
            if reasoning is None:
                reasoning = level.strip().lower() not in _DISABLED_REASONING

    val = config.get('reasoning_effort')
    if val is not None:
        if effort is None:
            effort = str(val)
        if reasoning is None:
            reasoning = str(val).strip().lower() not in _DISABLED_REASONING

    val = config.get('model_reasoning_effort')
    if val is not None:
        if effort is None:
            effort = str(val)
        if reasoning is None:
            reasoning = str(val).strip().lower() not in _DISABLED_REASONING

    val = config.get('output_config')
    if isinstance(val, dict) and val.get('effort') is not None:
        out_effort = str(val['effort'])
        if effort is None:
            effort = out_effort
        if reasoning is None:
            reasoning = out_effort.strip().lower() not in _DISABLED_REASONING

    extra = config.get('extra_body')
    if isinstance(extra, dict):
        extra_reasoning, extra_effort, extra_budget = _reasoning_fields(
            {k: v for k, v in extra.items() if k != 'extra_body'}
        )
        if reasoning is None:
            reasoning = extra_reasoning
        if effort is None:
            effort = extra_effort
        if budget is None:
            budget = extra_budget
        kwargs = extra.get('chat_template_kwargs')
        if (
            isinstance(kwargs, dict)
            and isinstance(kwargs.get('enable_thinking'), bool)
            and reasoning is None
        ):
            reasoning = kwargs['enable_thinking']

    return reasoning, effort, budget


def convert_model(
    dataset: dict[str, Any],
    competition: str,
    model_config: str,
    problems: list[dict[str, Any]],
    n_problems: int,
    snapshot: dict[str, Any],
    competition_config: dict[str, Any] | None,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    config = snapshot['models'].get(model_config) or {}
    if len(problems) < n_problems:
        raise ValueError(
            f'attempted {len(problems)} of {n_problems} problems; '
            'matharena.ai estimates the rest, which the outputs do not contain'
        )
    stats = score_stats(problems)
    model_name, setting = model_identity(config, problems[0].get('model_name'))
    other = config.get('other_params') or {}
    creator = other.get('creator')

    config_dir = model_config.split('/', 1)[0] if '/' in model_config else None
    family = get_developer(model_name.lower())
    for fallback in (creator, CONFIG_DIR_DEVELOPER.get(config_dir, config_dir)):
        if family == 'unknown' and fallback:
            family = fallback
    developer = registry.org(family)
    developer_id = developer.canonical_id or family
    if not developer_id or developer_id == 'unknown':
        raise ValueError(f'no developer for {model_name!r}')
    developer_slug = slugify(developer_id)
    model_slug = slugify(model_name.rsplit('/', 1)[-1])
    config_slug = slugify(model_config.replace('/', '__'))

    competition_date = (competition_config or {}).get('date')
    release_date = config.get('date')
    released_after = (
        str(release_date) > str(competition_date)
        if release_date and competition_date
        else None
    )
    evaluation_id = (
        f'{COLLECTION}/{competition}/{config_slug}@{dataset["revision"][:12]}'
    )
    source_data = SourceDataHf(
        dataset_name=competition,
        source_type='hf_dataset',
        hf_repo=dataset['dataset_id'],
        hf_split='train',
        samples_number=n_problems,
        additional_details=_details(
            {
                'revision': dataset['revision'],
                'license': dataset.get('license'),
                'problems_dataset': (competition_config or {}).get(
                    'huggingface_id'
                ),
                'competition_config': (competition_config or {}).get('_path'),
                'competition_date': competition_date,
            }
        ),
    )
    reasoning, reasoning_effort, thinking_budget = _reasoning_fields(config)
    generation_args = GenerationArgs(
        temperature=config.get('temperature'),
        top_p=config.get('top_p'),
        max_tokens=config.get('max_tokens'),
        reasoning=reasoning,
    )
    generation_config = GenerationConfig(
        generation_args=generation_args,
        additional_details=_details(
            {
                'model_config': model_config,
                'model_setting': setting,
                'api': config.get('api'),
                'reasoning_effort': reasoning_effort,
                'thinking_budget': thinking_budget,
            }
        ),
    )
    result = EvaluationResult(
        evaluation_result_id=f'{evaluation_id}#{dataset["kind"]}',
        evaluation_name=f'{COLLECTION}.{competition}',
        source_data=source_data,
        metric_config=_metric_config(dataset['kind']),
        score_details=ScoreDetails(
            score=stats['score'],
            uncertainty=Uncertainty(
                standard_error=StandardError(
                    value=stats['standard_error'],
                    method=(
                        'binomial over all attempts, sqrt(p(1-p)/n); '
                        'matharena.ai shows 1.96 times this as its 95% interval'
                    ),
                ),
                num_samples=stats['attempts'],
            ),
            details=_details(
                {
                    'competition_kind': dataset['kind'],
                    'problems': stats['problems'],
                    'attempts': stats['attempts'],
                    'runs': stats['runs'],
                    'attempts_per_problem': (
                        stats['min_attempts']
                        if stats['min_attempts'] == stats['max_attempts']
                        else f'{stats["min_attempts"]}-{stats["max_attempts"]}'
                    ),
                    'mean_cost_usd_per_attempt': round(
                        stats['mean_cost_usd'], 6
                    ),
                    'mean_output_tokens_per_attempt': round(
                        stats['mean_output_tokens'], 1
                    ),
                    'model_released_after_competition': released_after,
                }
            ),
        ),
        generation_config=generation_config,
    )
    open_weights = other.get('open')
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=snapshot['retrieved_timestamp'],
        source_metadata=SourceMetadata(
            source_name='MathArena',
            source_type='evaluation_run',
            source_organization_name='SRI Lab, ETH Zurich (MathArena)',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'paper': PAPER_URL,
                    'code': REPO_URL,
                    'code_commit': snapshot['repo_commit'],
                    'outputs_license': dataset.get('license'),
                    'outputs_last_modified': dataset.get('last_modified'),
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='matharena',
            version=snapshot['repo_commit'][:12],
            additional_details=_details(
                registry.harness('matharena').provenance('harness')
            ),
        ),
        model_info=ModelInfo(
            name=model_name,
            id=f'{developer_slug}/{model_slug}',
            developer=developer_id,
            additional_details=_details(
                {
                    'display_name': config.get('human_readable_id'),
                    'creator': creator,
                    'release_date': release_date,
                    'deployment_type': (
                        'externally_managed'
                        if config.get('api') in HOSTED_APIS
                        else 'unknown'
                    ),
                    'model_availability': (
                        'open_weights'
                        if open_weights is True
                        else 'closed_weights'
                        if open_weights is False
                        else 'unknown'
                    ),
                    'model_id_verified': 'false',
                    'model_id_source': (
                        'matharena_model_config'
                        if config.get('model')
                        else 'matharena_outputs_model_name'
                    ),
                    **developer.provenance('developer'),
                }
            ),
        ),
        evaluation_results=[result],
    )
    return log, developer_slug, model_slug


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every (competition, model configuration); account for the rest."""
    registry = registry if registry is not None else registry_mod.Registry()
    by_name = competition_configs(snapshot.get('competitions', {}))
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    total = 0
    for error in snapshot.get('dataset_errors', []):
        total += 1
        failures.append(
            SourceRecordFailure(
                source_ref=error['dataset_id'],
                reason=f'could not read the dataset: {error["reason"]}',
            )
        )
    for dataset in snapshot['datasets']:
        competition = competition_name(dataset['dataset_id'])
        if competition is None:
            continue
        n_problems = len({row['problem'] for row in dataset['rows']})
        grouped: dict[str, list[dict[str, Any]]] = {}
        for row in dataset['rows']:
            grouped.setdefault(row['model_config'], []).append(row)
        for model_config, problems in sorted(grouped.items()):
            total += 1
            source_ref = f'{dataset["dataset_id"]} {model_config}'
            try:
                log, developer_slug, model_slug = convert_model(
                    dataset,
                    competition,
                    model_config,
                    problems,
                    n_problems,
                    snapshot,
                    by_name.get(competition),
                    registry,
                )
                outputs.append(
                    EvaluationLogOutput(
                        eval_log=EvaluationLog.model_validate(log.model_dump()),
                        base_dir=output_dir,
                        developer=developer_slug,
                        model_name=model_slug,
                    )
                )
            except Exception as error:
                failures.append(
                    SourceRecordFailure(
                        source_ref=source_ref,
                        reason=str(error),
                        source_record={
                            'dataset_id': dataset['dataset_id'],
                            'revision': dataset['revision'],
                            'model_config': model_config,
                            'model_name': problems[0].get('model_name'),
                            'problems': len(problems),
                        },
                    )
                )
    if not snapshot['datasets']:
        failures.append(
            SourceRecordFailure(
                source_ref=f'huggingface.co/{HF_AUTHOR}',
                reason='no outputs datasets found',
            )
        )
    return SourceConversionResult(
        source_name='MathArena',
        total_records=total,
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and convert MathArena's published model outputs."
    )
    parser.add_argument(
        '--ref',
        default='main',
        help=f'Branch, tag or commit of {REPO} to read configs from.',
    )
    parser.add_argument(
        '--competition',
        action='append',
        help='Only this competition, e.g. aime_2026 (repeatable).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a snapshot written by --save-snapshot instead of fetching.',
    )
    parser.add_argument(
        '--save-snapshot',
        type=Path,
        help='Also write the fetched snapshot here.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help='Write rejected rows and reasons here (default: beside --output-dir).',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep the source spellings.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a token for the current source state and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.input_json is not None:
        snapshot = json.loads(args.input_json.read_text(encoding='utf-8'))
    else:
        snapshot = fetch_snapshot(args.ref, args.competition)
    if args.save_snapshot is not None:
        args.save_snapshot.write_text(
            json.dumps(snapshot, default=str), encoding='utf-8'
        )
    if args.emit_source_version:
        print(source_version(snapshot))
        return 0
    registry = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_snapshot(snapshot, args.output_dir, registry=registry)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
