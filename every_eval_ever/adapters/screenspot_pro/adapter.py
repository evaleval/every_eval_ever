"""Convert the ScreenSpot-Pro official leaderboard to the Every Eval Ever schema.

Data source:
- Official leaderboard: https://gui-agent.github.io/grounding-leaderboard
- Leaderboard JSON: https://raw.githubusercontent.com/gui-agent/grounding-leaderboard/main/results/screenspot_pro.json
- Paper: https://likaixin2000.github.io/papers/ScreenSpot_Pro.pdf
- Dataset: https://huggingface.co/datasets/likaixin/ScreenSpot-Pro

Parses ``results/screenspot_pro.json`` via ``every_eval_ever.helpers.fetch.fetch_json``
(automatic ``raw_capture`` participation, zero extra dependencies) and emits one
``EvaluationLog`` per leaderboard entry covering overall grounding accuracy
(``avg``, ``text``, ``icon``), all 6 professional domain groups (``CAD``,
``Creative``, ``Dev``, ``OS``, ``Office``, ``Scientific``), and all 26
professional desktop applications on the source ``[0.0, 1.0]`` proportion scale.

Usage:
    uv run python -m every_eval_ever.adapters.screenspot_pro.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.fetch import fetch_json
from every_eval_ever.helpers.io import datastore_path_components

COLLECTION = 'screenspot-pro'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://gui-agent.github.io/grounding-leaderboard'
LEADERBOARD_JSON_URL = (
    'https://raw.githubusercontent.com/gui-agent/grounding-leaderboard/'
    'main/results/screenspot_pro.json'
)
PAPER_URL = 'https://likaixin2000.github.io/papers/ScreenSpot_Pro.pdf'
HF_DATASET_REPO = 'likaixin/ScreenSpot-Pro'

ELEMENT_TYPES: tuple[str, ...] = ('avg', 'text', 'icon')
CLOSED_API_DEVELOPERS = frozenset({'anthropic', 'google', 'openai'})

#: Deterministic prefix-to-developer mapping for entries whose upstream link
#: does not point directly to a Hugging Face, GitHub, or ModelScope owner.
MODEL_PREFIX_DEVELOPERS: tuple[tuple[str, str], ...] = (
    ('gpt-4', 'openai'),
    ('gpt5', 'openai'),
    ('gpt-5', 'openai'),
    ('claude', 'anthropic'),
    ('gemini', 'google'),
    ('qwen', 'alibaba'),
    ('ui-tars', 'bytedance'),
    ('seed-', 'bytedance'),
    ('uground', 'osu-nlp-group'),
    ('gui-actor', 'microsoft'),
    ('os-atlas', 'os-copilot'),
    ('ariaui', 'rhymes-ai'),
    ('huzzleworld', 'huzzle'),
)

_HF_MODEL_RE = re.compile(
    r'^https?://huggingface\.co/(?!blog/|datasets/|spaces/)([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?:/.*)?$'
)
_GITHUB_REPO_RE = re.compile(
    r'^https?://github\.com/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?:/.*)?$'
)
_MODELSCOPE_RE = re.compile(
    r'^https?://(?:www\.)?modelscope\.cn/models/([A-Za-z0-9._-]+)/([A-Za-z0-9._-]+)(?:/.*)?$'
)
_GH_PAGES_RE = re.compile(r'^([a-z0-9-]+)\.github\.io$', re.IGNORECASE)
_MULTI_MODEL_RE = re.compile(r'\s\+\s')


def slugify(value: str) -> str:
    """Lowercase a display label into a portable identifier slug."""
    cleaned = re.sub(r'[^a-z0-9._-]+', '-', value.strip().lower()).strip('-')
    return sanitize_filename(cleaned or 'unknown')


def _details(values: dict[str, Any]) -> dict[str, str]:
    return {
        k: v if isinstance(v, str) else json.dumps(v)
        for k, v in values.items()
        if v is not None
    }


def _is_subpath(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _proportion(value: Any, field: str) -> float:
    score = require_finite_number(value, field)
    if not 0.0 <= score <= 1.0:
        raise ValueError(f'{field} must be between 0 and 1, got {value!r}')
    return score


def fetch_payload(url: str = LEADERBOARD_JSON_URL) -> dict[str, Any]:
    """Fetch the live ScreenSpot-Pro leaderboard JSON via shared fetch helper."""
    payload = fetch_json(
        url,
        headers={'User-Agent': 'every-eval-ever/screenspot-pro-adapter'},
    )
    if not isinstance(payload, dict):
        raise ValueError('ScreenSpot-Pro payload must be a JSON object')
    return payload


def load_payload(path: Path) -> dict[str, Any]:
    """Load a saved ScreenSpot-Pro JSON snapshot from disk."""
    loaded = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(loaded, dict):
        raise ValueError(f'{path} JSON root must be an object')
    return loaded


def source_version(payload: dict[str, Any]) -> str:
    """Return a deterministic freshness token over the leaderboard JSON."""
    blob = json.dumps(payload, sort_keys=True).encode('utf-8')
    return f'{len(payload)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _resolve_identity(
    entry_name: str,
    link: str,
    *,
    registry: registry_mod.Registry,
) -> tuple[str, str, str, str, str, str, dict[str, str]]:
    """Resolve ``(model_id, developer, deployment, availability, id_src, verified, prov)``."""
    clean_link = link.strip()
    is_multi_model = bool(_MULTI_MODEL_RE.search(entry_name))

    # 1. Direct Hugging Face model repo link is authoritative.
    hf_match = _HF_MODEL_RE.match(clean_link)
    if hf_match:
        hf_org, hf_repo = hf_match.group(1), hf_match.group(2)
        org_res = registry.org(hf_org)
        developer = org_res.canonical_id or hf_org
        return (
            f'{hf_org}/{hf_repo}',
            developer,
            'unknown',
            'open_weights',
            'leaderboard_hf_link',
            'true',
            org_res.provenance('developer'),
        )

    # 2. Known single-model family prefixes (e.g. GPT-4o, Claude, Qwen2.5-VL).
    if not is_multi_model:
        low = entry_name.strip().lower()
        for prefix, raw_dev in MODEL_PREFIX_DEVELOPERS:
            if low.startswith(prefix):
                org_res = registry.org(raw_dev)
                dev_slug = slugify(org_res.canonical_id or raw_dev)
                is_closed = dev_slug in CLOSED_API_DEVELOPERS
                is_open = dev_slug in {'alibaba'}
                return (
                    f'{dev_slug}/{slugify(entry_name)}',
                    org_res.canonical_id or dev_slug,
                    'externally_managed' if is_closed else 'unknown',
                    'closed_weights'
                    if is_closed
                    else ('open_weights' if is_open else 'unknown'),
                    'leaderboard_labels',
                    'false',
                    org_res.provenance('developer'),
                )

    # 3. ModelScope or GitHub organization from the entry link (excluding leaderboard PRs).
    ms_match = _MODELSCOPE_RE.match(clean_link)
    if ms_match:
        raw_org = ms_match.group(1)
        org_res = registry.org(raw_org)
        dev_slug = slugify(org_res.canonical_id or raw_org)
        return (
            f'{dev_slug}/{slugify(entry_name)}',
            org_res.canonical_id or dev_slug,
            'unknown',
            'unknown',
            'leaderboard_modelscope_link',
            'false',
            org_res.provenance('developer'),
        )

    gh_match = _GITHUB_REPO_RE.match(clean_link)
    if gh_match and gh_match.group(1).lower() != 'gui-agent':
        raw_org = gh_match.group(1)
        org_res = registry.org(raw_org)
        dev_slug = slugify(org_res.canonical_id or raw_org)
        return (
            f'{dev_slug}/{slugify(entry_name)}',
            org_res.canonical_id or dev_slug,
            'unknown',
            'unknown',
            'leaderboard_github_link',
            'false',
            org_res.provenance('developer'),
        )

    host = urlparse(clean_link).netloc
    ghp_match = _GH_PAGES_RE.match(host)
    if ghp_match:
        raw_org = ghp_match.group(1)
        org_res = registry.org(raw_org)
        dev_slug = slugify(org_res.canonical_id or raw_org)
        return (
            f'{dev_slug}/{slugify(entry_name)}',
            org_res.canonical_id or dev_slug,
            'unknown',
            'unknown',
            'leaderboard_project_link',
            'false',
            org_res.provenance('developer'),
        )

    # 4. Unattributed or multi-model cascade without a single linked developer.
    return (
        f'unattributed/{slugify(entry_name)}',
        'unattributed',
        'unknown',
        'unknown',
        'leaderboard_labels',
        'false',
        {'developer_resolution': 'unattributed'},
    )


def _emit_triplet(
    *,
    block: dict[str, Any],
    slice_prefix: str,
    agg_level: str,
    label: str,
    eval_id: str,
    source_data: SourceDataHf,
    gen_cfg: GenerationConfig,
) -> list[EvaluationResult]:
    out: list[EvaluationResult] = []
    for elem in ELEMENT_TYPES:
        if elem not in block or block[elem] is None:
            continue
        score = _proportion(block[elem], f'{slice_prefix}.{elem}')
        out.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#{slice_prefix}.{elem}',
                evaluation_name=f'{COLLECTION}.{slice_prefix}.{elem}.accuracy',
                source_data=source_data,
                metric_config=MetricConfig(
                    evaluation_description=(
                        f'ScreenSpot-Pro GUI grounding click accuracy '
                        f'(proportion in [0, 1]) on {label} ({elem} elements).'
                    ),
                    metric_id='screenspot_pro.accuracy',
                    metric_name='accuracy',
                    metric_kind='accuracy',
                    metric_unit='proportion',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=0.0,
                    max_score=1.0,
                ),
                score_details=ScoreDetails(
                    score=score,
                    details=_details(
                        {
                            'aggregation_level': agg_level,
                            'element_type': elem,
                            'slice': slice_prefix,
                        }
                    ),
                ),
                generation_config=gen_cfg,
            )
        )
    return out


def convert_entry(
    entry_name: str,
    entry: dict[str, Any],
    *,
    include_applications: bool,
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one ScreenSpot-Pro leaderboard entry into an ``EvaluationLog``."""
    name = require_identity(entry_name, 'entry_name')
    if not isinstance(entry, dict):
        raise ValueError('entry must be a JSON object')
    res_obj = entry.get('results')
    if not isinstance(res_obj, dict):
        raise ValueError('entry missing results object')
    overall_obj = res_obj.get('overall')
    if not isinstance(overall_obj, dict):
        raise ValueError('entry missing results.overall object')

    link = str(entry.get('link') or '').strip()
    description = str(entry.get('description') or '').strip()

    (
        model_id,
        developer,
        deployment_type,
        model_availability,
        id_source,
        id_verified,
        dev_prov,
    ) = _resolve_identity(name, link, registry=registry)

    eval_id = f'{COLLECTION}/{slugify(name)}'

    source_data = SourceDataHf(
        dataset_name='ScreenSpot-Pro',
        source_type='hf_dataset',
        hf_repo=HF_DATASET_REPO,
        additional_details=_details(
            {
                'leaderboard_url': SITE_URL,
                'paper_url': PAPER_URL,
            }
        ),
    )

    gen_cfg = GenerationConfig(
        additional_details=_details(
            {
                'method_description': description or None,
                'entry_name': name,
            }
        )
    )

    results: list[EvaluationResult] = []
    results.extend(
        _emit_triplet(
            block=overall_obj,
            slice_prefix='overall',
            agg_level='overall',
            label='overall benchmark',
            eval_id=eval_id,
            source_data=source_data,
            gen_cfg=gen_cfg,
        )
    )

    groups_obj = res_obj.get('group')
    if isinstance(groups_obj, dict):
        for group_name in sorted(groups_obj.keys()):
            g_blk = groups_obj[group_name]
            if not isinstance(g_blk, dict):
                continue
            g_slug = slugify(group_name)
            results.extend(
                _emit_triplet(
                    block=g_blk,
                    slice_prefix=f'group.{g_slug}',
                    agg_level=f'group:{g_slug}',
                    label=f'domain group {group_name}',
                    eval_id=eval_id,
                    source_data=source_data,
                    gen_cfg=gen_cfg,
                )
            )

    apps_obj = res_obj.get('application')
    if include_applications and isinstance(apps_obj, dict):
        for app_name in sorted(apps_obj.keys()):
            a_blk = apps_obj[app_name]
            if not isinstance(a_blk, dict):
                continue
            a_slug = slugify(app_name)
            results.extend(
                _emit_triplet(
                    block=a_blk,
                    slice_prefix=f'app.{a_slug}',
                    agg_level=f'application:{a_slug}',
                    label=f'application {app_name}',
                    eval_id=eval_id,
                    source_data=source_data,
                    gen_cfg=gen_cfg,
                )
            )

    if not results:
        raise ValueError('entry produced 0 numeric evaluation results')

    model_info = ModelInfo(
        name=name,
        id=model_id,
        developer=developer,
        additional_details=_details(
            {
                'deployment_type': deployment_type,
                'model_availability': model_availability,
                'model_id_verified': id_verified,
                'model_id_source': id_source,
                'model_url': link or None,
                'method_description': description or None,
                **dev_prov,
            }
        ),
    )

    _, dev_dir, model_dir = datastore_path_components(
        COLLECTION, model_info.id, model_info.developer
    )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        source_metadata=SourceMetadata(
            source_name='ScreenSpot-Pro official leaderboard',
            source_type='documentation',
            source_organization_name='ScreenSpot-Pro Authors (GUI-Agent)',
            source_organization_url=SITE_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'leaderboard_json_url': LEADERBOARD_JSON_URL,
                    'paper_url': PAPER_URL,
                    'hf_dataset': HF_DATASET_REPO,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='screenspot-pro',
            version='unknown',
            additional_details=_details(
                registry.harness('screenspot-pro').provenance('harness')
            ),
        ),
        model_info=model_info,
        evaluation_results=results,
    )
    return log, dev_dir, model_dir


def convert_payload(
    payload: dict[str, Any],
    output_dir: Path,
    *,
    include_applications: bool = True,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every entry in ScreenSpot-Pro ``screenspot_pro.json``."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []

    for entry_name, entry in payload.items():
        try:
            log, dev_dir, model_dir = convert_entry(
                entry_name,
                entry,
                include_applications=include_applications,
                retrieved_ts=ts,
                registry=reg,
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=str(entry_name),
                    reason=str(err),
                    source_record={
                        'entry_name': entry_name,
                        'link': entry.get('link')
                        if isinstance(entry, dict)
                        else None,
                    },
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='ScreenSpot-Pro leaderboard',
                reason='converted 0 model records',
            )
        )
    return SourceConversionResult(
        source_name='ScreenSpot-Pro official leaderboard',
        total_records=len(payload),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the ScreenSpot-Pro official leaderboard.'
    )
    parser.add_argument(
        '--no-applications',
        action='store_true',
        help='Emit only overall and 6 domain-group scores (omit 26 per-app slices).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved screenspot_pro.json snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the fetched JSON payload outside --output-dir.',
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
        help='Write rejected or excluded rows here.',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep source developer labels.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the current leaderboard and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = (
        load_payload(args.input_json)
        if args.input_json is not None
        else fetch_payload()
    )
    if args.emit_source_version:
        print(source_version(payload))
        return 0
    if args.save_raw_json is not None and _is_subpath(
        args.save_raw_json, args.output_dir
    ):
        raise SystemExit(
            '--save-raw-json must point outside --output-dir so the '
            'validator cannot mistake source JSON for evaluation data'
        )
    if args.save_raw_json is not None:
        args.save_raw_json.parent.mkdir(parents=True, exist_ok=True)
        args.save_raw_json.write_text(
            json.dumps(payload, indent=2) + '\n', encoding='utf-8'
        )

    reg = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_payload(
        payload,
        args.output_dir,
        include_applications=not args.no_applications,
        registry=reg,
    )
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures or result.exclusions:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Provenance report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
