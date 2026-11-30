"""Convert MathArena (matharena.ai) leaderboard results into Every Eval Ever logs.

MathArena (ETH Zurich SRI Lab & INSAIT) evaluates LLMs on contamination-free
math competitions, proof competitions, Project Euler, visual math, ArXivMath,
BrokenArXiv, ArXivLean, SmallMath, and LeanLean.

Usage:
    uv run python -m every_eval_ever.adapters.matharena.adapter \
        --output-dir /tmp/eee-matharena/data/matharena
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import requests
import yaml

from every_eval_ever.eval_types import (
    ConfidenceInterval,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationArgs,
    GenerationConfig,
    InferenceEngine,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataHf,
    SourceDataUrl,
    SourceMetadata,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    raw_capture,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import (
    Registry,
    hf_namespace_of,
)
from every_eval_ever.helpers.io import (
    datastore_path_components,
    default_failure_report_path,
)

COLLECTION = 'matharena'
SITE_URL = 'https://matharena.ai'
GITHUB_REPO = 'eth-sri/matharena'
DEFAULT_GITHUB_COMMIT = 'd98156fa67822629b7554faabeeea5682f4ad0ca'
REGISTRY_BATCH_RESOLVE_URL = (
    'https://evaleval-entity-registry.hf.space/api/v1/resolve/batch'
)
USER_AGENT = 'every-eval-ever-matharena-adapter'

# Competitions published on matharena.ai whose YAML was added after DEFAULT_GITHUB_COMMIT.
EXTRA_COMPETITION_HF_REPOS: dict[str, str] = {
    'arxiv--october': 'MathArena/arxivmath-1026',
    'arxiv_false--october': 'MathArena/brokenarxiv-1026',
    'smallmath--level_1': 'MathArena/smallmath',
    'smallmath--level_2': 'MathArena/smallmath',
    'smallmath--level_3': 'MathArena/smallmath',
    'smallmath--level_4': 'MathArena/smallmath',
    'smallmath--level_5': 'MathArena/smallmath',
    'smallmath--level_6': 'MathArena/smallmath',
}

# Known remote API identifiers from eth-sri/matharena/configs/models/*.yaml.
REMOTE_APIS = frozenset({
    'anthropic',
    'aristotle',
    'bigmodel',
    'deepseek',
    'deepseek_special',
    'glm',
    'google',
    'insait',
    'meta',
    'openai',
    'openrouter',
    'stepfun',
    'tiiuae',
    'together',
    'xai',
})

# Provider prefix fallback when a model's Provider cell is missing or "Unknown".
CONFIG_PREFIX_TO_ORG: dict[str, str] = {
    'anthropic': 'anthropic',
    'deepseek': 'deepseek',
    'gemini': 'google',
    'gemma': 'google',
    'google': 'google',
    'llama': 'meta',
    'meta': 'meta',
    'mistral': 'mistralai',
    'moonshot': 'moonshotai',
    'nvidia': 'nvidia',
    'openai': 'openai',
    'qwen': 'alibaba',
    'stepfun': 'stepfun',
    'tiiuae': 'tiiuae',
    'xai': 'xai',
    'zhipu': 'zai',
}

_SCORE_RE = re.compile(
    r'^(?P<score>\d+(?:\.\d+)?)%'
    r'(?:\s*±\s*(?P<ci>\d+(?:\.\d+)?)%)?$'
)
_COMP_ID_RE = re.compile(r'data-competition-id=["\']([^"\']+)["\']')
_VARIANT_RE = re.compile(r'\s*\(([^()]+)\)\s*$')
_IRT_MARKER = 'Includes estimated scores for questions we did not run'
_NON_SLUG_RE = re.compile(r'[^a-z0-9._-]+')


class _TableParser(HTMLParser):
    """Parse a MathArena leaderboard table fragment without external HTML libs."""

    def __init__(self) -> None:
        super().__init__()
        self._in_thead = False
        self._in_tbody = False
        self._in_tr = False
        self._in_th = False
        self._in_td = False
        self.headers: list[str] = []
        self.rows: list[dict[str, Any]] = []
        self._cur_row: dict[str, Any] | None = None
        self._cur_cell: list[str] = []

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        attr_map = {k: (v or '') for k, v in attrs}
        if tag == 'thead':
            self._in_thead = True
        elif tag == 'tbody':
            self._in_tbody = True
        elif tag == 'tr' and self._in_tbody:
            classes = attr_map.get('class', '').split()
            if 'model-row' in classes:
                self._in_tr = True
                self._cur_row = {
                    'attrs': attr_map,
                    'cells': [],
                    'href': None,
                    'contamination_warning': False,
                }
        elif tag == 'th' and self._in_thead:
            self._in_th = True
            self._cur_cell = []
        elif tag == 'td' and self._in_tr:
            self._in_td = True
            self._cur_cell = []
        elif tag == 'a' and self._in_td and self._cur_row is not None:
            classes = attr_map.get('class', '').split()
            if 'model-link' in classes and not self._cur_row['href']:
                self._cur_row['href'] = attr_map.get('href') or None
        elif tag == 'span' and self._in_td and self._cur_row is not None:
            classes = attr_map.get('class', '').split()
            if 'contamination-warning' in classes:
                self._cur_row['contamination_warning'] = True

    def handle_endtag(self, tag: str) -> None:
        if tag == 'thead':
            self._in_thead = False
        elif tag == 'tbody':
            self._in_tbody = False
        elif tag == 'tr' and self._in_tr:
            if self._cur_row is not None:
                self.rows.append(self._cur_row)
            self._in_tr = False
            self._cur_row = None
        elif tag == 'th' and self._in_th:
            self.headers.append(' '.join(''.join(self._cur_cell).split()))
            self._in_th = False
        elif tag == 'td' and self._in_td and self._cur_row is not None:
            self._cur_row['cells'].append(
                ' '.join(''.join(self._cur_cell).split())
            )
            self._in_td = False

    def handle_data(self, data: str) -> None:
        if self._in_th or self._in_td:
            self._cur_cell.append(data)


def _http_get(
    session: requests.Session,
    url: str,
    *,
    timeout: int = 30,
    retries: int = 3,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def parse_competition_ids(home_html: str) -> list[str]:
    """Extract ordered, unique competition ids from the matharena.ai homepage."""
    seen: set[str] = set()
    ids: list[str] = []
    for match in _COMP_ID_RE.finditer(home_html):
        cid = match.group(1).strip()
        if cid and cid not in seen:
            seen.add(cid)
            ids.append(cid)
    return ids


def parse_competition_table(table_html: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Parse one competition HTML table into (headers, row dicts)."""
    parser = _TableParser()
    parser.feed(table_html)
    return parser.headers, parser.rows


def fetch_github_configs(
    session: requests.Session,
    commit: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Fetch competition and model YAML configs from a pinned eth-sri/matharena commit."""
    tar_url = f'https://codeload.github.com/{GITHUB_REPO}/tar.gz/{commit}'
    response = _http_get(session, tar_url, timeout=60)
    raw_capture.record(
        url=tar_url,
        content=response.content,
        content_type='application/gzip',
        label=f'{COLLECTION}_github_configs_{commit[:12]}',
    )
    comp_cfgs: dict[str, dict[str, Any]] = {}
    model_cfgs: dict[str, dict[str, Any]] = {}
    with tarfile.open(fileobj=io.BytesIO(response.content), mode='r:gz') as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith('.yaml'):
                continue
            parts = member.name.split('/', 1)
            if len(parts) < 2:
                continue
            rel = parts[1]
            if rel.startswith('configs/competitions/'):
                key = rel[len('configs/competitions/'):-5]
                fh = tf.extractfile(member)
                if fh is not None:
                    loaded = yaml.safe_load(fh.read())
                    if isinstance(loaded, dict):
                        comp_cfgs[key] = loaded
            elif rel.startswith('configs/models/'):
                key = rel[len('configs/models/'):-5]
                fh = tf.extractfile(member)
                if fh is not None:
                    loaded = yaml.safe_load(fh.read())
                    if isinstance(loaded, dict):
                        model_cfgs[key] = loaded
    return comp_cfgs, model_cfgs


def fetch_live_snapshot(
    *,
    github_commit: str = DEFAULT_GITHUB_COMMIT,
    competitions: list[str] | None = None,
    delay_seconds: float = 0.05,
    capture: bool = True,
    fetch_configs: bool = True,
) -> dict[str, Any]:
    """Fetch MathArena homepage, competition tables, and pinned GitHub configs."""
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT

    home_resp = _http_get(session, f'{SITE_URL}/')
    if capture:
        raw_capture.record(
            url=f'{SITE_URL}/',
            content=home_resp.content,
            content_type='text/html',
            label=f'{COLLECTION}_home',
        )
    all_comp_ids = parse_competition_ids(home_resp.text)
    if competitions:
        wanted = set(competitions)
        selected_ids = [cid for cid in all_comp_ids if cid in wanted]
        missing = sorted(wanted - set(selected_ids))
        if missing:
            raise ValueError(f'unknown MathArena competition id(s): {", ".join(missing)}')
    else:
        selected_ids = all_comp_ids

    comp_cfgs, model_cfgs = (
        fetch_github_configs(session, github_commit) if fetch_configs else ({}, {})
    )

    tables: dict[str, str] = {}
    for cid in selected_ids:
        if cid.startswith('overall--'):
            continue
        url = f'{SITE_URL}/competition_tables/{cid}'
        resp = _http_get(session, url)
        if capture:
            raw_capture.record(
                url=url,
                content=resp.content,
                content_type='application/json',
                label=f'{COLLECTION}_table_{cid}',
            )
        payload = resp.json()
        if not isinstance(payload, dict) or not isinstance(payload.get('table'), str):
            raise ValueError(f'unexpected table JSON shape for {cid}')
        tables[cid] = payload['table']
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    return {
        'site_url': SITE_URL,
        'github_repo': GITHUB_REPO,
        'github_commit': github_commit,
        'competition_ids': selected_ids,
        'tables': tables,
        'competition_configs': comp_cfgs,
        'model_configs': model_cfgs,
    }


def source_version(snapshot: dict[str, Any]) -> str:
    """Return a deterministic digest of MathArena's published scores."""
    github_commit = str(snapshot.get('github_commit') or DEFAULT_GITHUB_COMMIT)
    tables: dict[str, str] = dict(snapshot.get('tables') or {})
    entries: list[tuple[str, str, str]] = []
    for cid in sorted(tables):
        if cid.startswith('overall--'):
            continue
        headers, rows = parse_competition_table(tables[cid])
        score_idx = next(
            (i for i, h in enumerate(headers) if 'Accuracy' in h or h == 'Score'),
            None,
        )
        if score_idx is None:
            continue
        for row in rows:
            cells = row['cells']
            if len(cells) <= score_idx:
                continue
            href = (row.get('href') or '').strip()
            slug = (
                href.removeprefix('/models/').strip('/')
                if href.startswith('/models/')
                else (row['attrs'].get('data-config') or '').strip()
            )
            entries.append((cid, slug, cells[score_idx].strip()))
    entries.sort()
    payload = json.dumps(
        {'github_commit': github_commit, 'entries': entries},
        separators=(',', ':'),
    )
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]
    return f'{COLLECTION}:{github_commit[:12]}:{digest}'


def _slugify(value: str) -> str:
    slug = _NON_SLUG_RE.sub('-', value.strip().lower()).strip('-')
    return slug or 'unknown'


def _strip_model_display(raw_name: str) -> tuple[str, str | None]:
    """Clean trailing warning markers and extract an optional parenthetical variant."""
    cleaned = raw_name.replace('⚠️', '').replace('⚠', '').strip()
    match = _VARIANT_RE.search(cleaned)
    if match:
        variant = match.group(1).strip()
        base = cleaned[: match.start()].strip()
        return (base or cleaned), (variant or None)
    return cleaned, None


def _batch_resolve_models_exact(
    queries: list[str],
    *,
    enabled: bool,
    chunk_size: int = 100,
) -> dict[str, tuple[str | None, dict[str, str]]]:
    """Batch-resolve model candidates in mode=exact (never creates drafts)."""
    unique = list(dict.fromkeys(q.strip() for q in queries if q and q.strip()))
    if not enabled:
        return {
            q: (None, {'model_registry_strategy': 'registry_disabled'})
            for q in unique
        }
    results: dict[str, tuple[str | None, dict[str, str]]] = {}
    session = requests.Session()
    session.headers['User-Agent'] = USER_AGENT
    for start in range(0, len(unique), chunk_size):
        chunk = unique[start : start + chunk_size]
        payload = [
            {'raw_value': q, 'entity_type': 'model', 'mode': 'exact'}
            for q in chunk
        ]
        items = None
        for attempt in range(2):
            try:
                resp = session.post(
                    REGISTRY_BATCH_RESOLVE_URL, json=payload, timeout=30
                )
                resp.raise_for_status()
                parsed = resp.json()
                if not isinstance(parsed, list) or len(parsed) != len(chunk):
                    raise ValueError('unexpected batch resolve response shape')
                items = parsed
                break
            except (requests.RequestException, ValueError, TypeError):
                if attempt == 0:
                    time.sleep(1.5)
        if items is not None:
            for query, data in zip(chunk, items):
                if (
                    isinstance(data, dict)
                    and data.get('canonical_id')
                    and not data.get('created_new')
                ):
                    results[query] = (
                        str(data['canonical_id']),
                        {
                            'model_registry_strategy': str(
                                data.get('strategy') or 'live_exact'
                            ),
                            'model_registry_review_status': str(
                                data.get('review_status') or 'unknown'
                            ),
                            'model_registry_confidence': str(
                                data.get('confidence') or 'unknown'
                            ),
                            'model_registry_query': query,
                        },
                    )
                else:
                    results[query] = (
                        None,
                        {'model_registry_strategy': 'no_canonical'},
                    )
        else:
            for query in chunk:
                results[query] = (
                    None,
                    {'model_registry_strategy': 'registry_unavailable'},
                )
    return results


def _pick_resolved_model(
    candidates: list[str],
    resolved_map: dict[str, tuple[str | None, dict[str, str]]],
    *,
    enabled: bool,
) -> tuple[str | None, dict[str, str]]:
    if not enabled:
        return None, {'model_registry_strategy': 'registry_disabled'}
    last_prov = {'model_registry_strategy': 'no_canonical'}
    for candidate in candidates:
        cand = candidate.strip()
        if not cand:
            continue
        cid, prov = resolved_map.get(
            cand, (None, {'model_registry_strategy': 'no_canonical'})
        )
        if cid:
            return cid, prov
        last_prov = prov
    return None, last_prov


def _competition_evaluation_name(
    cid: str,
    registry: Registry,
) -> tuple[str, str]:
    """Map a MathArena competition id to its canonical or namespaced evaluation_name."""
    group, _, sub = cid.partition('--')
    raw_slug = sub or cid
    # Check well-known canonical benchmark ids (e.g., aime-2025, aime-2026).
    for candidate in (raw_slug.replace('_', '-'), raw_slug):
        res = registry.benchmark(candidate)
        if res.canonical_id:
            return res.canonical_id, res.strategy
    if cid == 'aime--aime_2025':
        return 'aime-2025', 'known_canonical'
    if cid == 'aime--aime_2026':
        return 'aime-2026', 'known_canonical'
    if group in ('arxiv', 'arxiv_false', 'arxivlean', 'smallmath', 'leanlean'):
        return f'matharena.{group}_{raw_slug}', 'namespaced'
    if group == 'miklos':
        return f'matharena.miklos_{raw_slug}', 'namespaced'
    return f'matharena.{raw_slug}', 'namespaced'


def _competition_source_data(
    cid: str,
    comp_cfg: dict[str, Any],
    github_commit: str,
) -> SourceDataHf | SourceDataUrl:
    """Build verified source_data pointing at the competition's dataset."""
    comp_url = f'{SITE_URL}/?comp={cid}'
    n_problems = comp_cfg.get('n_problems')
    samples_num = int(n_problems) if isinstance(n_problems, int) and n_problems > 0 else None
    comp_date = comp_cfg.get('date')
    extra: dict[str, str] = {
        'matharena_competition_id': cid,
        'competition_url': comp_url,
    }
    if isinstance(comp_date, str) and not comp_date.startswith('2200-'):
        extra['competition_date'] = comp_date

    hf_repo = (
        comp_cfg.get('huggingface_id')
        or (
            comp_cfg.get('dataset_path')
            if isinstance(comp_cfg.get('dataset_path'), str)
            and comp_cfg['dataset_path'].startswith('MathArena/')
            else None
        )
        or EXTRA_COMPETITION_HF_REPOS.get(cid)
    )
    if hf_repo:
        return SourceDataHf(
            dataset_name=cid,
            source_type='hf_dataset',
            hf_repo=str(hf_repo),
            samples_number=samples_num,
            additional_details=extra,
        )

    urls = [comp_url]
    dataset_path = comp_cfg.get('dataset_path')
    if isinstance(dataset_path, str) and dataset_path:
        urls.append(
            f'https://github.com/{GITHUB_REPO}/tree/{github_commit}/{dataset_path}'
        )
    return SourceDataUrl(
        dataset_name=cid,
        source_type='url',
        url=urls,
        additional_details=extra,
    )


def _parse_score_cell(raw_cell: str) -> tuple[float, float | None]:
    """Parse '94.27% ± 2.11%' or '58.97%' into (score, ci_half)."""
    match = _SCORE_RE.fullmatch(raw_cell.strip())
    if not match:
        raise ValueError(f'unparseable score cell {raw_cell!r}')
    score = require_finite_number(float(match.group('score')), 'score')
    if not 0.0 <= score <= 100.0:
        raise ValueError(f'score outside [0, 100]: {score}')
    ci_str = match.group('ci')
    ci_half = require_finite_number(float(ci_str), 'ci_half') if ci_str is not None else None
    if ci_half is not None and ci_half < 0:
        raise ValueError(f'negative CI half-width: {ci_half}')
    return score, ci_half


def _normalize_org(
    provider: str,
    data_config: str,
    model_cfg: dict[str, Any],
    registry: Registry,
) -> tuple[str, str]:
    """Return (canonical_developer, path_prefix) for a MathArena model row."""
    raw_provider = provider.strip()
    if raw_provider and raw_provider.lower() != 'unknown':
        res = registry.org(raw_provider)
        if res.canonical_id and res.canonical_id != 'unknown':
            prefix = hf_namespace_of(res.canonical_id) or res.canonical_id
            return res.canonical_id, prefix
        slug = _slugify(raw_provider)
        return slug, slug

    other_params = model_cfg.get('other_params')
    if isinstance(other_params, dict):
        creator = str(other_params.get('creator') or '').strip()
        if creator and creator.lower() != 'unknown':
            res = registry.org(creator)
            if res.canonical_id and res.canonical_id != 'unknown':
                prefix = hf_namespace_of(res.canonical_id) or res.canonical_id
                return res.canonical_id, prefix
            slug = _slugify(creator)
            return slug, slug

    if '/' in data_config:
        cfg_prefix = data_config.split('/', 1)[0].strip().lower()
        mapped = CONFIG_PREFIX_TO_ORG.get(cfg_prefix)
        if mapped:
            prefix = hf_namespace_of(mapped) or mapped
            return mapped, prefix

    raise ValueError(f'unknown model provider for config {data_config!r}')


def _model_availability(open_cell: str, model_cfg: dict[str, Any]) -> str:
    if '✔' in open_cell or '✓' in open_cell or open_cell.lower() in ('yes', 'true'):
        return 'open_weights'
    if '❌' in open_cell or '✗' in open_cell or open_cell.lower() in ('no', 'false'):
        return 'closed_weights'
    other_params = model_cfg.get('other_params')
    if isinstance(other_params, dict) and isinstance(other_params.get('open'), bool):
        return 'open_weights' if other_params['open'] else 'closed_weights'
    return 'unknown'


def _deployment_and_inference(
    model_cfg: dict[str, Any],
    availability: str,
) -> tuple[str, str | None, InferenceEngine | None]:
    raw_api = model_cfg.get('api')
    api = str(raw_api).strip().lower() if isinstance(raw_api, str) and raw_api.strip() else None
    if api == 'vllm':
        return 'self_deployed', None, InferenceEngine(name='vllm', version='unknown')
    if api in REMOTE_APIS:
        return 'externally_managed', api, None
    if availability == 'closed_weights':
        return 'externally_managed', api, None
    return 'unknown', api, None


def _build_generation_config(
    model_cfg: dict[str, Any],
    variant: str | None,
    data_config: str,
) -> GenerationConfig | None:
    gen_args_kwargs: dict[str, Any] = {}
    if isinstance(model_cfg.get('temperature'), (int, float)):
        gen_args_kwargs['temperature'] = float(model_cfg['temperature'])
    if isinstance(model_cfg.get('top_p'), (int, float)):
        gen_args_kwargs['top_p'] = float(model_cfg['top_p'])
    if isinstance(model_cfg.get('max_tokens'), int):
        gen_args_kwargs['max_tokens'] = model_cfg['max_tokens']
    if 'reasoning' in model_cfg and model_cfg['reasoning'] is not None:
        gen_args_kwargs['reasoning'] = bool(model_cfg['reasoning'])

    extra: dict[str, str] = {}
    if variant:
        extra['source_variant'] = variant
    if data_config:
        extra['matharena_config'] = data_config
    if isinstance(model_cfg.get('model'), str) and model_cfg['model'].strip():
        extra['source_endpoint_model'] = model_cfg['model'].strip()

    if not gen_args_kwargs and not extra:
        return None
    return GenerationConfig(
        generation_args=GenerationArgs(**gen_args_kwargs) if gen_args_kwargs else None,
        additional_details=extra or None,
    )


def convert_snapshot(
    snapshot: dict[str, Any],
    output_dir: Path,
    retrieved: str,
    *,
    resolve: bool = True,
) -> SourceConversionResult:
    """Convert a fetched MathArena snapshot into EEE aggregate logs."""
    registry = Registry(enabled=resolve)
    github_commit = str(snapshot.get('github_commit') or DEFAULT_GITHUB_COMMIT)
    comp_ids: list[str] = list(snapshot.get('competition_ids') or [])
    tables: dict[str, str] = dict(snapshot.get('tables') or {})
    comp_cfgs: dict[str, dict[str, Any]] = dict(snapshot.get('competition_configs') or {})
    model_cfgs: dict[str, dict[str, Any]] = dict(snapshot.get('model_configs') or {})

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    total_rows = 0

    # Group parsed competition results by unified model-config slug (href or data-config).
    grouped: dict[str, dict[str, Any]] = {}

    for cid in comp_ids:
        if cid.startswith('overall--'):
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=cid,
                    reason='composite aggregate table already covered by individual competitions',
                )
            )
            continue

        table_html = tables.get(cid)
        if not table_html:
            failures.append(
                SourceRecordFailure(
                    source_ref=cid,
                    reason='missing competition table HTML in snapshot',
                )
            )
            continue

        headers, rows = parse_competition_table(table_html)
        score_idx = next(
            (i for i, h in enumerate(headers) if 'Accuracy' in h or h == 'Score'),
            None,
        )
        if score_idx is None:
            failures.append(
                SourceRecordFailure(
                    source_ref=cid,
                    reason=f'no Accuracy or Score column in headers: {headers}',
                )
            )
            continue

        col_idx = {h: i for i, h in enumerate(headers)}
        cfg_key = cid.replace('--', '/', 1)
        if cid == 'leanlean--oct26' and cfg_key not in comp_cfgs:
            cfg_key = 'leanlean/october-2026'
        comp_cfg = comp_cfgs.get(cfg_key, {})
        eval_name, bench_strategy = _competition_evaluation_name(cid, registry)
        source_data = _competition_source_data(cid, comp_cfg, github_commit)
        is_leanlean = cid.startswith('leanlean--')

        for row_num, row in enumerate(rows, 1):
            total_rows += 1
            source_ref = f'{cid} row {row_num}'
            try:
                cells = row['cells']
                attrs = row['attrs']
                if len(cells) <= score_idx or len(cells) < 3:
                    raise ValueError(f'short table row ({len(cells)} cells)')

                raw_score = cells[score_idx]
                if _IRT_MARKER in raw_score:
                    exclusions.append(
                        SourceRecordExclusion(
                            source_ref=source_ref,
                            reason='IRT-estimated score for partially run questions',
                            source_record={
                                'competition': cid,
                                'config': attrs.get('data-config'),
                                'raw_score': raw_score,
                            },
                        )
                    )
                    continue

                score, ci_half = _parse_score_cell(raw_score)
                data_config = (attrs.get('data-config') or '').strip()
                href = (row.get('href') or '').strip()
                model_slug = (
                    href.removeprefix('/models/').strip('/')
                    if href.startswith('/models/')
                    else data_config
                )
                if not model_slug:
                    raise ValueError('missing model href and data-config')

                raw_model_name = cells[1]
                provider = cells[2]
                open_cell = (
                    cells[col_idx['Open']]
                    if 'Open' in col_idx and col_idx['Open'] < len(cells)
                    else ''
                )
                params_cell = (
                    cells[col_idx['Parameters']]
                    if 'Parameters' in col_idx and col_idx['Parameters'] < len(cells)
                    else ''
                )
                active_params_cell = (
                    cells[col_idx['Active Parameters']]
                    if 'Active Parameters' in col_idx
                    and col_idx['Active Parameters'] < len(cells)
                    else ''
                )

                score_extra: dict[str, str] = {
                    'source_score_text': raw_score,
                    'benchmark_registry_strategy': bench_strategy,
                }
                # Omit Rank: rank shifts for every existing model when a new leader
                # arrives, which would churn fingerprints on unchanged scores.
                for header_name, detail_key in (
                    ('Cost', 'cost_usd_per_problem'),
                    ('Output Tokens', 'avg_output_tokens'),
                    ('Input Tokens', 'avg_input_tokens'),
                    ('Average Retries', 'avg_retries'),
                    ('Average Time', 'avg_time'),
                    ('Contamination', 'contamination_note'),
                ):
                    idx = col_idx.get(header_name)
                    if idx is not None and idx < len(cells):
                        val = cells[idx].strip()
                        if val and val not in ('—', '-', 'N/A', 'n/a'):
                            score_extra[detail_key] = val
                if row.get('contamination_warning'):
                    score_extra['contamination_warning'] = 'true'

                uncertainty = (
                    Uncertainty(
                        confidence_interval=ConfidenceInterval(
                            lower=round(score - ci_half, 6),
                            upper=round(score + ci_half, 6),
                            confidence_level=0.95,
                            method='normal_approximation',
                        )
                    )
                    if ci_half is not None
                    else None
                )

                if is_leanlean:
                    metric_config = MetricConfig(
                        metric_id='matharena.leanlean_compression_score',
                        metric_name='Mean Lean-token reduction',
                        metric_kind='score',
                        metric_unit='percent',
                        score_type='continuous',
                        min_score=0.0,
                        max_score=100.0,
                        lower_is_better=False,
                        additional_details={
                            'metric_definition': (
                                'Mean Lean-token reduction across graded '
                                'repositories (0-100); failed checks receive 0.'
                            )
                        },
                    )
                else:
                    metric_config = MetricConfig(
                        metric_id='accuracy',
                        metric_name='Accuracy',
                        metric_kind='accuracy',
                        metric_unit='percent',
                        score_type='continuous',
                        min_score=0.0,
                        max_score=100.0,
                        lower_is_better=False,
                    )

                model_cfg = model_cfgs.get(data_config, {})
                base_name, variant = _strip_model_display(raw_model_name)
                gen_config = _build_generation_config(model_cfg, variant, data_config)

                comp_date = comp_cfg.get('date')
                eval_ts = (
                    comp_date
                    if isinstance(comp_date, str)
                    and re.fullmatch(r'\d{4}-\d{2}-\d{2}', comp_date)
                    and not comp_date.startswith('2200-')
                    else None
                )

                eval_result = EvaluationResult(
                    evaluation_name=eval_name,
                    source_data=source_data,
                    metric_config=metric_config,
                    score_details=ScoreDetails(
                        score=score,
                        uncertainty=uncertainty,
                        details=score_extra,
                    ),
                    generation_config=gen_config,
                    evaluation_timestamp=eval_ts,
                )

                entry = grouped.setdefault(
                    model_slug,
                    {
                        'model_slug': model_slug,
                        'data_configs': [],
                        'raw_name': base_name,
                        'display_name': raw_model_name.replace('⚠️', '').replace('⚠', '').strip(),
                        'provider': provider,
                        'open_cell': open_cell,
                        'params_cell': params_cell,
                        'active_params_cell': active_params_cell,
                        'model_cfg': model_cfg,
                        'results': [],
                        'seen_comps': set(),
                    },
                )
                if data_config and data_config not in entry['data_configs']:
                    entry['data_configs'].append(data_config)
                if not entry['model_cfg'] and model_cfg:
                    entry['model_cfg'] = model_cfg
                if (not entry['provider'] or entry['provider'].lower() == 'unknown') and provider:
                    entry['provider'] = provider
                if not entry['open_cell'] and open_cell:
                    entry['open_cell'] = open_cell
                if cid in entry['seen_comps']:
                    raise ValueError(f'duplicate model {model_slug!r} in {cid}')
                entry['seen_comps'].add(cid)
                entry['results'].append((cid, eval_result))
            except Exception as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=source_ref,
                        reason=str(exc),
                        source_record={'competition': cid, 'row': row},
                    )
                )

    # Precompute org + model resolution candidates for one batch registry call.
    model_prep: dict[str, tuple[str, str, list[str]]] = {}
    all_queries: list[str] = []
    for model_slug in sorted(grouped):
        entry = grouped[model_slug]
        model_cfg = entry['model_cfg']
        primary_config = (
            entry['data_configs'][0] if entry['data_configs'] else model_slug
        )
        try:
            developer, path_prefix = _normalize_org(
                entry['provider'], primary_config, model_cfg, registry
            )
        except Exception:
            continue
        candidates: list[str] = []
        endpoint_model = model_cfg.get('model')
        if isinstance(endpoint_model, str) and endpoint_model.strip():
            ep = endpoint_model.strip()
            candidates.append(ep)
            if '--' in ep:
                candidates.append(ep.split('--', 1)[0])
            if '/' not in ep:
                candidates.append(f'{path_prefix}/{ep}')
                if '--' in ep:
                    candidates.append(f'{path_prefix}/{ep.split("--", 1)[0]}')
        candidates.append(entry['raw_name'])
        candidates.append(f'{path_prefix}/{_slugify(entry["raw_name"])}')
        model_prep[model_slug] = (developer, path_prefix, candidates)
        all_queries.extend(candidates)

    resolved_map = _batch_resolve_models_exact(all_queries, enabled=resolve)

    # Prefer HF-cased org prefixes (e.g. 'Qwen' over 'qwen') when the registry
    # returns both casings, preventing case-split directories and macOS collisions.
    canonical_prefix_casing: dict[str, str] = {}
    for cid, _ in resolved_map.values():
        if cid and '/' in cid:
            pref = cid.split('/', 1)[0]
            key = pref.lower()
            existing = canonical_prefix_casing.get(key)
            if existing is None or (existing == key and pref != key):
                canonical_prefix_casing[key] = pref

    for model_slug in sorted(grouped):
        entry = grouped[model_slug]
        try:
            model_cfg = entry['model_cfg']
            primary_config = entry['data_configs'][0] if entry['data_configs'] else model_slug
            if model_slug in model_prep:
                developer, path_prefix, candidates = model_prep[model_slug]
            else:
                developer, path_prefix = _normalize_org(
                    entry['provider'], primary_config, model_cfg, registry
                )
                candidates = [entry['raw_name']]
            path_prefix = canonical_prefix_casing.get(
                path_prefix.lower(), path_prefix
            )

            endpoint_model = model_cfg.get('model')
            canonical_id, reg_prov = _pick_resolved_model(
                candidates, resolved_map, enabled=resolve
            )
            if canonical_id and '/' in canonical_id:
                cpref, cleaf = canonical_id.split('/', 1)
                aligned = canonical_prefix_casing.get(cpref.lower(), cpref)
                model_id = f'{aligned}/{cleaf}'
            else:
                if isinstance(endpoint_model, str) and endpoint_model.strip():
                    ep_clean = endpoint_model.strip().split('--', 1)[0]
                    leaf = ep_clean.split('/')[-1]
                else:
                    leaf = _slugify(entry['raw_name'])
                model_id = f'{path_prefix}/{leaf}'

            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )

            availability = _model_availability(entry['open_cell'], model_cfg)
            deployment_type, inference_platform, inference_engine = (
                _deployment_and_inference(model_cfg, availability)
            )

            model_details: dict[str, str] = {
                'deployment_type': deployment_type,
                'model_availability': availability,
                'matharena_model_slug': model_slug,
                'matharena_configs': json.dumps(entry['data_configs']),
                **reg_prov,
            }
            if entry['params_cell'] and entry['params_cell'] not in ('—', '-', 'N/A', 'n/a'):
                model_details['parameters_billions'] = entry['params_cell']
            if entry['active_params_cell'] and entry['active_params_cell'] not in ('—', '-', 'N/A', 'n/a'):
                model_details['active_parameters_billions'] = entry['active_params_cell']
            if isinstance(model_cfg.get('date'), str) and model_cfg['date'].strip():
                model_details['model_release_date'] = model_cfg['date'].strip()

            sorted_results = [
                res for _, res in sorted(entry['results'], key=lambda pair: pair[0])
            ]
            # Key evaluation_id on the raw MathArena model-config slug (never on
            # resolved canonical_id or retrieval time) so reruns stay idempotent
            # and reasoning-effort variants of the same model stay distinct.
            identity = hashlib.sha256(model_slug.encode('utf-8')).hexdigest()[:16]
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{model_slug}/{identity}',
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name='MathArena',
                    source_type='documentation',
                    source_organization_name='ETH Zurich SRI Lab & INSAIT',
                    evaluator_relationship='third_party',
                    additional_details={
                        'leaderboard_url': f'{SITE_URL}/',
                        'model_page_url': f'{SITE_URL}/models/{model_slug}',
                        'github_repo': f'https://github.com/{GITHUB_REPO}',
                        'github_commit': github_commit,
                    },
                ),
                eval_library=EvalLibrary(name='matharena', version=github_commit[:12]),
                model_info=ModelInfo(
                    name=entry['display_name'],
                    id=model_id,
                    developer=developer,
                    inference_platform=inference_platform,
                    inference_engine=inference_engine,
                    additional_details=model_details,
                ),
                evaluation_results=sorted_results,
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'model {model_slug}',
                    reason=str(exc),
                    source_record={
                        'model_slug': model_slug,
                        'provider': entry.get('provider'),
                        'data_configs': entry.get('data_configs'),
                    },
                )
            )

    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=total_rows,
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the MathArena adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument(
        '--github-commit',
        default=DEFAULT_GITHUB_COMMIT,
        help='Pinned eth-sri/matharena commit SHA for competition and model configs.',
    )
    parser.add_argument(
        '--competitions',
        nargs='+',
        help='Optional subset of matharena.ai competition ids to convert.',
    )
    parser.add_argument(
        '--snapshot-json',
        type=Path,
        help='Read a previously saved snapshot JSON offline instead of fetching live.',
    )
    parser.add_argument(
        '--save-snapshot',
        type=Path,
        help='Write the fetched live snapshot JSON to this path before converting.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument('--no-registry-resolve', action='store_true')
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a digest of current MathArena published scores and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Fetch (or load) MathArena tables, convert them, and write EEE logs."""
    if args.emit_source_version:
        snapshot = (
            json.loads(args.snapshot_json.read_text(encoding='utf-8'))
            if args.snapshot_json
            else fetch_live_snapshot(
                github_commit=args.github_commit,
                competitions=args.competitions,
                capture=False,
                fetch_configs=False,
            )
        )
        print(source_version(snapshot))
        return []

    output_dir = args.output_dir or Path('data') / COLLECTION
    if args.save_snapshot and args.save_snapshot.resolve().is_relative_to(
        output_dir.resolve()
    ):
        raise SystemExit(
            '--save-snapshot must point outside --output-dir so the '
            'validator cannot mistake raw snapshots for evaluation data'
        )

    if args.snapshot_json:
        snapshot = json.loads(args.snapshot_json.read_text(encoding='utf-8'))
    else:
        snapshot = fetch_live_snapshot(
            github_commit=args.github_commit,
            competitions=args.competitions,
        )
        if args.save_snapshot:
            args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
            args.save_snapshot.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )

    result = convert_snapshot(
        snapshot,
        output_dir,
        str(time.time()),
        resolve=not args.no_registry_resolve,
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} rows, '
        f'{len(paths)} model logs, {len(result.exclusions)} exclusions, '
        f'{len(result.failures)} failures'
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(output_dir),
        )
        print(f'conversion report: {report}')
    if result.failures:
        result.raise_if_incomplete()
    return paths


if __name__ == '__main__':
    run(parse_args())
