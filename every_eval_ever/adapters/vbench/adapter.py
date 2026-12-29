"""Convert the VBench text-to-video leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard: https://huggingface.co/spaces/Vchitect/VBench_Leaderboard
- Paper: https://arxiv.org/abs/2311.17982
- Metric code: https://github.com/Vchitect/VBench

The Space is a Gradio app whose ``/config`` document carries the tables it
renders. This adapter converts the table of the "VBench 1.0" tab: one row per
text-to-video model, with 16 dimension scores and three composite scores.

Usage:
    uv run python -m every_eval_ever.adapters.vbench.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, NamedTuple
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
    SourceDataUrl,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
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

COLLECTION = 'vbench'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
CONFIG_URL = 'https://vchitect-vbench-leaderboard.hf.space/config'
LEADERBOARD_URL = 'https://huggingface.co/spaces/Vchitect/VBench_Leaderboard'
PROMPTS_URL = 'https://github.com/Vchitect/VBench/tree/master/prompts'
REPO_URL = 'https://github.com/Vchitect/VBench'
PAPER_URL = 'https://arxiv.org/abs/2311.17982'
TAB_LABEL = 'VBench 1.0'
#: The benchmark authors' own GitHub organization.
BENCHMARK_ORG = 'Vchitect'

MODEL_COLUMN = 'Model Name (clickable)'
INFO_COLUMNS = (
    MODEL_COLUMN,
    'Certification',
    'Sampled by',
    'Evaluated by',
    'Accessibility',
    'Date',
)
COMPOSITES = {
    'Total Score': (
        'Weighted mean of the quality score (weight 4) and the semantic score '
        '(weight 1)'
    ),
    'Quality Score': 'Weighted mean of the 7 normalized video quality dimensions',
    'Semantic Score': (
        'Mean of the 9 normalized video-condition consistency dimensions'
    ),
}


class Dimension(NamedTuple):
    """One leaderboard column: what it measures, and its range in percent."""

    description: str
    #: ``None`` where the scorer is a regression head without a fixed range.
    bounds: tuple[float, float] | None


_SHARE = (0.0, 100.0)
#: Cosine similarities the metric code does not clamp at zero.
_COSINE = (-100.0, 100.0)
#: Bounds come from the metric code in ``vbench/<dimension>.py``.
DIMENSIONS = {
    'subject consistency': Dimension(
        'DINO feature similarity of the subject across frames', _SHARE
    ),
    'background consistency': Dimension(
        'CLIP feature similarity of the background across frames', _SHARE
    ),
    'temporal flickering': Dimension(
        'Absence of local flicker, from the mean absolute difference of '
        'static frames',
        _SHARE,
    ),
    'motion smoothness': Dimension(
        'Agreement of dropped frames with frames interpolated by a motion prior',
        _SHARE,
    ),
    'dynamic degree': Dimension(
        'Share of videos with large motion, from RAFT optical flow', _SHARE
    ),
    'aesthetic quality': Dimension(
        'LAION aesthetic predictor score divided by 10', None
    ),
    'imaging quality': Dimension(
        'MUSIQ image quality score divided by 100', None
    ),
    'object class': Dimension(
        'Share of frames where the prompted object is detected', _SHARE
    ),
    'multiple objects': Dimension(
        'Share of frames where all prompted objects are detected', _SHARE
    ),
    'human action': Dimension(
        'Share of videos where the prompted human action is recognized', _SHARE
    ),
    'color': Dimension(
        'Share of videos where the prompted object has the prompted color',
        _SHARE,
    ),
    'spatial relationship': Dimension(
        'Rule-based score of the layout of the two prompted objects', _SHARE
    ),
    'scene': Dimension(
        'Share of frames whose caption matches the prompted scene', _SHARE
    ),
    'appearance style': Dimension(
        'CLIP similarity of frames and the prompted style', _COSINE
    ),
    'temporal style': Dimension(
        'ViCLIP similarity of the video and the prompted temporal style',
        _COSINE,
    ),
    'overall consistency': Dimension(
        'ViCLIP similarity of the video and the full prompt', _COSINE
    ),
}

#: The label names the developer, and its links lead only to a paper page.
LABEL_DEVELOPERS = {'STIV (Apple)': 'apple'}
#: GitHub owners that publish their weights under another Hugging Face name.
GITHUB_TO_HF_OWNER = {'Wan-Video': 'Wan-AI'}
#: Hosts whose first path component is not a model developer.
SHARED_HOSTS = frozenset(
    {'arxiv.org', 'www.arxiv.org', 'github.com', 'huggingface.co'}
)
HF_NON_MODEL_PATHS = frozenset(
    {'collections', 'datasets', 'docs', 'papers', 'spaces'}
)

_LINK_RE = re.compile(r'^\s*\[(?P<text>.*?)\]\((?P<url>\S*?)\)\s*$')
_PAREN_RE = re.compile(r'\s*\(([^()]*)\)')
_YEAR_RE = re.compile(r'20\d\d-\d\d')
_SAMPLING_RE = re.compile(r'prompt-optimized|diffusers|\b\d+s\b', re.IGNORECASE)


class Owner(NamedTuple):
    """Who a leaderboard link says publishes the model."""

    namespace: str
    evidence: str
    hf_repo: str | None = None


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


def split_link(cell: Any) -> tuple[str, str | None]:
    """Split a ``[text](url)`` cell; a plain cell has no URL."""
    text = str(cell or '').strip()
    match = _LINK_RE.match(text)
    if match is None:
        return text, None
    return match['text'].strip(), match['url'] or None


def split_label(label: str) -> tuple[str, str | None]:
    """Separate the model name from how its videos were sampled.

    ``CogVideoX-5B (SAT prompt-optimized)`` is a sampling setting of
    ``CogVideoX-5B``. Dated labels such as ``Kling (2024-07 ...)`` stay whole,
    because the date identifies a model snapshot.
    """
    settings: list[str] = []

    def _take(match: re.Match[str]) -> str:
        content = match[1].strip()
        if _YEAR_RE.search(content) or not _SAMPLING_RE.search(content):
            return match[0]
        settings.append(content)
        return ''

    name = _PAREN_RE.sub(_take, label).strip()
    return name or label, '; '.join(settings) or None


def _owner_from_url(url: str) -> Owner | None:
    parsed = urlparse(url)
    host = (parsed.hostname or '').lower()
    parts = [part for part in parsed.path.split('/') if part]
    if (
        host == 'huggingface.co'
        and len(parts) >= 2
        and parts[0] not in HF_NON_MODEL_PATHS
    ):
        return Owner(parts[0], 'huggingface_repo', f'{parts[0]}/{parts[1]}')
    if host == 'github.com' and parts:
        owner = GITHUB_TO_HF_OWNER.get(parts[0], parts[0])
        return Owner(owner, 'github_owner')
    if host.endswith('.github.io'):
        return Owner(host.split('.')[0], 'github_pages')
    if not host or host in SHARED_HOSTS or '.' not in host:
        return None
    return Owner(host.split('.')[-2], 'website_domain')


_EVIDENCE_ORDER = (
    'huggingface_repo',
    'github_owner',
    'github_pages',
    'website_domain',
)


def find_owner(label: str, urls: list[str | None]) -> Owner:
    """Name the publisher from the row's own links, most specific link first."""
    if label in LABEL_DEVELOPERS:
        return Owner(LABEL_DEVELOPERS[label], 'model_label')
    owners = [owner for url in urls if url and (owner := _owner_from_url(url))]
    if not owners:
        raise ValueError(f'no link names a developer for {label!r}')
    return min(owners, key=lambda o: _EVIDENCE_ORDER.index(o.evidence))


def _find_node(node: dict[str, Any], node_id: int) -> dict[str, Any] | None:
    if node.get('id') == node_id:
        return node
    for child in node.get('children') or []:
        found = _find_node(child, node_id)
        if found is not None:
            return found
    return None


def _descendant_ids(node: dict[str, Any]) -> set[int]:
    ids = {node.get('id')}
    for child in node.get('children') or []:
        ids |= _descendant_ids(child)
    return ids


def extract_table(config: dict[str, Any]) -> dict[str, Any]:
    """Return ``{'headers', 'data'}`` of the VBench 1.0 tab."""
    components = config.get('components')
    if not isinstance(components, list):
        raise ValueError('Gradio config has no components list')
    tabs = [
        c['id']
        for c in components
        if c.get('type') == 'tabitem'
        and TAB_LABEL in str((c.get('props') or {}).get('label'))
    ]
    if len(tabs) != 1:
        raise ValueError(
            f'expected one {TAB_LABEL!r} tab in the config, found {len(tabs)}'
        )
    node = _find_node(config.get('layout') or {}, tabs[0])
    if node is None:
        raise ValueError(f'the {TAB_LABEL!r} tab is missing from the layout')
    inside = _descendant_ids(node)
    tables = [
        value
        for c in components
        if c.get('type') == 'dataframe'
        and c.get('id') in inside
        and isinstance(value := (c.get('props') or {}).get('value'), dict)
        and MODEL_COLUMN in (value.get('headers') or [])
    ]
    if len(tables) != 1:
        raise ValueError(
            f'expected one model table in the {TAB_LABEL!r} tab, '
            f'found {len(tables)}'
        )
    return {'headers': tables[0]['headers'], 'data': tables[0]['data']}


def load_table(path: Path) -> dict[str, Any]:
    """Load a saved table, or the full Gradio config, from disk."""
    loaded = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(loaded, dict):
        raise ValueError(f'{path} JSON root must be an object')
    return extract_table(loaded) if 'components' in loaded else loaded


def table_rows(table: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the rows keyed by column, after checking the columns exist."""
    headers = table.get('headers')
    data = table.get('data')
    if not isinstance(headers, list) or not isinstance(data, list):
        raise ValueError('VBench table needs headers and data lists')
    missing = [
        c for c in (*INFO_COLUMNS, *COMPOSITES, *DIMENSIONS) if c not in headers
    ]
    if missing:
        raise ValueError(f'VBench table is missing columns: {missing}')
    return [dict(zip(headers, row, strict=True)) for row in data]


def source_version(table: dict[str, Any]) -> str:
    """Return a deterministic freshness token for the table."""
    rows = sorted(
        json.dumps(row, sort_keys=True, ensure_ascii=False)
        for row in table_rows(table)
    )
    digest = hashlib.sha256('\n'.join(rows).encode('utf-8')).hexdigest()
    return f'{len(rows)}:{digest[:16]}'


def _percent(value: Any, column: str) -> float:
    text = str(value).strip()
    if not text.endswith('%'):
        raise ValueError(f'{column} is not a percentage: {value!r}')
    return require_finite_number(float(text[:-1]), column)


def _deployment(accessibility: str) -> tuple[str, str]:
    """Map the leaderboard's access label to the two deployment axes."""
    key = accessibility.replace(' ', '').lower()
    return {
        'api': ('externally_managed', 'unknown'),
        'opensource': ('unknown', 'open_weights'),
        'closesource': ('unknown', 'closed_weights'),
    }.get(key, ('unknown', 'unknown'))


def _metric_config(column: str) -> MetricConfig:
    slug = column.lower().replace(' ', '_')
    dimension = DIMENSIONS.get(column)
    bounds = dimension.bounds if dimension else None
    if dimension:
        description, kind = dimension.description, 'video_quality_dimension'
        unknown = 'regression score without a fixed range'
    else:
        description, kind = COMPOSITES[column], 'composite_score'
        unknown = (
            'built from fixed-range normalizations that a score can exceed'
        )
    return MetricConfig(
        evaluation_description=description,
        metric_id=f'{COLLECTION}.{slug}',
        metric_name=column.lower(),
        metric_kind=kind,
        metric_unit='percent',
        lower_is_better=False,
        score_type=ScoreType.continuous if bounds else None,
        min_score=bounds[0] if bounds else None,
        max_score=bounds[1] if bounds else None,
        additional_details=(
            None
            if bounds
            else {'bounds_status': 'unknown', 'bounds_reason': unknown}
        ),
    )


def convert_row(
    row: dict[str, Any],
    *,
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one leaderboard row into an EvaluationLog."""
    label, model_url = split_link(row[MODEL_COLUMN])
    label = require_identity(label, MODEL_COLUMN)
    accessibility, access_url = split_link(row['Accessibility'])
    sampled_by, videos_url = split_link(row['Sampled by'])
    evaluated_by, _ = split_link(row['Evaluated by'])
    date = str(row['Date']).strip()
    datetime.strptime(date, '%Y-%m-%d')

    model_name, sampling = split_label(label)
    owner = find_owner(label, [model_url, access_url])
    org = registry.org(owner.namespace)
    if owner.hf_repo:
        developer_dir, model_dir = owner.hf_repo.split('/')
    else:
        developer_dir = (
            registry_mod.hf_namespace_of(org.canonical_id or '')
            or org.canonical_id
            or owner.namespace
        )
        model_dir = slugify(model_name)

    # Keyed on the source's own label, which the registry cannot re-map.
    evaluation_id = (
        f'{COLLECTION}/{slugify(owner.namespace)}/{slugify(label)}/{date}'
    )
    source_data = SourceDataUrl(
        dataset_name=COLLECTION,
        source_type='url',
        url=[PROMPTS_URL, LEADERBOARD_URL],
    )
    results = [
        EvaluationResult(
            evaluation_result_id=f'{evaluation_id}#{column.lower()}',
            evaluation_name=(
                f'{COLLECTION}.{column.lower().replace(" ", "_")}'
            ),
            source_data=source_data,
            evaluation_timestamp=date,
            metric_config=_metric_config(column),
            score_details=ScoreDetails(
                score=_percent(row[column], column),
                details={
                    'aggregation_level': (
                        'composite' if column in COMPOSITES else 'dimension'
                    ),
                    'source_value': str(row[column]),
                },
            ),
            generation_config=(
                GenerationConfig(
                    additional_details={'sampling_setting': sampling}
                )
                if sampling
                else None
            ),
        )
        for column in (*COMPOSITES, *DIMENSIONS)
    ]

    deployment_type, availability = _deployment(accessibility)
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_ts,
        evaluation_timestamp=date,
        source_metadata=SourceMetadata(
            source_name='VBench Leaderboard',
            source_type='documentation',
            source_organization_name='VBench Team',
            source_organization_url='https://vchitect.github.io/VBench-project/',
            evaluator_relationship=(
                EvaluatorRelationship.first_party
                if owner.namespace == BENCHMARK_ORG
                else EvaluatorRelationship.third_party
            ),
            additional_details=_details(
                {
                    'leaderboard_url': LEADERBOARD_URL,
                    'leaderboard_tab': TAB_LABEL,
                    'paper_url': PAPER_URL,
                    'evaluated_by': evaluated_by or None,
                    'videos_sampled_by': sampled_by or None,
                    'sampled_videos_url': videos_url,
                    'certification': (
                        re.sub(
                            r'[^\w ]', '', str(row['Certification'] or '')
                        ).strip()
                        or None
                    ),
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='vbench',
            version='unknown',
            additional_details={'repository': REPO_URL},
        ),
        model_info=ModelInfo(
            name=label,
            id=f'{developer_dir}/{model_dir}',
            developer=org.canonical_id or owner.namespace,
            additional_details=_details(
                {
                    'deployment_type': deployment_type,
                    'model_availability': availability,
                    'model_id_verified': 'false',
                    'model_id_source': (
                        'leaderboard_hf_link'
                        if owner.hf_repo
                        else 'leaderboard_label'
                    ),
                    'developer_evidence': owner.evidence,
                    'model_url': model_url,
                    'access_label': accessibility or None,
                    **org.provenance('developer'),
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, developer_dir, model_dir


def convert_table(
    table: dict[str, Any],
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert every model row, keeping an account of rows that fail."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()
    rows = table_rows(table)
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    seen: set[str] = set()
    for index, row in enumerate(rows):
        try:
            log, developer, model = convert_row(
                row, retrieved_ts=ts, registry=reg
            )
            if log.evaluation_id in seen:
                raise ValueError(f'duplicate row for {log.evaluation_id}')
            seen.add(log.evaluation_id)
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=developer,
                    model_name=model,
                )
            )
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=str(row.get(MODEL_COLUMN) or f'rows[{index}]'),
                    reason=str(err),
                    source_record=row,
                )
            )
    if not rows:
        failures.append(
            SourceRecordFailure(
                source_ref=LEADERBOARD_URL, reason='the table has no rows'
            )
        )
    return SourceConversionResult(
        source_name=f'VBench Leaderboard ({TAB_LABEL})',
        total_records=len(rows),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the VBench text-to-video leaderboard.'
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Replay a saved table or Gradio config offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save the extracted table outside --output-dir.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--failure-report', type=Path, help='Write rejected rows here.'
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Skip eval-card-registry lookups and keep source developer names.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the table and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    table = (
        load_table(args.input_json)
        if args.input_json is not None
        else extract_table(fetch_json(CONFIG_URL))
    )
    if args.emit_source_version:
        print(source_version(table))
        return 0
    if args.save_raw_json is not None:
        raw_path = args.save_raw_json.resolve()
        if raw_path.is_relative_to(args.output_dir.resolve()):
            raise SystemExit('--save-raw-json must point outside --output-dir')
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(
            json.dumps(table, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )

    result = convert_table(
        table,
        args.output_dir,
        registry=registry_mod.Registry(enabled=not args.no_registry_resolve),
    )
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f'Generated {len(paths)} files in {args.output_dir}/')
    if result.failures:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Provenance report: {report_path}')
        result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
