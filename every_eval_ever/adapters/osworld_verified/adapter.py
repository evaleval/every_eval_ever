"""Convert the OSWorld-Verified official leaderboard to the Every Eval Ever schema.

Data source:
- Leaderboard website: https://os-world.github.io/
- Official workbook: https://raw.githubusercontent.com/OS-World/OS-World.github.io/main/static/data/osworld_verified_results.xlsx
- Verified trajectories: https://huggingface.co/datasets/xlangai/ubuntu_osworld_verified_trajs
- Paper: https://arxiv.org/abs/2404.07972 (NeurIPS 2024, XLang Lab, HKU)

Follows the official website's ``aggregateByModelAndSteps`` semantics:
placeholder rows (``🚧``, ``-``, empty/non-numeric success rate) are reported
as exclusions; valid rows are grouped by ``(Model, Max steps)`` to emit the
mean overall success rate (0–100 percent scale), sample standard error across
multiple runs when ``runs_count > 1``, and per-application success rates across
the 10 OSWorld domains (``chrome``, ``gimp``, ``libreoffice_calc``,
``libreoffice_impress``, ``libreoffice_writer``, ``multi_apps``, ``os``,
``thunderbird``, ``vlc``, ``vs_code``).

Zero extra dependencies: parses ``.xlsx`` workbooks directly with stdlib
``zipfile`` and ``xml.etree.ElementTree``.

Usage:
    uv run python -m every_eval_ever.adapters.osworld_verified.adapter
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import requests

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
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    raw_capture,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers import eval_card_registry as registry_mod
from every_eval_ever.helpers.fetch import DEFAULT_TIMEOUT, FetchError

COLLECTION = 'osworld-verified'
OUTPUT_DIR = f'/tmp/{COLLECTION}-smoke/data/{COLLECTION}'
SITE_URL = 'https://os-world.github.io/'
XLSX_URL = (
    'https://raw.githubusercontent.com/OS-World/OS-World.github.io/'
    'main/static/data/osworld_verified_results.xlsx'
)
DATASET_URL = (
    'https://huggingface.co/datasets/xlangai/ubuntu_osworld_verified_trajs'
)
PAPER_URL = 'https://arxiv.org/abs/2404.07972'
SOURCE_ORG = 'XLang Lab, The University of Hong Kong'
SOURCE_ORG_URL = 'https://xlang.ai'

#: Ten OSWorld-Verified application/domain breakdown columns in the workbook.
APP_DOMAINS: tuple[str, ...] = (
    'chrome',
    'gimp',
    'libreoffice_calc',
    'libreoffice_impress',
    'libreoffice_writer',
    'multi_apps',
    'os',
    'thunderbird',
    'vlc',
    'vs_code',
)

#: Single-organization aliases not directly indexed in the vendored registry.
_SINGLE_ORG_ALIASES: dict[str, str] = {
    'alibaba cloud, qwen team': 'alibaba',
    'qwen team, alibaba group': 'alibaba',
    'tongyi lab, alibaba group': 'alibaba',
    'meta superintelligence labs': 'meta',
    'bytedance seed': 'bytedance',
    'simular research': 'simular',
}

#: Strictly closed-weights API-only developers when approach is a foundation model.
_CLOSED_API_DEVELOPERS = frozenset({'openai', 'anthropic', 'google', 'xai'})

_EXCEL_EPOCH = date(1899, 12, 30)
_SPREADSHEET_NS = {
    's': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
}
_FRACTION_RE = re.compile(r'^\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*$')
_PLACEHOLDER_MARKERS = frozenset({'', '-', '–', '—', '🚧', 'n/a', 'na', 'tbd'})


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


def _col_index(cell_ref: str) -> int:
    letters = ''.join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord('A') + 1)
    return idx - 1


def parse_xlsx_rows(xlsx_bytes: bytes) -> list[dict[str, str]]:
    """Parse the first worksheet of an ``.xlsx`` workbook into header-keyed dicts."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(xlsx_bytes))
    except zipfile.BadZipFile as exc:
        raise ValueError(f'Invalid .xlsx workbook: {exc}') from exc

    with zf:
        shared_strings: list[str] = []
        if 'xl/sharedStrings.xml' in zf.namelist():
            ss_root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in ss_root.findall('s:si', _SPREADSHEET_NS):
                text = ''.join(
                    t.text or '' for t in si.findall('.//s:t', _SPREADSHEET_NS)
                )
                shared_strings.append(text)

        sheet_name = 'xl/worksheets/sheet1.xml'
        if sheet_name not in zf.namelist():
            sheets = sorted(
                n
                for n in zf.namelist()
                if n.startswith('xl/worksheets/sheet') and n.endswith('.xml')
            )
            if not sheets:
                raise ValueError('Workbook contains no worksheets')
            sheet_name = sheets[0]

        sheet_root = ET.fromstring(zf.read(sheet_name))
        raw_rows: list[list[str]] = []
        for row_el in sheet_root.findall(
            './/s:sheetData/s:row', _SPREADSHEET_NS
        ):
            cells: dict[int, str] = {}
            for cell_el in row_el.findall('s:c', _SPREADSHEET_NS):
                ref = cell_el.attrib.get('r', '')
                if not ref:
                    continue
                ci = _col_index(ref)
                cell_type = cell_el.attrib.get('t')
                v_el = cell_el.find('s:v', _SPREADSHEET_NS)
                is_el = cell_el.find('s:is', _SPREADSHEET_NS)
                if v_el is not None:
                    raw_val = v_el.text or ''
                    if cell_type == 's':
                        val = shared_strings[int(raw_val)]
                    else:
                        val = raw_val
                elif is_el is not None:
                    val = ''.join(
                        t.text or ''
                        for t in is_el.findall('.//s:t', _SPREADSHEET_NS)
                    )
                else:
                    val = ''
                cells[ci] = val
            if cells:
                width = max(cells) + 1
                arr = [cells.get(i, '') for i in range(width)]
                if any(v.strip() for v in arr):
                    raw_rows.append(arr)

    if not raw_rows:
        raise ValueError('OSWorld-Verified worksheet is empty')

    headers = [h.strip() for h in raw_rows[0]]
    required = {'Model', 'Max steps', 'Success rate'}
    missing = required - set(headers)
    if missing:
        raise ValueError(
            f'OSWorld-Verified worksheet missing required columns: {sorted(missing)}'
        )

    records: list[dict[str, str]] = []
    for row in raw_rows[1:]:
        padded = row + [''] * max(0, len(headers) - len(row))
        entry = {
            headers[i]: padded[i].strip()
            for i in range(len(headers))
            if headers[i]
        }
        if entry.get('Model'):
            records.append(entry)
    return records


def fetch_xlsx_bytes() -> bytes:
    """Fetch the live OSWorld-Verified ``.xlsx`` workbook with raw capture."""
    headers = {'User-Agent': 'every-eval-ever/osworld-verified-adapter'}
    try:
        response = requests.get(
            XLSX_URL,
            timeout=DEFAULT_TIMEOUT,
            headers=headers,
            allow_redirects=True,
        )
        response.raise_for_status()
        raw_capture.record(
            url=response.url,
            content=response.content,
            content_type=response.headers.get('Content-Type'),
        )
        return response.content
    except requests.exceptions.RequestException as exc:
        raise FetchError(f'Failed to fetch {XLSX_URL}: {exc}') from exc


def load_rows(path: Path) -> list[dict[str, str]]:
    """Load rows from a local ``.xlsx`` workbook or extracted JSON snapshot."""
    if path.suffix.lower() == '.json':
        loaded = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(loaded, list):
            raise ValueError(f'{path} JSON root must be a list of row dicts')
        return [
            {str(k): str(v) for k, v in row.items()}
            for row in loaded
            if isinstance(row, dict)
        ]
    return parse_xlsx_rows(path.read_bytes())


def _parse_excel_date(value: str) -> str | None:
    s = value.strip()
    if not s:
        return None
    if re.fullmatch(r'\d{4}-\d{2}-\d{2}', s):
        return s
    try:
        serial = float(s)
    except ValueError:
        return None
    if not math.isfinite(serial) or serial < 1:
        return None
    return (_EXCEL_EPOCH + timedelta(days=int(serial))).isoformat()


def _parse_fraction(value: str) -> tuple[float, int] | None:
    match = _FRACTION_RE.match(value.strip())
    if match is None:
        return None
    passed = float(match.group(1))
    total_f = float(match.group(2))
    if (
        not math.isfinite(passed)
        or not math.isfinite(total_f)
        or total_f <= 0
        or not total_f.is_integer()
        or passed < 0
        or passed > total_f + 1e-6
    ):
        return None
    return passed, int(total_f)


def _is_yes(value: str) -> bool:
    return value.strip().lower() in ('yes', 'true', '1', 'y')


def _resolve_developer(
    institution: str, registry: registry_mod.Registry
) -> tuple[str, str, dict[str, Any]]:
    raw = institution.strip()
    if not raw:
        return 'unattributed', 'unattributed', {}
    if '&' in raw:
        slug = slugify(raw)
        return raw, slug, {'collaboration_institution': raw}

    normalized_key = _SINGLE_ORG_ALIASES.get(raw.lower(), raw)
    res = registry.org(normalized_key)
    canonical = res.canonical_id
    if canonical is not None:
        return canonical, slugify(canonical), res.provenance('developer')
    slug = slugify(normalized_key)
    return raw, slug, res.provenance('developer')


def source_version(rows: list[dict[str, str]]) -> str:
    """Return a deterministic freshness token over the parsed workbook rows."""
    blob = json.dumps(rows, sort_keys=True).encode('utf-8')
    return f'{len(rows)}:{hashlib.sha256(blob).hexdigest()[:16]}'


def _group_valid_rows(
    rows: list[dict[str, str]],
) -> tuple[
    dict[tuple[str, str], list[dict[str, str]]], list[SourceRecordExclusion]
]:
    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    exclusions: list[SourceRecordExclusion] = []

    for idx, row in enumerate(rows, start=2):
        model_name = (row.get('Model') or '').strip()
        if not model_name:
            continue
        raw_sr = (row.get('Success rate') or '').strip()
        if raw_sr.lower() in _PLACEHOLDER_MARKERS:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f'row {idx}: {model_name}',
                    reason=(
                        f'placeholder or missing Success rate ({raw_sr!r}); '
                        'excluded by OSWorld-Verified leaderboard'
                    ),
                )
            )
            continue
        try:
            rate = float(raw_sr)
        except ValueError:
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f'row {idx}: {model_name}',
                    reason=(
                        f'non-numeric Success rate ({raw_sr!r}); '
                        'excluded by OSWorld-Verified leaderboard'
                    ),
                )
            )
            continue
        if not math.isfinite(rate):
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=f'row {idx}: {model_name}',
                    reason=f'non-finite Success rate ({raw_sr!r})',
                )
            )
            continue
        max_steps = (row.get('Max steps') or '').strip()
        groups[(model_name, max_steps)].append(row)

    return groups, exclusions


def convert_group(
    *,
    model_name: str,
    max_steps: str,
    runs: list[dict[str, str]],
    retrieved_ts: str,
    registry: registry_mod.Registry,
) -> tuple[EvaluationLog, str, str]:
    """Convert one ``(Model, Max steps)`` group into an EvaluationLog."""
    name = require_identity(model_name, 'Model')
    steps_label = max_steps or 'unspecified'
    steps_slug = slugify(steps_label)

    rates: list[float] = []
    totals: list[int] = []
    dates: list[str] = []
    has_a11y = False
    has_code = False
    has_multi_rollout = False
    institution = ''
    approach = ''
    paper_link = ''
    paper_authors = ''

    for r in runs:
        rate = require_finite_number(float(r['Success rate']), 'Success rate')
        if not 0.0 <= rate <= 100.0:
            raise ValueError(
                f'Success rate must be between 0 and 100, got {rate!r}'
            )
        rates.append(rate)
        frac = _parse_fraction(r.get('Success/Total', ''))
        if frac is not None:
            totals.append(frac[1])
        iso_date = _parse_excel_date(r.get('Date', ''))
        if iso_date is not None:
            dates.append(iso_date)
        has_a11y = has_a11y or _is_yes(r.get('Additional a11y tree used', ''))
        has_code = has_code or _is_yes(
            r.get('Additional coding-based action', '')
        )
        has_multi_rollout = has_multi_rollout or _is_yes(
            r.get('Multiple rollout', '')
        )
        if not institution and r.get('Institution'):
            institution = r['Institution']
        if not approach and r.get('Approach type'):
            approach = r['Approach type']
        if not paper_link and r.get('PaperLink'):
            paper_link = r['PaperLink']
        if not paper_authors and r.get('PaperAuthors'):
            paper_authors = r['PaperAuthors']

    mean_rate = sum(rates) / len(rates)
    pop_std = (
        math.sqrt(sum((x - mean_rate) ** 2 for x in rates) / len(rates))
        if len(rates) > 1
        else None
    )
    std_err: StandardError | None = None
    if len(rates) > 1:
        sample_var = sum((x - mean_rate) ** 2 for x in rates) / (len(rates) - 1)
        std_err = StandardError(
            value=math.sqrt(sample_var) / math.sqrt(len(rates)),
            method='analytic',
        )

    common_total = totals[0] if totals and len(set(totals)) == 1 else None
    latest_date = max(dates) if dates else None

    developer, dev_slug, dev_prov = _resolve_developer(institution, registry)
    model_slug = slugify(name)
    eval_id = f'{COLLECTION}/{dev_slug}/{model_slug}/steps-{steps_slug}'

    is_foundation_e2e = (
        approach in ('General model', 'Specialized model')
        and not has_a11y
        and not has_code
    )
    is_closed_foundation = (
        approach in ('General model', 'Specialized model')
        and dev_slug in _CLOSED_API_DEVELOPERS
    )

    source_data = SourceDataUrl(
        dataset_name='osworld-verified',
        source_type='url',
        url=[SITE_URL, DATASET_URL],
        additional_details=_details(
            {
                'workbook_url': XLSX_URL,
                'max_steps': steps_label,
                'task_count': common_total,
            }
        ),
    )

    gen_cfg = GenerationConfig(
        additional_details=_details(
            {
                'max_steps': steps_label,
                'approach_type': approach or None,
                'additional_a11y_tree_used': has_a11y,
                'additional_coding_action_used': has_code,
                'multiple_rollout': has_multi_rollout,
                'is_foundation_e2e_gui': is_foundation_e2e,
            }
        )
    )

    overall_details: dict[str, Any] = {
        'aggregation_level': 'overall',
        'runs_count': len(rates),
        'max_steps': steps_label,
        'population_std_dev': round(pop_std, 4)
        if pop_std is not None
        else None,
    }
    if totals and common_total is None:
        overall_details['per_run_task_totals'] = totals

    uncertainty = (
        Uncertainty(standard_error=std_err, num_samples=common_total)
        if (std_err is not None or common_total is not None)
        else None
    )

    results: list[EvaluationResult] = [
        EvaluationResult(
            evaluation_result_id=f'{eval_id}#overall.success_rate',
            evaluation_name=f'{COLLECTION}.overall.success_rate',
            source_data=source_data,
            evaluation_timestamp=latest_date,
            metric_config=MetricConfig(
                evaluation_description=(
                    f'OSWorld-Verified overall task success rate (%) at '
                    f'max_steps={steps_label} across {len(rates)} run(s).'
                ),
                metric_id='osworld_verified.success_rate',
                metric_name='Success Rate',
                metric_kind='success_rate',
                metric_unit='percent',
                lower_is_better=False,
                score_type=ScoreType.continuous,
                min_score=0.0,
                max_score=100.0,
            ),
            score_details=ScoreDetails(
                score=round(mean_rate, 4),
                details=_details(overall_details),
                uncertainty=uncertainty,
            ),
            generation_config=gen_cfg,
        )
    ]

    for app_col in APP_DOMAINS:
        app_rates: list[float] = []
        app_totals: list[int] = []
        for r in runs:
            parsed = _parse_fraction(r.get(app_col, ''))
            if parsed is not None:
                passed, total = parsed
                app_rates.append((passed / total) * 100.0)
                app_totals.append(total)
        if not app_rates:
            continue
        app_mean = sum(app_rates) / len(app_rates)
        app_total = app_totals[0] if len(set(app_totals)) == 1 else None
        app_se: StandardError | None = None
        if len(app_rates) > 1:
            app_var = sum((x - app_mean) ** 2 for x in app_rates) / (
                len(app_rates) - 1
            )
            app_se = StandardError(
                value=math.sqrt(app_var) / math.sqrt(len(app_rates)),
                method='analytic',
            )
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{eval_id}#app.{app_col}.success_rate',
                evaluation_name=f'{COLLECTION}.app.{app_col}.success_rate',
                source_data=source_data,
                evaluation_timestamp=latest_date,
                metric_config=MetricConfig(
                    evaluation_description=(
                        f'OSWorld-Verified {app_col} domain success rate (%) '
                        f'at max_steps={steps_label} across {len(app_rates)} '
                        'run(s).'
                    ),
                    metric_id='osworld_verified.success_rate',
                    metric_name='Success Rate',
                    metric_kind='success_rate',
                    metric_unit='percent',
                    lower_is_better=False,
                    score_type=ScoreType.continuous,
                    min_score=0.0,
                    max_score=100.0,
                ),
                score_details=ScoreDetails(
                    score=round(app_mean, 4),
                    details=_details(
                        {
                            'aggregation_level': f'app:{app_col}',
                            'runs_count': len(app_rates),
                            'max_steps': steps_label,
                        }
                    ),
                    uncertainty=(
                        Uncertainty(
                            standard_error=app_se, num_samples=app_total
                        )
                        if (app_se is not None or app_total is not None)
                        else None
                    ),
                ),
                generation_config=gen_cfg,
            )
        )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=eval_id,
        retrieved_timestamp=retrieved_ts,
        evaluation_timestamp=latest_date,
        source_metadata=SourceMetadata(
            source_name='OSWorld-Verified Leaderboard',
            source_type='documentation',
            source_organization_name=SOURCE_ORG,
            source_organization_url=SOURCE_ORG_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_details(
                {
                    'leaderboard_url': SITE_URL,
                    'workbook_url': XLSX_URL,
                    'paper_url': PAPER_URL,
                    'dataset_url': DATASET_URL,
                    'model_paper_url': paper_link or None,
                    'model_paper_authors': paper_authors or None,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='osworld',
            version='verified',
            additional_details=_details(
                registry.harness('osworld').provenance('harness')
            ),
        ),
        model_info=ModelInfo(
            name=name,
            id=f'{dev_slug}/{model_slug}',
            developer=developer,
            additional_details=_details(
                {
                    'deployment_type': (
                        'externally_managed'
                        if is_closed_foundation
                        else 'unknown'
                    ),
                    'model_availability': (
                        'closed_weights' if is_closed_foundation else 'unknown'
                    ),
                    'model_id_verified': 'false',
                    'model_id_source': 'leaderboard_labels',
                    'source_institution': institution or None,
                    'approach_type': approach or None,
                    **dev_prov,
                }
            ),
        ),
        evaluation_results=results,
    )
    return log, dev_slug, model_slug


def convert_rows(
    rows: list[dict[str, str]],
    output_dir: Path,
    *,
    retrieved_timestamp: str | None = None,
    registry: registry_mod.Registry | None = None,
) -> SourceConversionResult[EvaluationLogOutput]:
    """Convert all OSWorld-Verified workbook rows grouped by ``(Model, Max steps)``."""
    ts = retrieved_timestamp or str(time.time())
    reg = registry if registry is not None else registry_mod.Registry()
    groups, exclusions = _group_valid_rows(rows)

    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []

    for (model_name, max_steps), runs in groups.items():
        try:
            log, dev_slug, model_slug = convert_group(
                model_name=model_name,
                max_steps=max_steps,
                runs=runs,
                retrieved_ts=ts,
                registry=reg,
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=EvaluationLog.model_validate(log.model_dump()),
                    base_dir=output_dir,
                    developer=dev_slug,
                    model_name=model_slug,
                )
            )
        except Exception as err:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'{model_name} (max_steps={max_steps})',
                    reason=str(err),
                    source_record={
                        'Model': model_name,
                        'Max steps': max_steps,
                        'runs': len(runs),
                    },
                )
            )

    if not outputs and not failures:
        failures.append(
            SourceRecordFailure(
                source_ref='OSWorld-Verified',
                reason='converted 0 model records',
            )
        )

    return SourceConversionResult(
        source_name='OSWorld-Verified Leaderboard',
        total_records=len(groups) + len(exclusions),
        records=outputs,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert the OSWorld-Verified official leaderboard.'
    )
    parser.add_argument(
        '--input-file',
        type=Path,
        help='Replay a saved .xlsx workbook or extracted JSON rows snapshot offline.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help='Save parsed workbook rows as JSON outside --output-dir.',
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
        help='Skip eval-card-registry lookups and keep source institution names.',
    )
    parser.add_argument(
        '--registry-live',
        action='store_true',
        help='Also consult the hosted registry for values the snapshot lacks.',
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print a freshness token for the current workbook and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = (
        load_rows(args.input_file)
        if args.input_file is not None
        else parse_xlsx_rows(fetch_xlsx_bytes())
    )
    if args.emit_source_version:
        print(source_version(rows))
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
            json.dumps(rows, indent=2) + '\n', encoding='utf-8'
        )

    reg = registry_mod.Registry(
        enabled=not args.no_registry_resolve, live=args.registry_live
    )
    result = convert_rows(rows, args.output_dir, registry=reg)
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
