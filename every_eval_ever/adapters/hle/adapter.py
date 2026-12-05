#!/usr/bin/env python3
"""Convert Scale SEAL Humanity's Last Exam leaderboard into Every Eval Ever records.

Data source:
- Public leaderboard page: https://labs.scale.com/leaderboard/humanitys_last_exam
  The page is rendered with Next.js App Router; the leaderboard rows are
  embedded as JSON inside ``self.__next_f.push([1, "..."])`` RSC chunks.
- Underlying benchmark: https://agi.safe.ai/ (CAIS, 2,500 frozen questions)

Each leaderboard row has shape:
    {
      "model": "gemini-3.1-pro-preview (thinking high)",
      "version": "",
      "rank": 1,
      "score": 46.44,                     # accuracy %
      "confidenceInterval_upper": 1.96,   # 95% CI half-width
      "contaminationMessage": "...",
      "company": "google",
      "createdAt": "2026-04-10T15:51:06.000Z",
      "deprecated": false,
      "calibrationError": 51,             # %, lower is better
      "maxScore": 49.852
    }

For every model the adapter emits one ``EvaluationLog`` with two
``EvaluationResult`` entries: ``hle/accuracy`` and
``hle/calibration_error``. Run settings in the display name (``(thinking
high)``, ``(Non-Thinking)``, ``-thinking-max``) go to
``model_info.additional_details``, not the model id. A sampling temperature is
recorded only where the row states one.

Usage:
    uv run python -m every_eval_ever.adapters.hle.adapter --output-dir data/hle
    uv run python -m every_eval_ever.adapters.hle.adapter \\
        --input-json /tmp/hle_seal_payload.json --output-dir /tmp/hle-smoke
"""

from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from every_eval_ever.eval_types import (
    ConfidenceInterval,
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
    SourceDataUrl,
    SourceMetadata,
    SourceType,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    raw_capture,
    require_finite_number,
    require_identity,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.details import (
    llm_scoring_details,
    merge_details,
)
from every_eval_ever.helpers.developer import developer_for
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.helpers.run_settings import (
    EFFORT_TIERS,
    split_run_settings,
)

SOURCE_NAME = "Scale SEAL Humanity's Last Exam Leaderboard"
SOURCE_ORGANIZATION = 'Scale'
SOURCE_ORGANIZATION_URL = 'https://labs.scale.com'
LEADERBOARD_URL = 'https://labs.scale.com/leaderboard/humanitys_last_exam'
HLE_HOME_URL = 'https://agi.safe.ai/'
HLE_DATASET_HF_URL = 'https://huggingface.co/datasets/cais/hle'
DEFAULT_OUTPUT_DIR = 'data/hle'
JUDGE_MODEL_ID = 'openai/o3-mini-2025-01-31'
JUDGE_PROMPT_DESCRIPTION = (
    'The judge model o3-mini-2025-01-31 acts as an automatic answer '
    'extractor and grader against ground-truth solutions for each of the '
    '2,500 frozen questions.'
)
#: The leaderboard page's methodology, verbatim. It does not say per row
#: whether the temperature was configurable, so no row-level value follows.
SAMPLING_METHODOLOGY = (
    'Each model on the leaderboard is evaluated on all public questions of '
    "Humanity's Last Exam with temperature 0.0 when configurable or stated "
    'otherwise.'
)
DATASET_TOTAL_QUESTIONS = 2500
BENCHMARK_NAME = 'hle'

#: Display names that are shipped product names, not a model plus settings.
PRODUCT_DISPLAY_NAMES = frozenset({'gpt-5.1-thinking'})

_EFFORT_TIERS = '|'.join(EFFORT_TIERS)
# ``(xhigh thinking)``: effort before the word, which split_run_settings
# does not parse.
_EFFORT_THINKING_PAREN = re.compile(
    rf'^(?P<base>.*\S)\s*\((?P<effort>{_EFFORT_TIERS}) thinking\)$',
    re.IGNORECASE,
)
# ``o3 (high) (April 2025)``: a display month after the settings.
_MONTH_PAREN = re.compile(
    r'^(?P<inner>.*\S)\s*(?P<month>\([A-Z][a-z]+(?: \d{1,2})? \d{4}\))$'
)
_STATED_TEMPERATURE = re.compile(
    r'\btemp(?:erature)?\s*=?\s*(?P<v>\d+(?:\.\d+)?)', re.IGNORECASE
)
_STATED_TOP_P = re.compile(r'\btop_p\s*=?\s*(?P<v>\d+(?:\.\d+)?)')


@dataclass(frozen=True)
class LeaderboardRow:
    raw: dict[str, Any]

    @property
    def model_display(self) -> str:
        return str(self.raw.get('model') or '').strip()

    @property
    def company(self) -> str:
        return str(self.raw.get('company') or '').strip().lower()

    @property
    def score(self) -> float:
        return require_finite_number(self.raw['score'], 'HLE score')

    @property
    def confidence_half_width(self) -> float | None:
        value = self.raw.get('confidenceInterval_upper')
        if value is None:
            return None
        return require_finite_number(value, 'HLE confidence interval')

    @property
    def calibration_error(self) -> float | None:
        value = self.raw.get('calibrationError')
        if value is None:
            return None
        return require_finite_number(value, 'HLE calibration error')

    @property
    def created_at(self) -> str | None:
        value = self.raw.get('createdAt')
        return str(value) if value else None

    @property
    def contamination_message(self) -> str | None:
        value = self.raw.get('contaminationMessage')
        return str(value) if value else None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Scale SEAL's Humanity's Last Exam leaderboard to EEE "
            'records.'
        ),
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help=(
            'Read a saved JSON payload (e.g. produced by an earlier run) '
            'instead of fetching the leaderboard page live.'
        ),
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(DEFAULT_OUTPUT_DIR),
        help=f'Output directory (default: {DEFAULT_OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--source-url',
        default=LEADERBOARD_URL,
        help='Override the upstream leaderboard URL.',
    )
    parser.add_argument(
        '--save-raw-json',
        type=Path,
        help=(
            'After fetching, write the parsed rows to this path so future '
            'runs can replay offline with --input-json.'
        ),
    )
    parser.add_argument(
        '--failure-report',
        type=Path,
        help=(
            'Write rejected source rows and reasons here. Defaults beside '
            '--output-dir when any row fails.'
        ),
    )
    return parser.parse_args(argv)


def fetch_html(url: str) -> str:
    import requests

    response = requests.get(url, timeout=120)
    response.raise_for_status()
    raw_capture.record(
        url=response.url,
        content=response.content,
        content_type=response.headers.get('Content-Type'),
    )
    return response.text


def parse_rsc_payload(html: str) -> list[dict[str, Any]]:
    """Extract leaderboard rows from the embedded Next.js App Router payload.

    The Scale Labs page renders client data via ``self.__next_f.push([1,
    "<escaped-rsc-chunk>"])`` script tags. The chunk containing the
    leaderboard rows is identifiable by its high concentration of model
    name strings.
    """
    chunks = re.findall(
        r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', html, re.DOTALL
    )
    if not chunks:
        raise ValueError(
            'No __next_f payload found in leaderboard HTML. The page '
            'structure may have changed.'
        )

    def model_name_score(chunk: str) -> int:
        lower = chunk.lower()
        return (
            lower.count('gpt-5') + lower.count('claude') + lower.count('gemini')
        )

    best = max(chunks, key=model_name_score)
    unescaped = best.encode().decode('unicode_escape')

    rank_one_idx = unescaped.find('"rank":1,')
    if rank_one_idx < 0:
        raise ValueError(
            'Could not locate a `"rank":1` row in the parsed RSC chunk.'
        )

    start = _find_enclosing_array_start(unescaped, rank_one_idx)
    end = _find_matching_close(unescaped, start)
    blob = unescaped[start : end + 1]
    rows = json.loads(blob)
    if not isinstance(rows, list) or not rows:
        raise ValueError(
            'Parsed leaderboard payload is not a non-empty list of rows.'
        )
    return rows


def _find_enclosing_array_start(text: str, idx: int) -> int:
    depth = 0
    for i in range(idx, -1, -1):
        if text[i] == ']':
            depth += 1
        elif text[i] == '[':
            if depth == 0:
                return i
            depth -= 1
    raise ValueError('Unmatched array bracket while parsing RSC chunk.')


def _find_matching_close(text: str, start: int) -> int:
    depth = 1
    for j in range(start + 1, len(text)):
        if text[j] == '[':
            depth += 1
        elif text[j] == ']':
            depth -= 1
            if depth == 0:
                return j
    raise ValueError('Unmatched array bracket while parsing RSC chunk.')


def load_payload_file(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding='utf-8'))
    if isinstance(payload, dict) and isinstance(payload.get('rows'), list):
        return payload['rows']
    if isinstance(payload, list):
        return payload
    raise ValueError(
        '--input-json must contain either a list of rows or an object '
        'with a top-level "rows" array.'
    )


def slugify_model(raw: str) -> str:
    base = re.sub(r'[^\w.\-]+', '-', raw.strip().lower())
    base = re.sub(r'-{2,}', '-', base).strip('-')
    return require_identity(sanitize_filename(base), 'HLE model path name')


def normalize_developer(company: str) -> str:
    """The registry org id for the leaderboard's company slug, else the slug."""
    return developer_for(company) or 'unknown'


def split_display_name(display: str) -> tuple[str, dict[str, str]]:
    """Return (display name without run settings, the settings it stated).

    A display month that follows the settings stays with the name:
    ``o3 (high) (April 2025)`` -> ``o3 (April 2025)``, effort ``high``.
    """
    name = display.strip()
    if name.lower() in PRODUCT_DISPLAY_NAMES:
        return name, {}
    month = _MONTH_PAREN.match(name)
    if month:
        # Only a parenthetical before the month is settings: the ``Thinking``
        # of ``Gemini 2.0 Flash Thinking (January 2025)`` is the model's name.
        if not month.group('inner').endswith(')'):
            return name, {}
        base, settings = _split_settings(month.group('inner'))
        if not settings:
            return name, {}
        return f'{base} {month.group("month")}', settings
    return _split_settings(name)


def _split_settings(name: str) -> tuple[str, dict[str, str]]:
    if m := _EFFORT_THINKING_PAREN.match(name):
        return m.group('base'), {
            'reasoning': 'true',
            'reasoning_effort': m.group('effort').lower(),
        }
    return split_run_settings(name)


def stated_generation_args(message: str | None) -> dict[str, float]:
    """Temperature and top_p a row's message states (``temp = null`` is none)."""
    args: dict[str, float] = {}
    for key, pattern in (
        ('temperature', _STATED_TEMPERATURE),
        ('top_p', _STATED_TOP_P),
    ):
        if message and (m := pattern.search(message)):
            args[key] = float(m.group('v'))
    return args


def benchmark_name() -> str:
    """The registry's canonical id for HLE, else ``hle``."""
    return Registry().benchmark(BENCHMARK_NAME).canonical_id or BENCHMARK_NAME


def make_judge_model_info() -> ModelInfo:
    return ModelInfo(
        name='o3-mini-2025-01-31',
        id=JUDGE_MODEL_ID,
        developer='openai',
    )


def make_generation_config(row: LeaderboardRow) -> GenerationConfig | None:
    """The sampling settings the row's message states, or None."""
    args = stated_generation_args(row.contamination_message)
    if not args:
        return None
    return GenerationConfig(generation_args=GenerationArgs(**args))


def make_source_data() -> SourceDataUrl:
    return SourceDataUrl(
        dataset_name="Humanity's Last Exam (Scale SEAL leaderboard)",
        source_type='url',
        url=[LEADERBOARD_URL, HLE_HOME_URL, HLE_DATASET_HF_URL],
        additional_details={
            'dataset_total_questions': str(DATASET_TOTAL_QUESTIONS),
        },
    )


def stringify_optional(value: Any) -> str | None:
    if value is None or value == '':
        return None
    return str(value)


def make_accuracy_result(
    row: LeaderboardRow, judge_model_info: ModelInfo
) -> EvaluationResult:
    score = row.score
    half_width = row.confidence_half_width
    uncertainty: Uncertainty | None = None
    if half_width is not None:
        uncertainty = Uncertainty(
            confidence_interval=ConfidenceInterval(
                lower=score - half_width,
                upper=score + half_width,
                confidence_level=0.95,
                method='reported_by_source',
            ),
        )

    score_details_kwargs: dict[str, Any] = {'score': score}
    if uncertainty is not None:
        score_details_kwargs['uncertainty'] = uncertainty
    score_details_kwargs['additional_details'] = {
        'rank': str(row.raw.get('rank')),
        'max_score_observed': str(row.raw.get('maxScore')),
    }

    return EvaluationResult(
        evaluation_result_id='hle/accuracy',
        evaluation_name=benchmark_name(),
        source_data=make_source_data(),
        metric_config=MetricConfig(
            evaluation_description=(
                "Accuracy on the 2,500-question Humanity's Last Exam "
                'multimodal benchmark, as reported on the Scale SEAL '
                'leaderboard. Reported as a percentage with 95% confidence '
                'interval (Wilson interval, computed by Scale).'
            ),
            metric_id='hle.accuracy',
            metric_name='Accuracy',
            metric_kind='accuracy',
            metric_unit='percent',
            lower_is_better=False,
            score_type=ScoreType.continuous,
            min_score=0.0,
            max_score=100.0,
            additional_details=merge_details(
                {'aggregation': 'accuracy_over_full_dataset'},
                llm_scoring_details(
                    [{'model_info': judge_model_info}],
                    JUDGE_PROMPT_DESCRIPTION,
                ),
            ),
        ),
        score_details=ScoreDetails(**score_details_kwargs),
        generation_config=make_generation_config(row),
    )


def make_calibration_result(
    row: LeaderboardRow, judge_model_info: ModelInfo
) -> EvaluationResult | None:
    if row.calibration_error is None:
        return None
    return EvaluationResult(
        evaluation_result_id='hle/calibration_error',
        evaluation_name=benchmark_name(),
        source_data=make_source_data(),
        metric_config=MetricConfig(
            evaluation_description=(
                'Calibration error: the extent to which the model is over- '
                'or under-confident in its answers. Models supply 0–100 '
                'confidence scores alongside answers; calibration error '
                'measures the deviation from perfect calibration.'
            ),
            metric_id='hle.calibration_error',
            metric_name='Calibration Error',
            metric_kind='calibration_error',
            metric_unit='percent',
            lower_is_better=True,
            score_type=ScoreType.continuous,
            min_score=0.0,
            max_score=100.0,
            additional_details=llm_scoring_details(
                [{'model_info': judge_model_info}],
                JUDGE_PROMPT_DESCRIPTION,
            ),
        ),
        score_details=ScoreDetails(score=row.calibration_error),
        generation_config=make_generation_config(row),
    )


def make_log(
    row: LeaderboardRow, retrieved_timestamp: str
) -> tuple[EvaluationLog, str, str]:
    developer = normalize_developer(row.company)
    raw_slug = slugify_model(row.model_display)
    display, settings = split_display_name(row.model_display)
    model_slug = slugify_model(display)
    model_id = f'{developer}/{model_slug}'

    judge_model_info = make_judge_model_info()
    results: list[EvaluationResult] = [
        make_accuracy_result(row, judge_model_info)
    ]
    calibration_result = make_calibration_result(row, judge_model_info)
    if calibration_result is not None:
        results.append(calibration_result)

    additional_details = {
        'leaderboard_company': row.company,
        'raw_model_display_name': row.model_display,
        'rank': str(row.raw.get('rank')),
    }
    if settings:
        additional_details['raw_model_id'] = f'{developer}/{raw_slug}'
        additional_details.update(settings)
    contamination = row.contamination_message
    if contamination:
        additional_details['contamination_message'] = contamination
    deprecated = row.raw.get('deprecated')
    if deprecated is not None:
        additional_details['deprecated'] = 'true' if deprecated else 'false'

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        # Keyed on the raw display name: two settings of one model share an id.
        evaluation_id=f'hle/{developer}_{raw_slug}/{retrieved_timestamp}',
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=row.created_at,
        source_metadata=SourceMetadata(
            source_name=SOURCE_NAME,
            source_type=SourceType.documentation,
            source_organization_name=SOURCE_ORGANIZATION,
            source_organization_url=SOURCE_ORGANIZATION_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details={
                'leaderboard_url': LEADERBOARD_URL,
                'hle_home_url': HLE_HOME_URL,
                'hle_dataset_hf_url': HLE_DATASET_HF_URL,
                'sampling_methodology': SAMPLING_METHODOLOGY,
            },
        ),
        eval_library=EvalLibrary(
            name='Scale SEAL HLE leaderboard', version='unknown'
        ),
        model_info=ModelInfo(
            name=display,
            id=model_id,
            developer=developer,
            additional_details=additional_details,
        ),
        evaluation_results=results,
    )
    return log, developer, model_slug


def convert_logs(
    rows: list[dict[str, Any]],
    retrieved_timestamp: str | None = None,
) -> SourceConversionResult[tuple[EvaluationLog, str, str]]:
    timestamp = retrieved_timestamp or str(time.time())
    bundles = []
    seen_ids: set[str] = set()
    failures: list[SourceRecordFailure] = []
    for index, raw_row in enumerate(rows):
        row = LeaderboardRow(raw=raw_row)
        if not row.model_display:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'leaderboard row {index}',
                    reason='missing model name',
                    source_record=raw_row,
                )
            )
            continue
        if row.raw.get('score') is None:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'leaderboard row {index}',
                    reason='missing score',
                    source_record=raw_row,
                )
            )
            continue
        if normalize_developer(row.company) == 'unknown':
            failures.append(
                SourceRecordFailure(
                    source_ref=f'leaderboard row {index}',
                    reason='missing model developer',
                    source_record=raw_row,
                )
            )
            continue
        try:
            log, developer, slug = make_log(row, timestamp)
        except (TypeError, ValueError) as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'leaderboard row {index}',
                    reason=str(exc),
                    source_record=raw_row,
                )
            )
            continue
        if log.evaluation_id in seen_ids:
            raise ValueError(
                f'Duplicate model {log.evaluation_id!r} in leaderboard '
                'payload: two rows have the same company and display name.'
            )
        seen_ids.add(log.evaluation_id)
        bundles.append((log, developer, slug))
    if not bundles and not failures:
        raise ValueError('HLE: converted 0 source records')
    return SourceConversionResult(
        source_name='HLE',
        total_records=len(rows),
        records=bundles,
        failures=failures,
    )


def make_logs(
    rows: list[dict[str, Any]],
    retrieved_timestamp: str | None = None,
) -> list[tuple[EvaluationLog, str, str]]:
    result = convert_logs(rows, retrieved_timestamp)
    result.raise_if_incomplete()
    return result.records


def export(
    bundles: list[tuple[EvaluationLog, str, str]], output_dir: Path
) -> list[Path]:
    return save_evaluation_logs(
        EvaluationLogOutput(
            eval_log=log,
            base_dir=output_dir,
            developer=developer,
            model_name=model_slug,
        )
        for log, developer, model_slug in bundles
    )


def run(args: argparse.Namespace) -> int:
    if args.input_json is not None:
        rows = load_payload_file(args.input_json)
    else:
        html = fetch_html(args.source_url)
        rows = parse_rsc_payload(html)
        if args.save_raw_json is not None:
            args.save_raw_json.parent.mkdir(parents=True, exist_ok=True)
            args.save_raw_json.write_text(
                json.dumps(
                    {
                        'source_url': args.source_url,
                        'fetched_at': str(time.time()),
                        'rows': rows,
                    },
                    indent=2,
                    allow_nan=False,
                ),
                encoding='utf-8',
            )

    result = convert_logs(rows)
    paths = export(result.records, args.output_dir)
    for path in paths:
        print(path)
    if result.failures:
        report_path = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()
    return len(paths)


if __name__ == '__main__':
    written = run(parse_args())
    print(f'Wrote {written} HLE model log(s).')
