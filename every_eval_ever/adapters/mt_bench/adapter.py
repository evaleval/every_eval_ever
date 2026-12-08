#!/usr/bin/env python3
"""Convert MT-Bench (LMSYS / FastChat) judgments into Every Eval Ever records.

Data source:
- Pre-generated GPT-4 single-answer judgments hosted by LMSYS:
  https://huggingface.co/spaces/lmsys/mt-bench/resolve/main/data/mt_bench/model_judgment/gpt-4_single.jsonl
- Repository: https://github.com/lm-sys/FastChat (Apache 2.0)
- Paper: https://arxiv.org/abs/2306.05685

Each input line has shape:
    {"question_id": int, "model": str, "judge": [judge_model, prompt_template],
     "user_prompt": str, "judgment": str, "score": int (1-10, or -1),
     "turn": int (1 or 2), "tstamp": float}

For every model the adapter emits one aggregate JSON file with three results:
``mt_bench/overall``, ``mt_bench/turn_1``, ``mt_bench/turn_2`` — matching the
aggregation that ``fastchat/llm_judge/show_result.py`` performs (mean across
non-``-1`` scores, optionally filtered by turn).

Usage:
    uv run python -m every_eval_ever.adapters.mt_bench.adapter --output-dir data/mt-bench
    uv run python -m every_eval_ever.adapters.mt_bench.adapter \\
        --input-jsonl /tmp/gpt-4_single.jsonl --output-dir /tmp/mt-bench-smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataUrl,
    SourceMetadata,
    SourceType,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    get_developer,
    get_model_id,
    raw_capture,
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

SOURCE_NAME = 'MT-Bench'
SOURCE_ORGANIZATION = 'LMSYS'
SOURCE_ORGANIZATION_URL = 'https://lmsys.org'
PAPER_URL = 'https://arxiv.org/abs/2306.05685'
GITHUB_URL = 'https://github.com/lm-sys/FastChat'
JUDGMENT_URL = (
    'https://huggingface.co/spaces/lmsys/mt-bench/resolve/main/'
    'data/mt_bench/model_judgment/gpt-4_single.jsonl'
)
DEFAULT_OUTPUT_DIR = 'data/mt-bench'
JUDGE_MODEL_NAME = 'gpt-4'
JUDGE_PROMPT_DESCRIPTION = (
    'MT-Bench single-answer grading prompt. The judge is asked to rate the '
    "assistant's answer on a scale of 1 to 10 using the format '[[rating]]'. "
    'Turn-2 uses a multi-turn variant that shows the full two-turn dialogue. '
    'Templates: see https://github.com/lm-sys/FastChat/blob/main/fastchat/'
    'llm_judge/data/judge_prompts.jsonl'
)

# FastChat names its 2023 models bare. Each maps to the namespace that
# publishes it: the HF namespace (HF casing) where the model is on HF, else the
# lab. ``model_info.developer`` is the registry org of that namespace.
MODEL_PUBLISHERS: dict[str, str] = {
    'alpaca-13b': 'stanford',
    'baize-v2-13b': 'project-baize',
    'chatglm-6b': 'zai-org',
    'claude-instant-v1': 'anthropic',
    'claude-v1': 'anthropic',
    'dolly-v2-12b': 'databricks',
    'falcon-40b-instruct': 'tiiuae',
    'fastchat-t5-3b': 'lmsys',
    'gpt-3.5-turbo': 'openai',
    'gpt-4': 'openai',
    'gpt4all-13b-snoozy': 'nomic-ai',
    'guanaco-33b': 'timdettmers',
    'guanaco-65b': 'timdettmers',
    'h2ogpt-oasst-open-llama-13b': 'h2oai',
    'koala-13b': 'young-geng',
    'llama-13b': 'meta',
    'Llama-2-7b-chat': 'meta-llama',
    'Llama-2-13b-chat': 'meta-llama',
    'Llama-2-70b-chat': 'meta-llama',
    'mpt-7b-chat': 'mosaicml',
    'mpt-30b-chat': 'mosaicml',
    'mpt-30b-instruct': 'mosaicml',
    'nous-hermes-13b': 'NousResearch',
    'oasst-sft-4-pythia-12b': 'OpenAssistant',
    'oasst-sft-7-llama-30b': 'OpenAssistant',
    'palm-2-chat-bison-001': 'google',
    'rwkv-4-raven-14b': 'RWKV',
    'stablelm-tuned-alpha-7b': 'stabilityai',
    'tulu-30b': 'allenai',
    'vicuna-7b-v1.3': 'lmsys',
    'vicuna-13b-v1.3': 'lmsys',
    'vicuna-33b-v1.3': 'lmsys',
    'wizardlm-13b': 'WizardLMTeam',
    'wizardlm-30b': 'WizardLMTeam',
}

#: Registry ids these results take once the registry knows them.
REGISTRY_METRIC = 'judge-score-1-10'
REGISTRY_BENCHMARKS = {
    'overall': 'mt-bench',
    'turn_1': 'mt-bench-turn-1',
    'turn_2': 'mt-bench-turn-2',
}
SOURCE_EVALUATION_NAMES = {
    'overall': 'MT-Bench (overall)',
    'turn_1': 'MT-Bench (turn 1)',
    'turn_2': 'MT-Bench (turn 2)',
}


def registry_metric_id() -> str | None:
    """The registry's id for the 1-10 judge score, or None until it resolves."""
    resolution = Registry().metric(REGISTRY_METRIC)
    return resolution.canonical_id if resolution.resolved else None


def evaluation_name_for(part: str) -> str:
    """The registry benchmark id for a result, else the source's own name."""
    resolution = Registry().benchmark(REGISTRY_BENCHMARKS[part])
    if resolution.resolved:
        return resolution.canonical_id
    return SOURCE_EVALUATION_NAMES[part]


def model_namespace(model: str) -> str:
    """The namespace a FastChat model name is published under, or ``unknown``."""
    return MODEL_PUBLISHERS.get(model) or get_developer(model)


@dataclass
class ModelScores:
    model: str
    overall: list[float] = field(default_factory=list)
    turn1: list[float] = field(default_factory=list)
    turn2: list[float] = field(default_factory=list)
    judge_prompt_templates: set[str] = field(default_factory=set)
    judge_models: set[str] = field(default_factory=set)
    question_ids: set[int] = field(default_factory=set)
    earliest_judgment_ts: float | None = None
    latest_judgment_ts: float | None = None

    def add(self, row: dict) -> None:
        score = row.get('score')
        try:
            score = float(score)
        except (TypeError, ValueError):
            return
        if score == -1 or math.isnan(score) or math.isinf(score):
            return

        turn = row.get('turn')
        self.overall.append(score)
        if turn == 1:
            self.turn1.append(score)
        elif turn == 2:
            self.turn2.append(score)

        question_id = row.get('question_id')
        if isinstance(question_id, int):
            self.question_ids.add(question_id)

        judge = row.get('judge')
        if isinstance(judge, list) and len(judge) >= 2:
            self.judge_models.add(str(judge[0]))
            self.judge_prompt_templates.add(str(judge[1]))

        ts = row.get('tstamp')
        if isinstance(ts, (int, float)):
            ts = float(ts)
            if (
                self.earliest_judgment_ts is None
                or ts < self.earliest_judgment_ts
            ):
                self.earliest_judgment_ts = ts
            if self.latest_judgment_ts is None or ts > self.latest_judgment_ts:
                self.latest_judgment_ts = ts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Convert MT-Bench LMSYS judgments to EEE records.'
    )
    parser.add_argument(
        '--input-jsonl',
        type=Path,
        help=(
            'Read pre-downloaded gpt-4_single.jsonl instead of fetching from '
            'the LMSYS Hugging Face Space.'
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
        default=JUDGMENT_URL,
        help='Override the upstream JSONL URL.',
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


def fetch_judgments(url: str) -> Iterable[dict]:
    import requests

    # The judgment file is streamed so a manual run does not hold it all in
    # memory. Raw capture needs the whole body, so buffer only when a sink is
    # active and leave the manual path exactly as it was.
    capturing = raw_capture.active_sink() is not None
    response = requests.get(url, timeout=120, stream=not capturing)
    response.raise_for_status()
    if capturing:
        raw_capture.record(
            url=response.url,
            content=response.content,
            content_type=response.headers.get('Content-Type'),
        )
    for line in response.iter_lines(decode_unicode=True):
        if not line:
            continue
        yield json.loads(line)


def load_judgments_file(path: Path) -> Iterable[dict]:
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _aggregate(
    rows: list[dict],
) -> tuple[
    dict[str, ModelScores],
    dict[str, list[dict]],
    list[SourceRecordFailure],
]:
    by_model: dict[str, ModelScores] = {}
    source_rows: dict[str, list[dict]] = {}
    failures: list[SourceRecordFailure] = []
    for index, row in enumerate(rows):
        model = row.get('model')
        if not isinstance(model, str) or not model:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'JSONL row {index + 1}',
                    reason='missing model name',
                    source_record=row,
                )
            )
            continue
        scores = by_model.setdefault(model, ModelScores(model=model))
        source_rows.setdefault(model, []).append(row)
        scores.add(row)
    return by_model, source_rows, failures


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def stddev(values: list[float], mean_value: float) -> float | None:
    if len(values) < 2:
        return None
    variance = sum((v - mean_value) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(variance)


def normalize_developer_and_slug(model: str) -> tuple[str, str, str]:
    """Return ``(namespace, registry developer, path slug)`` for a FastChat model."""
    namespace = require_identity(
        model_namespace(model), 'MT-Bench model developer'
    )
    developer = developer_for(namespace) or namespace
    slug = require_identity(
        sanitize_filename(model), 'MT-Bench model path name'
    )
    return namespace, developer, slug


def source_digest(rows: list[dict]) -> str:
    """A short digest of one model's judgment rows, independent of their order."""
    encoded = sorted(
        json.dumps(row, sort_keys=True, separators=(',', ':')) for row in rows
    )
    return hashlib.sha256('\n'.join(encoded).encode('utf-8')).hexdigest()[:16]


def make_judge_model_info() -> ModelInfo:
    return ModelInfo(
        name=JUDGE_MODEL_NAME,
        id=get_model_id(JUDGE_MODEL_NAME),
        developer='openai',
    )


def make_source_data() -> SourceDataUrl:
    return SourceDataUrl(
        dataset_name='MT-Bench (single-answer GPT-4 judgments)',
        source_type='url',
        url=[JUDGMENT_URL, GITHUB_URL],
        additional_details={
            'paper_url': PAPER_URL,
        },
    )


def make_metric_config(
    *,
    metric_id: str,
    metric_name: str,
    description: str,
    judge_prompt_templates: list[str],
    sample_count: int,
    judge_model_info: ModelInfo,
) -> MetricConfig:
    return MetricConfig(
        evaluation_description=description,
        metric_id=metric_id,
        metric_name=metric_name,
        metric_kind='judge_score',
        metric_unit='points',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=1.0,
        max_score=10.0,
        # Note: judge model lives only in the llm_scoring entry's
        # judges[0].model_info. The prompt template identifiers below are the
        # verbatim FastChat template names ('single-v1', 'single-v1-multi-turn')
        # — not duplicated by any structured schema slot.
        additional_details=merge_details(
            {
                'aggregation': 'mean',
                'judge_prompt_templates_json': json.dumps(
                    judge_prompt_templates, sort_keys=True
                ),
                'judgment_count': str(sample_count),
            },
            llm_scoring_details(
                [{'model_info': judge_model_info}],
                JUDGE_PROMPT_DESCRIPTION,
            ),
        ),
    )


def make_score_details(values: list[float]) -> ScoreDetails:
    score = mean(values)
    sd = stddev(values, score)
    se = sd / math.sqrt(len(values)) if sd is not None else None
    return ScoreDetails(
        score=round(score, 4),
        uncertainty=Uncertainty(
            standard_error=StandardError(value=se, method='analytic')
            if se is not None
            else None,
            standard_deviation=sd,
            num_samples=len(values),
        ),
        additional_details={
            'min_judgment_score': str(min(values)),
            'max_judgment_score': str(max(values)),
            'judgment_count': str(len(values)),
        },
    )


def make_evaluation_result(
    *,
    result_id: str,
    part: str,
    description: str,
    values: list[float],
    judge_prompt_templates: list[str],
    judge_model_info: ModelInfo,
) -> EvaluationResult:
    return EvaluationResult(
        evaluation_result_id=result_id,
        evaluation_name=evaluation_name_for(part),
        source_data=make_source_data(),
        metric_config=make_metric_config(
            metric_id=registry_metric_id() or result_id,
            metric_name=SOURCE_EVALUATION_NAMES[part],
            description=description,
            judge_prompt_templates=judge_prompt_templates,
            sample_count=len(values),
            judge_model_info=judge_model_info,
        ),
        score_details=make_score_details(values),
    )


def make_log(
    scores: ModelScores,
    retrieved_timestamp: str,
    source_rows: list[dict] | None = None,
) -> tuple[EvaluationLog, str, str] | None:
    """Build one model's log; ``evaluation_id`` is keyed on its source rows."""
    if not scores.overall:
        return None

    namespace, developer, model_slug = normalize_developer_and_slug(
        scores.model
    )
    model_id = get_model_id(scores.model, namespace)
    judge_model_info = make_judge_model_info()
    judge_prompt_templates = sorted(scores.judge_prompt_templates)

    results = [
        make_evaluation_result(
            result_id='mt_bench/overall',
            part='overall',
            description=(
                'Mean GPT-4 single-answer rating across both turns of the '
                '80 MT-Bench questions (1-10 scale).'
            ),
            values=scores.overall,
            judge_prompt_templates=judge_prompt_templates,
            judge_model_info=judge_model_info,
        )
    ]
    if scores.turn1:
        results.append(
            make_evaluation_result(
                result_id='mt_bench/turn_1',
                part='turn_1',
                description=(
                    'Mean GPT-4 single-answer rating for the first-turn '
                    'response on the 80 MT-Bench questions (1-10 scale).'
                ),
                values=scores.turn1,
                judge_prompt_templates=judge_prompt_templates,
                judge_model_info=judge_model_info,
            )
        )
    if scores.turn2:
        results.append(
            make_evaluation_result(
                result_id='mt_bench/turn_2',
                part='turn_2',
                description=(
                    'Mean GPT-4 single-answer rating for the second-turn '
                    'response on the 80 MT-Bench questions (1-10 scale).'
                ),
                values=scores.turn2,
                judge_prompt_templates=judge_prompt_templates,
                judge_model_info=judge_model_info,
            )
        )

    content_key = source_digest(source_rows or [])
    # Judge model lives in metric_config.additional_details['llm_scoring'];
    # judge prompt template identifiers live in
    # metric_config.additional_details. Not duplicated here.
    additional_source_details = {
        'judgment_url': JUDGMENT_URL,
        'github_url': GITHUB_URL,
        'paper_url': PAPER_URL,
        'distinct_questions': str(len(scores.question_ids)),
    }
    if scores.earliest_judgment_ts is not None:
        additional_source_details['earliest_judgment_tstamp'] = str(
            scores.earliest_judgment_ts
        )
    if scores.latest_judgment_ts is not None:
        additional_source_details['latest_judgment_tstamp'] = str(
            scores.latest_judgment_ts
        )

    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=f'mt-bench/{model_slug}/{content_key}',
        retrieved_timestamp=retrieved_timestamp,
        evaluation_timestamp=(
            str(scores.latest_judgment_ts)
            if scores.latest_judgment_ts is not None
            else None
        ),
        source_metadata=SourceMetadata(
            source_name=SOURCE_NAME,
            source_type=SourceType.documentation,
            source_organization_name=SOURCE_ORGANIZATION,
            source_organization_url=SOURCE_ORGANIZATION_URL,
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=additional_source_details,
        ),
        eval_library=EvalLibrary(
            name='FastChat (llm_judge)', version='unknown'
        ),
        model_info=ModelInfo(
            name=scores.model,
            id=model_id,
            developer=developer,
            additional_details={'raw_model_name': scores.model},
        ),
        evaluation_results=results,
    )
    return log, namespace, model_slug


def convert_logs(
    rows: Iterable[dict],
    retrieved_timestamp: str | None = None,
) -> SourceConversionResult[tuple[EvaluationLog, str, str]]:
    rows = list(rows)
    timestamp = retrieved_timestamp or str(time.time())
    by_model, source_rows, failures = _aggregate(rows)
    bundles = []
    for model in sorted(by_model):
        try:
            result = make_log(by_model[model], timestamp, source_rows[model])
        except (TypeError, ValueError) as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'model {model!r}',
                    reason=str(exc),
                    source_record=source_rows[model],
                )
            )
            continue
        if result is not None:
            bundles.append(result)
        else:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'model {model!r}',
                    reason='no valid turn scores',
                    source_record=source_rows[model],
                )
            )
    if not bundles and not failures:
        raise ValueError('MT-Bench: converted 0 source records')
    return SourceConversionResult(
        source_name='MT-Bench',
        total_records=len(rows),
        records=bundles,
        failures=failures,
    )


def make_logs(
    rows: Iterable[dict],
    retrieved_timestamp: str | None = None,
) -> list[tuple[EvaluationLog, str, str]]:
    result = convert_logs(rows, retrieved_timestamp)
    result.raise_if_incomplete()
    return result.records


def export(
    bundles: list[tuple[EvaluationLog, str, str]],
    output_dir: Path,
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
    if args.input_jsonl is not None:
        rows: Iterable[dict] = list(load_judgments_file(args.input_jsonl))
    else:
        rows = list(fetch_judgments(args.source_url))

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
    print(f'Wrote {written} MT-Bench model log(s).')
