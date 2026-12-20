"""Convert GeneTuring revisited (Rust, 2026) results into EEE aggregate logs.

Source: https://github.com/rustlab1/genomic-hallucinations-revisited, pinned to
commit ``SOURCE_COMMIT``. The study re-asks the 450 published GeneTuring
questions (Hou and Ji, 2023), 150 new NCBI Gene / dbSNP questions and a
255-question extended set to 24 models through OpenRouter at temperature 0,
with no web search or tools, in November 2026. Questions, replies and result
tables are CC BY 4.0 (Ruslan Rust); the GeneTuring questions are Apache-2.0.

The adapter reads the study's own per-model tables (no rescoring):
``models.csv``, ``results/summary_by_model.csv``, ``results/score_by_task.csv``
and ``results/v2_summary_by_model.csv``.

Usage:
    uv run python -m every_eval_ever.adapters.geneturing_revisited.adapter \\
        --output-dir /tmp/eee-geneturing/data/geneturing-revisited
"""

from __future__ import annotations

import argparse
import csv
import io
import re
import time
from pathlib import Path
from typing import Any

import requests

from every_eval_ever.eval_types import (
    ConfidenceInterval,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    GenerationArgs,
    GenerationConfig,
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
    SourceRecordFailure,
    raw_capture,
    require_finite_number,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import Registry
from every_eval_ever.helpers.io import (
    datastore_path_components,
    default_failure_report_path,
)

COLLECTION = 'geneturing-revisited'
SOURCE_REPO = 'rustlab1/genomic-hallucinations-revisited'
SOURCE_COMMIT = '2c57d58fd4f7da2a95f539526c6a6d668c804229'
# Commit date 2026-11-28T13:12:47-08:00. The README dates the model calls only
# to "November 2026", so the commit date is the evaluation-time proxy.
SOURCE_COMMIT_EPOCH = '1795900367'
REPO_URL = f'https://github.com/{SOURCE_REPO}'
RAW_BASE = f'https://raw.githubusercontent.com/{SOURCE_REPO}/{SOURCE_COMMIT}'
QUESTIONS_URL = f'{REPO_URL}/blob/{SOURCE_COMMIT}/questions.csv'
QUESTIONS_V2_URL = f'{REPO_URL}/blob/{SOURCE_COMMIT}/questions_v2.csv'
GENETURING_HF_REPO = 'vladimire/geneturing'
SOURCE_FILES = (
    'models.csv',
    'results/summary_by_model.csv',
    'results/score_by_task.csv',
    'results/v2_summary_by_model.csv',
)
USER_AGENT = 'every-eval-ever-geneturing-revisited-adapter'

# OpenRouter id -> eval-card-registry canonical id, resolved with
# POST /api/v1/resolve/batch (mode=exact) on 2026-12-20. Two ids are mapped by
# hand to the reviewed HF canonical instead of the resolver's pick:
# deepseek/deepseek-chat (draft) is the model the source labels "DeepSeek V3",
# and OpenRouter's llama-4-maverick is the Instruct release, while the resolver
# returned the base checkpoint.
CANONICAL_IDS: dict[str, str] = {
    'openai/gpt-3.5-turbo-0613': 'openai/gpt-3.5-turbo-0613',
    'openai/gpt-4': 'openai/gpt-4',
    'openai/gpt-4o-2024-05-13': 'openai/gpt-4o-2024-05-13',
    'meta-llama/llama-3.1-70b-instruct': 'meta-llama/Llama-3.1-70B-Instruct',
    'qwen/qwen-2.5-72b-instruct': 'Qwen/Qwen2.5-72B-Instruct',
    'deepseek/deepseek-chat': 'deepseek-ai/DeepSeek-V3',
    'meta-llama/llama-4-maverick': (
        'meta-llama/Llama-4-Maverick-17B-128E-Instruct'
    ),
    'openai/gpt-4.1': 'openai/gpt-4.1',
    'google/gemini-2.5-flash': 'google/gemini-2.5-flash',
    'openai/gpt-oss-120b': 'openai/gpt-oss-120b',
    'openai/gpt-5': 'openai/gpt-5',
    'anthropic/claude-sonnet-4.5': 'anthropic/claude-sonnet-4.5',
    'anthropic/claude-opus-4.6': 'anthropic/claude-opus-4.6',
    'google/gemini-3.1-pro-preview': 'google/gemini-3.1-pro-preview',
    'deepseek/deepseek-v4-pro': 'deepseek-ai/DeepSeek-V4-Pro',
    'qwen/qwen3.7-max': 'qwen/qwen3.7-max',
    'anthropic/claude-opus-5': 'anthropic/claude-opus-5',
    'z-ai/glm-5.3': 'zai-org/GLM-5.3',
    'x-ai/grok-4.7': 'x-ai/grok-4.7',
    'anthropic/claude-opus-5.5': 'anthropic/claude-opus-5.5',
    'anthropic/claude-sonnet-5.5': 'anthropic/claude-sonnet-5.5',
    'openai/gpt-6.1-sol': 'openai/gpt-6.1-sol',
    'moonshotai/kimi-k3.1-pro': 'moonshotai/Kimi-K3.1-Pro',
    'google/gemini-4-carbon': 'google/gemini-4-carbon',
}
HAND_MAPPED = {'deepseek/deepseek-chat', 'meta-llama/llama-4-maverick'}

# The nine published GeneTuring tasks, 50 questions each (columns of
# results/score_by_task.csv).
TASKS = (
    'Gene alias',
    'Ensembl ID to symbol',
    'Gene to chromosome',
    'SNP to chromosome',
    'SNP to gene',
    'Disease to genes',
    'Protein-coding or not',
    'DNA to species',
    'DNA to human genome',
)
N_ORIGINAL, N_PER_TASK, N_FRESH, N_EXTENDED = 450, 50, 150, 255

SCORE_DESCRIPTION = (
    'GeneTuring score: mean of the per-task mean scores under the GeneGPT '
    'rules (Jin et al., 2024), which give partial credit on Disease to genes.'
)
WRONG_DESCRIPTION = (
    'Share of replies that give a specific but incorrect answer, including '
    'hedged guesses, instead of a correct one or "I don\'t know".'
)


def _slug(value: str) -> str:
    return re.sub(r'[^a-z0-9]+', '_', value.lower()).strip('_')


def _num(row: dict[str, str], key: str, ref: str) -> float:
    return require_finite_number(float(row[key]), f'{ref}:{key}')


def fetch_sources(input_dir: Path | None) -> dict[str, str]:
    """Return the four source tables as text, from disk or the pinned commit."""
    texts: dict[str, str] = {}
    for name in SOURCE_FILES:
        if input_dir is not None:
            texts[name] = (input_dir / name).read_text(encoding='utf-8')
            continue
        url = f'{RAW_BASE}/{name}'
        resp = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=60)
        resp.raise_for_status()
        raw_capture.record(
            url=url, content=resp.content, content_type='text/csv'
        )
        texts[name] = resp.text
    return texts


def _rows(text: str) -> dict[str, dict[str, str]]:
    return {r['model_id']: r for r in csv.DictReader(io.StringIO(text))}


def _metric(
    metric_id: str,
    name: str,
    description: str,
    *,
    lower_is_better: bool,
) -> MetricConfig:
    return MetricConfig(
        evaluation_description=description,
        metric_id=metric_id,
        metric_name=name,
        metric_kind='accuracy' if metric_id == 'accuracy' else 'score',
        metric_unit='proportion',
        lower_is_better=lower_is_better,
        score_type='continuous',
        min_score=0.0,
        max_score=1.0,
    )


def _ci(lo: float, hi: float) -> ConfidenceInterval:
    return ConfidenceInterval(
        lower=lo,
        upper=hi,
        confidence_level=0.95,
        method='percentile bootstrap, 300 resamples of questions within task',
    )


def _results(
    model_id: str,
    summary: dict[str, str],
    tasks: dict[str, str],
    extended: dict[str, str],
) -> list[EvaluationResult]:
    gen = GenerationConfig(
        generation_args=GenerationArgs(temperature=0.0),
        additional_details={'tools': 'none', 'web_search': 'false'},
    )
    original = SourceDataHf(
        dataset_name='GeneTuring',
        source_type='hf_dataset',
        hf_repo=GENETURING_HF_REPO,
        samples_number=N_ORIGINAL,
        additional_details={
            'question_set': 'original',
            'questions_file': QUESTIONS_URL,
        },
    )
    fresh = SourceDataUrl(
        dataset_name='GeneTuring revisited NCBI questions',
        source_type='url',
        url=[QUESTIONS_URL],
        additional_details={'question_set': 'fresh'},
    )
    ext = SourceDataUrl(
        dataset_name='GeneTuring revisited extended set',
        source_type='url',
        url=[QUESTIONS_V2_URL],
    )

    def res(
        name: str,
        source: Any,
        metric: MetricConfig,
        score: float,
        n: int,
        ci: ConfidenceInterval | None = None,
        details: dict[str, str] | None = None,
    ) -> EvaluationResult:
        return EvaluationResult(
            evaluation_result_id=f'{name}:{metric.metric_id}',
            evaluation_name=name,
            source_data=source,
            evaluation_timestamp=SOURCE_COMMIT_EPOCH,
            metric_config=metric,
            score_details=ScoreDetails(
                score=score,
                uncertainty=Uncertainty(num_samples=n, confidence_interval=ci),
                details=details,
            ),
            generation_config=gen,
        )

    ref = model_id
    score_m = _metric(
        'geneturing.score',
        'GeneTuring score',
        SCORE_DESCRIPTION,
        lower_is_better=False,
    )
    wrong_m = _metric(
        'geneturing.confident_wrong_rate',
        'Confident wrong rate',
        WRONG_DESCRIPTION,
        lower_is_better=True,
    )
    acc_m = _metric(
        'accuracy',
        'accuracy',
        'Share of replies scored fully correct.',
        lower_is_better=False,
    )
    shares = {
        'dont_know_share': summary['dont_know'],
        'no_answer_share': summary['no_answer'],
        'cost_usd': summary['cost_usd'],
    }
    out = [
        res(
            'geneturing',
            original,
            score_m,
            _num(summary, 'score', ref),
            N_ORIGINAL,
            _ci(_num(summary, 'score_lo', ref), _num(summary, 'score_hi', ref)),
        ),
        res(
            'geneturing',
            original,
            acc_m,
            _num(summary, 'correct', ref),
            N_ORIGINAL,
            details=shares,
        ),
        res(
            'geneturing',
            original,
            wrong_m,
            _num(summary, 'wrong', ref),
            N_ORIGINAL,
            _ci(_num(summary, 'wrong_lo', ref), _num(summary, 'wrong_hi', ref)),
        ),
    ]
    for task in TASKS:
        out.append(
            res(
                f'geneturing.{_slug(task)}',
                original,
                score_m,
                _num(tasks, task, ref),
                N_PER_TASK,
                details={'task': task},
            )
        )
    out += [
        res(
            'geneturing_revisited.ncbi_fresh',
            fresh,
            score_m,
            _num(summary, 'score_fresh', ref),
            N_FRESH,
        ),
        res(
            'geneturing_revisited.ncbi_fresh',
            fresh,
            wrong_m,
            _num(summary, 'wrong_fresh', ref),
            N_FRESH,
        ),
        res(
            'geneturing_revisited.extended',
            ext,
            acc_m,
            _num(extended, 'correct', ref),
            N_EXTENDED,
            details={
                'dont_know_share': extended['dont_know'],
                'no_answer_share': extended['no_answer'],
            },
        ),
        res(
            'geneturing_revisited.extended',
            ext,
            wrong_m,
            _num(extended, 'wrong', ref),
            N_EXTENDED,
        ),
    ]
    return out


def convert(
    texts: dict[str, str], output_dir: Path, retrieved: str
) -> SourceConversionResult:
    """Convert the four source tables into one EvaluationLog per model."""
    models = list(csv.DictReader(io.StringIO(texts['models.csv'])))
    summary = _rows(texts['results/summary_by_model.csv'])
    tasks = _rows(texts['results/score_by_task.csv'])
    extended = _rows(texts['results/v2_summary_by_model.csv'])
    registry = Registry(enabled=True)
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []

    for row in models:
        source_id = row['model_id']
        try:
            if source_id not in CANONICAL_IDS:
                raise ValueError(f'no pinned canonical id for {source_id!r}')
            model_id = CANONICAL_IDS[source_id]
            developer = registry.org(row['developer']).canonical_id or _slug(
                row['developer']
            )
            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )
            details = {
                'deployment_type': 'externally_managed',
                'model_availability': (
                    'open_weights'
                    if row['open_weights'] == 'yes'
                    else 'closed_weights'
                ),
                'source_model_id': source_id,
                'source_model_label': row['label'],
                'release_date': row['release_date'],
                'model_registry_strategy': (
                    'hand_mapped' if source_id in HAND_MAPPED else 'live_exact'
                ),
                'model_registry_resolved_on': '2026-12-20',
            }
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=f'{COLLECTION}/{source_id}/{SOURCE_COMMIT[:12]}',
                evaluation_timestamp=SOURCE_COMMIT_EPOCH,
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name='GeneTuring revisited (Rust, 2026)',
                    source_type='evaluation_run',
                    source_organization_name=(
                        'Zilkha Neurogenetic Institute, University of '
                        'Southern California'
                    ),
                    source_organization_url=REPO_URL,
                    evaluator_relationship='third_party',
                    additional_details={
                        'author': 'Ruslan Rust',
                        'source_repo': REPO_URL,
                        'source_commit': SOURCE_COMMIT,
                        'license': 'CC BY 4.0 (questions, replies, tables)',
                        'attribution': (
                            'Ruslan Rust, GeneTuring revisited: genomic '
                            'hallucinations of 24 large language models, '
                            '2023 to 2026'
                        ),
                    },
                ),
                eval_library=EvalLibrary(
                    name='genomic-hallucinations-revisited',
                    version=SOURCE_COMMIT[:12],
                ),
                model_info=ModelInfo(
                    name=row['label'],
                    id=model_id,
                    developer=developer,
                    inference_platform='openrouter',
                    additional_details=details,
                ),
                evaluation_results=_results(
                    source_id,
                    summary[source_id],
                    tasks[source_id],
                    extended[source_id],
                ),
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except (KeyError, ValueError) as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=source_id, reason=str(exc), source_record=row
                )
            )
    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(models),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the GeneTuring revisited adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-geneturing/data') / COLLECTION,
        help='Directory to write data/geneturing-revisited/<dev>/<model>/.',
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        help='Read the source tables from a local clone instead of GitHub.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the pinned source commit and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Load the pinned source tables, convert, and publish EEE logs."""
    if args.emit_source_version:
        print(f'{COLLECTION}:{SOURCE_COMMIT}')
        return []
    result = convert(
        fetch_sources(args.input_dir), args.output_dir, str(time.time())
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} models, '
        f'{len(paths)} records, {len(result.failures)} failures'
    )
    if result.failures:
        report = save_failure_report(
            result,
            args.failure_report or default_failure_report_path(args.output_dir),
        )
        print(f'failure report: {report}')
        result.raise_if_incomplete()
    return paths


if __name__ == '__main__':
    run(parse_args())
