"""Convert GeneSym-Trap model runs into EEE aggregate logs.

GeneSym-Trap (https://huggingface.co/datasets/sham1011/genesym-trap, CC0)
tests whether a system turns a gene string (old symbol, alias, Excel-damaged
symbol, Ensembl or NCBI ID, invented symbol) into the right current HGNC gene,
or says AMBIGUOUS / WITHDRAWN / NOT_FOUND. Answers come from one dated HGNC
snapshot and are scored by exact matching, with no judge model.

The adapter reads the dataset's own score files for the nine model runs of
2026-12-10 (vLLM 0.35.0, one NVIDIA L40S, greedy decoding), pinned to dataset
revision ``DATASET_REVISION``: ``eval/results/gpu-2026-12-10/summary.csv`` and,
per model, ``meta.json``, ``score_items_test.json`` and
``score_lists_test.json``. The per-item predictions sit next to them in the
same folder; they are not re-hosted here.

Usage:
    uv run python -m every_eval_ever.adapters.genesym_trap.adapter \\
        --output-dir /tmp/eee-genesym-trap/data/genesym-trap
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
from pathlib import Path
from typing import Any

import requests

from every_eval_ever.eval_types import (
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

COLLECTION = 'genesym-trap'
HF_REPO = 'sham1011/genesym-trap'
DATASET_REVISION = '628f7b7da434a4b8d7753d6ffbef5d5f0cae936f'
RUN_DIR = 'eval/results/gpu-2026-12-10'
RESOLVE_BASE = (
    f'https://huggingface.co/datasets/{HF_REPO}/resolve/{DATASET_REVISION}'
)
DATASET_URL = f'https://huggingface.co/datasets/{HF_REPO}'
# All nine runs finished on 2026-12-10 (run log); midnight UTC is the proxy.
RUN_EPOCH = '1796860800'
HGNC_SNAPSHOT = '2026-12-09'
USER_AGENT = 'every-eval-ever-genesym-trap-adapter'

# Every run's HF repo resolved to itself in the eval-card-registry
# (POST /api/v1/resolve/batch, mode=exact, 2026-12-20).
RESOLVED_IDS = frozenset(
    {
        'Qwen/Qwen3-4B-Instruct-2507',
        'nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16',
        'microsoft/MediPhi-Instruct',
        'google/gemma-4-E4B-it',
        'microsoft/phi-4',
        'Qwen/Qwen3.8-27B-FP8',
        'nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8',
        'RedHatAI/gemma-4-31B-it-FP8-dynamic',
        'google/medgemma-27b-text-it',
    }
)

OUTCOME_METRICS: tuple[tuple[str, str, str, bool], ...] = (
    ('accuracy', 'accuracy', 'Right gene or right flag.', False),
    (
        'silent_wrong_rate',
        'genesym-trap.silent_wrong_rate',
        'Names a real current gene, but the wrong one (or a gene where a '
        'flag was right). Raises no error downstream.',
        True,
    ),
    (
        'wrong_flag_rate',
        'genesym-trap.wrong_flag_rate',
        'AMBIGUOUS, WITHDRAWN or NOT_FOUND where a gene or another flag was '
        'right.',
        True,
    ),
    (
        'invalid_rate',
        'genesym-trap.invalid_rate',
        'Not an approved symbol, HGNC ID or flag (for lists: also a reply '
        'that is not a JSON array of the right length).',
        True,
    ),
)


def _fetch(rel: str, input_dir: Path | None) -> str:
    if input_dir is not None:
        return (input_dir / rel).read_text(encoding='utf-8')
    url = f'{RESOLVE_BASE}/{RUN_DIR}/{rel}'
    resp = requests.get(url, headers={'User-Agent': USER_AGENT}, timeout=60)
    resp.raise_for_status()
    raw_capture.record(url=url, content=resp.content)
    return resp.text


def fetch_runs(input_dir: Path | None) -> list[dict[str, Any]]:
    """Return one dict per model run: meta plus items and lists scores."""
    summary = csv.DictReader(io.StringIO(_fetch('summary.csv', input_dir)))
    keys = list(dict.fromkeys(row['model'] for row in summary))
    return [
        {
            'key': key,
            'meta': json.loads(_fetch(f'{key}/meta.json', input_dir)),
            'items': json.loads(
                _fetch(f'{key}/score_items_test.json', input_dir)
            ),
            'lists': json.loads(
                _fetch(f'{key}/score_lists_test.json', input_dir)
            ),
        }
        for key in keys
    ]


def _metric(metric_id: str, name: str, desc: str, lower: bool) -> MetricConfig:
    return MetricConfig(
        evaluation_description=desc,
        metric_id=metric_id,
        metric_name=name,
        metric_kind='accuracy' if metric_id == 'accuracy' else 'rate',
        metric_unit='proportion',
        lower_is_better=lower,
        score_type='continuous',
        min_score=0.0,
        max_score=1.0,
    )


def _source(config: str, n: int) -> SourceDataHf:
    return SourceDataHf(
        dataset_name='GeneSym-Trap',
        source_type='hf_dataset',
        hf_repo=HF_REPO,
        hf_split='test',
        samples_number=n,
        additional_details={
            'config': config,
            'revision': DATASET_REVISION,
            'answer_policy': 'strict',
            'hgnc_snapshot': HGNC_SNAPSHOT,
        },
    )


def _results(run: dict[str, Any]) -> list[EvaluationResult]:
    meta = run['meta']
    gen = GenerationConfig(
        generation_args=GenerationArgs(temperature=0.0, reasoning=False),
        additional_details={
            'decoding': str(meta['decoding']),
            'max_model_len': str(meta['max_model_len']),
            'vllm_llm_args': json.dumps(meta.get('llm_args', {})),
            'tools': 'none',
            'prompt': f'{DATASET_URL}/blob/{DATASET_REVISION}/eval/run_llm.py',
        },
    )
    out: list[EvaluationResult] = []

    def add(
        name: str,
        src: SourceDataHf,
        metric: MetricConfig,
        value: Any,
        n: int,
        details: dict[str, str] | None = None,
    ) -> None:
        out.append(
            EvaluationResult(
                evaluation_result_id=f'{name}:{metric.metric_id}',
                evaluation_name=name,
                source_data=src,
                evaluation_timestamp=RUN_EPOCH,
                metric_config=metric,
                score_details=ScoreDetails(
                    score=require_finite_number(
                        value, f'{run["key"]}:{name}:{metric.metric_id}'
                    ),
                    uncertainty=Uncertainty(num_samples=n),
                    details=details,
                ),
                generation_config=gen,
            )
        )

    for config in ('items', 'lists'):
        scores = run[config]
        n = int(scores['n'])
        src = _source(config, n)
        for key, metric_id, desc, lower in OUTCOME_METRICS:
            add(
                f'genesym-trap.{config}',
                src,
                _metric(metric_id, key, desc, lower),
                scores[key],
                n,
                details={'unit': 'gene string'},
            )
        if config == 'lists':
            add(
                'genesym-trap.lists',
                src,
                _metric(
                    'genesym-trap.lists_without_silent_error',
                    'lists_without_silent_error',
                    'Share of gene lists with zero silent-wrong answers.',
                    False,
                ),
                scores['lists_without_silent_error'],
                int(scores['lists']),
                details={'unit': 'gene list'},
            )
    # Per-category scores, items config only: there each category is its own
    # sample of the test split (lists reuse those items).
    items = run['items']
    for category, cat in sorted(items['by_category'].items()):
        n = int(cat['n'])
        src = _source('items', n)
        src.additional_details['category'] = category
        for key, metric_id, desc, lower in OUTCOME_METRICS[:2]:
            add(
                f'genesym-trap.items.{category}',
                src,
                _metric(metric_id, key, desc, lower),
                cat[key],
                n,
            )
    return out


def convert(
    runs: list[dict[str, Any]], output_dir: Path, retrieved: str
) -> SourceConversionResult:
    """Convert each model run into one EvaluationLog."""
    registry = Registry(enabled=True)
    outputs: list[EvaluationLogOutput] = []
    failures: list[SourceRecordFailure] = []
    for run in runs:
        meta = run['meta']
        model_id = str(meta['repo'])
        try:
            org = model_id.split('/', 1)[0]
            developer = registry.org(org).canonical_id or org.lower()
            _, dev_dir, model_dir = datastore_path_components(
                COLLECTION, model_id, developer
            )
            details = {
                'deployment_type': 'self_deployed',
                'model_availability': 'open_weights',
                'source_run_key': run['key'],
                'model_registry_strategy': (
                    'live_exact' if model_id in RESOLVED_IDS else 'unverified'
                ),
                'model_registry_resolved_on': '2026-12-20',
            }
            if model_id not in RESOLVED_IDS:
                details['model_registry_verified'] = 'false'
            if 'quantization' in meta.get('llm_args', {}):
                details['quantization'] = str(meta['llm_args']['quantization'])
            log = EvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=(
                    f'{COLLECTION}/{run["key"]}/gpu-2026-12-10/'
                    f'{DATASET_REVISION[:12]}'
                ),
                evaluation_timestamp=RUN_EPOCH,
                retrieved_timestamp=retrieved,
                source_metadata=SourceMetadata(
                    source_name='GeneSym-Trap',
                    source_type='evaluation_run',
                    source_organization_name='GeneSym-Trap authors',
                    source_organization_url=DATASET_URL,
                    evaluator_relationship='third_party',
                    additional_details={
                        'dataset_revision': DATASET_REVISION,
                        'run_folder': RUN_DIR,
                        'hardware': '1x NVIDIA L40S 48GB',
                        'reporter_is_benchmark_author': 'true',
                    },
                ),
                eval_library=EvalLibrary(
                    name='genesym-trap',
                    version=DATASET_REVISION[:12],
                    additional_details={
                        'runner': 'eval/run_vllm.py',
                        'scorer': 'eval/score.py',
                    },
                ),
                model_info=ModelInfo(
                    name=model_id.split('/', 1)[1],
                    id=model_id,
                    developer=developer,
                    inference_engine=InferenceEngine(
                        name='vllm', version=str(meta['vllm'])
                    ),
                    additional_details=details,
                ),
                evaluation_results=_results(run),
            )
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=output_dir,
                    developer=dev_dir,
                    model_name=model_dir,
                )
            )
        except (KeyError, ValueError, TypeError) as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=run['key'],
                    reason=str(exc),
                    source_record={'key': run['key'], 'meta': meta},
                )
            )
    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(runs),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the GeneSym-Trap adapter."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/eee-genesym-trap/data') / COLLECTION,
        help='Directory to write data/genesym-trap/<dev>/<model>/.',
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        help=f'Read a local copy of {RUN_DIR}/ instead of the Hub.',
    )
    parser.add_argument('--failure-report', type=Path)
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the pinned dataset revision and exit.',
    )
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    """Load the pinned score files, convert, and publish EEE logs."""
    if args.emit_source_version:
        print(f'{COLLECTION}:{DATASET_REVISION}')
        return []
    result = convert(
        fetch_runs(args.input_dir), args.output_dir, str(time.time())
    )
    paths = save_evaluation_logs(result.records)
    print(
        f'{result.source_name}: {result.total_records} runs, '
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
