#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordFailure,
    default_failure_report_path,
    sanitize_filename,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.developer import developer_for
from every_eval_ever.helpers.io import datastore_path_components

#: SciArena modelId -> model_info.id. Entries are the eval-card-registry's
#: canonical model id (exact-mode lookups, 2026-12-04), except where the
#: registry's normalized match would merge two SciArena models or picks one
#: variant of a family the source does not name; those keep the canonical org
#: and a slug of the source name.
MODEL_IDS = {
    "o3": "openai/o3",
    "Claude-4.1-Opus": "anthropic/claude-opus-4.1",
    "GPT-5": "openai/gpt-5",
    "Gemini-3-Pro-Preview": "google/gemini-3-pro-preview",
    "GPT-5.1": "openai/gpt-5.1",
    "Claude-4-Opus": "anthropic/claude-opus-4",
    "GPT-5-mini": "openai/gpt-5-mini",
    "Gemini-2.5-Pro": "google/gemini-2.5-pro",
    "Grok-4": "xai/grok-4",
    "Deepseek-R1-0528": "deepseek-ai/DeepSeek-R1-0528",
    "GPT-OSS-120B": "openai/gpt-oss-120b",
    "Qwen3-235B-A22B-Thinking-2507": "Qwen/Qwen3-235B-A22B-Thinking-2507",
    "o4-mini": "openai/o4-mini",
    "Claude-4-Sonnet": "anthropic/claude-sonnet-4",
    "Qwen3-235B-A22B-2507": "alibaba/qwen3-235b-a22b-2507",
    "GPT-4.1": "openai/gpt-4.1",
    "GPT-4.1-mini": "openai/gpt-4.1-mini",
    "Qwen3-30B-A3B-Instruct-2507": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "Gemini-2.5-Pro-Preview": "google/gemini-2.5-pro-preview",
    "GLM-4.5": "zai-org/GLM-4.5",
    "Deepseek-R1": "deepseek-ai/DeepSeek-R1",
    "Deepseek-V3": "deepseek-ai/DeepSeek-V3",
    "Qwen3-235B-A22B": "Qwen/Qwen3-235B-A22B",
    "Kimi-K2": "moonshotai/kimi-k2",
    "Grok-3": "xai/grok-3",
    "QwQ-32B": "Qwen/QwQ-32B",
    "Claude-3-7-Sonnet": "anthropic/claude-sonnet-3.7",
    "Gemini-2.5-Flash": "google/gemini-2.5-flash",
    "Olmo-3.1-32B-Instruct": "allenai/Olmo-3.1-32B-Instruct",
    "Qwen3-32B": "Qwen/Qwen3-32B",
    "Gemini-2.5-Flash-Preview": "google/gemini-2.5-flash-preview",
    "GPT-OSS-20B": "openai/gpt-oss-20b",
    "GPT-5-nano": "openai/gpt-5-nano",
    "Mistral-Small-3.1": "mistralai/mistral-small-3.1",
    "Mistral-Medium-3": "mistralai/mistral-medium-3",
    "Minimax-M1": "minimax/minimax-m1",
    "Llama-4-Maverick": "meta/llama-4-maverick",
    "Llama-4-Scout": "meta/llama-4-scout",
}

BENCHMARK_ID = "sciarena"

#: Elo and rank have no fixed range; cost has no upper end.
METRIC_BOUNDS = {
    "elo": {"min_score": float("-inf"), "max_score": float("inf")},
    "rank": {"min_score": 1.0, "max_score": float("inf")},
    "cost_per_100_calls_usd": {"min_score": 0.0, "max_score": float("inf")},
}

SOURCE_URL = "https://sciarena.allen.ai/api/leaderboard"


def make_source_data() -> dict:
    return {
        "source_type": "url",
        "dataset_name": "SciArena leaderboard API",
        "url": [SOURCE_URL],
    }


def load_rows(input_json: Path) -> list[dict]:
    return json.loads(input_json.read_text(encoding="utf-8"))


def slugify_model_name(raw_model_id: str) -> str:
    # Keep close to source aliases while ensuring a single path segment.
    model_name = sanitize_filename(raw_model_id.strip().lower())
    return model_name.replace("\\", "-").replace("/", "-")


def normalize_model(raw_model_id: str) -> tuple[str, str]:
    """Return ``(model_info.id, developer)`` for a SciArena modelId."""
    if raw_model_id not in MODEL_IDS:
        raise KeyError(
            f"No model id for modelId={raw_model_id!r}. "
            "Add its eval-card-registry id to MODEL_IDS before exporting."
        )
    model_id = MODEL_IDS[raw_model_id]
    return model_id, developer_for(model_id.split("/", 1)[0])


def make_results(
    row: dict, metric_bounds: dict[str, dict[str, float]] = METRIC_BOUNDS
) -> list[dict]:
    results = []

    results.append(
        {
            "evaluation_result_id": "overall::elo",
            "evaluation_name": BENCHMARK_ID,
            "source_data": make_source_data(),
            "metric_config": {
                "metric_id": "elo",
                "metric_name": "Elo rating",
                "metric_kind": "elo",
                "metric_unit": "points",
                "lower_is_better": False,
                "score_type": "continuous",
                **metric_bounds["elo"],
                "additional_details": {
                    "raw_metric_field": "rating",
                    "raw_evaluation_name": "overall_elo",
                },
            },
            "score_details": {
                "score": float(row["rating"]),
                "additional_details": {
                    "num_battles": str(row["num_battles"]),
                    "rating_q025": str(row["rating_q025"]),
                    "rating_q975": str(row["rating_q975"]),
                    "variance": str(row["variance"]),
                },
            },
        }
    )

    results.append(
        {
            "evaluation_result_id": "overall::rank",
            "evaluation_name": BENCHMARK_ID,
            "source_data": make_source_data(),
            "metric_config": {
                "metric_id": "sciarena.rank",
                "metric_name": "Rank",
                "metric_kind": "rank",
                "metric_unit": "position",
                "lower_is_better": True,
                "score_type": "continuous",
                **metric_bounds["rank"],
                "additional_details": {"raw_evaluation_name": "overall_rank"},
            },
            "score_details": {
                "score": float(row["rank"]),
            },
        }
    )

    if row.get("cost_per_100_calls_usd") is not None:
        results.append(
            {
                "evaluation_result_id": "overall::cost_per_100_calls_usd",
                "evaluation_name": BENCHMARK_ID,
                "source_data": make_source_data(),
                "metric_config": {
                    "metric_id": "cost_per_100_calls_usd",
                    "metric_name": "Cost per 100 calls",
                    "metric_kind": "cost",
                    "metric_unit": "usd",
                    "lower_is_better": True,
                    "score_type": "continuous",
                    **metric_bounds["cost_per_100_calls_usd"],
                    "additional_details": {
                        "raw_evaluation_name": "overall_cost_per_100_calls_usd"
                    },
                },
                "score_details": {
                    "score": float(row["cost_per_100_calls_usd"]),
                },
            }
        )

    return results


def make_log(row: dict, retrieved_timestamp: str) -> tuple[dict, str, str]:
    raw_model_id = row["modelId"]
    model_id, developer = normalize_model(raw_model_id)
    _, developer_dir, model_dir = datastore_path_components(
        BENCHMARK_ID, model_id, developer
    )

    log = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_id": (
            f"sciarena/{developer}/{slugify_model_name(raw_model_id)}/"
            f"{retrieved_timestamp}"
        ),
        "retrieved_timestamp": retrieved_timestamp,
        "source_metadata": {
            "source_name": "SciArena leaderboard API",
            "source_type": "documentation",
            "source_organization_name": "Ai2",
            "source_organization_url": "https://sciarena.allen.ai",
            "evaluator_relationship": "third_party",
            "additional_details": {
                "api_endpoint": SOURCE_URL,
            },
        },
        "eval_library": {
            "name": "SciArena",
            "version": "unknown",
        },
        "model_info": {
            "name": raw_model_id,
            "id": model_id,
            "developer": developer,
            "additional_details": {
                "raw_model_id": raw_model_id,
                "deployment_type": "unknown",
                "model_availability": "unknown",
            },
        },
        "evaluation_results": make_results(row),
    }
    return log, developer_dir, model_dir


def convert_rows(
    rows: list[dict],
    out_root: Path,
    retrieved_timestamp: str,
) -> SourceConversionResult[EvaluationLogOutput]:
    outputs = []
    failures = []
    for index, row in enumerate(rows):
        try:
            raw_log, developer, model = make_log(row, retrieved_timestamp)
            log = EvaluationLog.model_validate(raw_log)
            outputs.append(
                EvaluationLogOutput(
                    eval_log=log,
                    base_dir=out_root / 'sciarena',
                    developer=developer,
                    model_name=model,
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=f'SciArena row {index}',
                    reason=str(exc),
                    source_record=row,
                )
            )
    return SourceConversionResult(
        source_name='SciArena leaderboard API',
        total_records=len(rows),
        records=outputs,
        failures=failures,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-json", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--failure-report", type=Path)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    rows = load_rows(args.input_json)
    retrieved_timestamp = str(time.time())

    result = convert_rows(rows, args.output_dir, retrieved_timestamp)
    paths = save_evaluation_logs(result.records)
    for path in paths:
        print(path)
    print(f"Exported {len(paths)} model(s).")
    if result.failures:
        report_path = save_failure_report(
            result,
            args.failure_report
            or default_failure_report_path(args.output_dir / 'sciarena'),
        )
        print(f'Failure report: {report_path}')
        result.raise_if_incomplete()


if __name__ == "__main__":
    main()
