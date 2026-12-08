"""Last Translation Benchmark (LTBv1) -> Every Eval Ever converter.

LTB is a live, human-authored benchmark of hard-to-translate inputs. Each example
carries verification rules, and each translation (by a human or an MT system) is
judged against every rule by an LLM judge (Gemini 3.1 Pro). A translation passes
an example only if it satisfies *all* of that example's rules -- this is exactly
how the LTB leaderboard score is computed (scripts/41-score_leaderboard.py).

This converter turns that into EEE records: one aggregate JSON per translation
system, plus a companion instance-level JSONL with one row per example.

    data/last-translation-benchmark/
      google/
        gemini-3.1-pro-preview/
          {uuid}.json           # aggregate: overall + per-language-pair scores
          {uuid}_samples.jsonl  # one row per example
      facebook/
        nllb-200-3.3B/
          ...

Input:
    v1.json from the LTB release (scripts/03a-prepare_release.py), available at
      https://hf.co/datasets/zouhar/last-translation-benchmark  (data/v1.json)
      http://last-translation-benchmark.vilda.net/LTBv1.json

Usage:
    Run with uv:
    ``uv run python -m every_eval_ever.adapters.last_translation_benchmark.adapter``

    ADAPTER --input-path path/to/v1.json
    ADAPTER --input-path path/to/v1.json --output-dir data
    ADAPTER --input-path path/to/v1.json --aggregate-only
    ADAPTER --input-path path/to/v1.json --include-human
    ADAPTER --input-path path/to/v1.json --no-registry-resolve
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import math
import re
import sys
import tempfile
import time
import uuid as uuid_mod
from pathlib import Path
from typing import Any

import requests

from every_eval_ever.converters.common.metrics import infer_item_score_type
from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    Format,
    GenerationArgs,
    GenerationConfig,
    HashAlgorithm,
    InferenceEngine,
    MetricConfig,
    ScoreDetails,
    ScoreType,
    SourceDataHf,
    SourceMetadata,
    SourceType,
    StandardError,
    Uncertainty,
)
from every_eval_ever.eval_types import ModelInfo as EeeModelInfo
from every_eval_ever.helpers import SCHEMA_VERSION
from every_eval_ever.helpers.details import llm_scoring_details
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    SourceRecordsError,
    datastore_output_dir,
    datastore_repo_file_path,
    default_failure_report_path,
    save_failure_report,
)
from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog

from .ltb_constants import (
    BENCHMARK_NAME,
    DATASET_VERSION,
    EVAL_LIBRARY,
    LLM_SCORING,
    LTB_HF_REPO,
    METRIC_PASS_RATE,
    METRIC_RULE_PASS_RATE,
    MODEL_ALIASES,
    MODEL_PREFIX_BLOCKLIST,
    MODEL_REGISTRY,
    NEEDS_REVIEW_KEY,
    PROMPT_NOT_REPRODUCIBLE,
    SOURCE_METADATA,
    TAGS,
    TRANSLATE_PROMPT_TEMPLATE,
)
from .ltb_instance_level import build_instance_record
from .ltb_types import ModelInfo, Outcome, Stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ltb2eee")

RESOLVER_URL = "https://evaleval-entity-registry.hf.space/api/v1/resolve"
DEFAULT_OUTPUT_DIR = f"/tmp/eee-{BENCHMARK_NAME}-smoke/data"


# ---------------------------------------------------------------------------
# Identity helpers
# ---------------------------------------------------------------------------

def slugify(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-")
    return slug or "unknown"


def resolve_canonical_model_id(
    raw_model_id: str,
    *,
    enabled: bool = True,
    timeout: float = 15.0,
) -> tuple[str, dict[str, str]]:
    """Resolve a raw model id against eval-card-registry in side-effect-free exact mode.

    Never fatal: opt-out, network failures, and misses fall back to ``raw_model_id``
    and record provenance strings for ``model_info.additional_details``.
    """
    if not enabled:
        return raw_model_id, {"model_id_resolution": "offline"}

    try:
        response = requests.post(
            RESOLVER_URL,
            json={
                "raw_value": raw_model_id,
                "entity_type": "model",
                "mode": "exact",
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001 -- never fatal by design
        return raw_model_id, {
            "model_id_resolution": "unreachable",
            "model_id_resolution_error": f"{type(exc).__name__}: {exc}"[:200],
        }

    canonical_id = payload.get("canonical_id")
    if canonical_id and not payload.get("created_new"):
        provenance: dict[str, str] = {"model_id_resolution": "registry"}
        if payload.get("strategy"):
            provenance["model_id_resolution_strategy"] = str(payload["strategy"])
        if payload.get("review_status"):
            provenance["model_id_review_status"] = str(payload["review_status"])
        return str(canonical_id), provenance

    return raw_model_id, {
        "model_id_resolution": "no_match",
        "model_id_resolution_strategy": str(payload.get("strategy") or "no_match"),
    }


def resolve_model(
    display_name: str,
    stats: Stats,
    *,
    registry_resolve: bool = True,
) -> ModelInfo | None:
    """Map an LTB display name onto an EEE model identity, or None if unknown."""
    entry = MODEL_REGISTRY.get(display_name)
    if entry is None:
        if display_name not in stats.models_unknown:
            stats.models_unknown.append(display_name)
        return None

    source_model_id = entry["id"]
    is_reference = bool(entry.get("is_reference", False))
    canonical_id, resolution_details = resolve_canonical_model_id(
        source_model_id,
        enabled=registry_resolve and not is_reference,
    )
    return ModelInfo(
        display_name=display_name,
        model_id=canonical_id,
        developer=entry.get("developer", canonical_id.split("/")[0]),
        platform=entry.get("platform"),
        deployment_type=entry.get("deployment", "unknown"),
        availability=entry.get("availability", "unknown"),
        needs_review=entry.get(NEEDS_REVIEW_KEY),
        engine=entry.get("engine"),
        prompt=entry.get("prompt"),
        prompt_note=entry.get("prompt_note"),
        gen_args=entry.get("gen_args"),
        is_reference=is_reference,
        source_model_id=source_model_id if canonical_id != source_model_id else None,
        resolution_details=resolution_details,
    )


def deterministic_uuid(*parts: str) -> str:
    """Stable UUID-v4-shaped id, so re-running does not churn filenames.

    The EEE schema requires the v4 version/variant nibbles, so they are forced.
    """
    digest = hashlib.sha256("::".join(parts).encode("utf-8")).hexdigest()
    chars = list(digest[:32])
    chars[12] = "4"
    chars[16] = "89ab"[int(digest[16], 16) % 4]
    h = "".join(chars)
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def language_pair(example: dict) -> str:
    src = example.get("source_lang_iso")
    tgt = example.get("target_lang_iso")
    if src and tgt:
        return f"{src}-{tgt}"
    src_name = (example.get("source_lang") or "unknown").split("(")[0].strip()
    tgt_name = (example.get("target_lang") or "unknown").split("(")[0].strip()
    return f"{slugify(src_name)}-{slugify(tgt_name)}".lower()


# ---------------------------------------------------------------------------
# Reading LTB outcomes
# ---------------------------------------------------------------------------

def collect_outcomes(
    examples: list[dict], stats: Stats, include_human: bool, missing_translation: str = "fail"
) -> dict[str, list[Outcome]]:
    """Group every scored (example, system) pair by system display name."""
    by_model: dict[str, list[Outcome]] = collections.defaultdict(list)
    stats.examples_total = len(examples)

    for example in examples:
        tags = tuple(example.get("tags") or [])
        pair = language_pair(example)
        rules_total_expected = len(example.get("verification_rules") or [])

        for mt in example.get("translations") or []:
            name = mt.get("model")
            if not name:
                continue
            if name.startswith(MODEL_PREFIX_BLOCKLIST):
                stats.skipped_blocklisted += 1
                continue
            if name == "human" and not include_human:
                continue

            verified = mt.get("verified")
            if not verified or any(v is None for v in verified):
                # No usable judge verdict -> not scored. This is the ONLY filter
                # LTB itself applies (scripts/03b-bake_results_paper.py and
                # scripts/41-score_leaderboard.py both key off verified_extra).
                stats.skipped_unverified += 1
                continue

            translation = mt.get("translation")
            if translation is None or translation == "":
                # A missing/empty translation that still carries a verdict is a
                # *recorded failure to produce output*, and LTB keeps it in the
                # denominator (the verdict is already all-False). Matching that is
                # what makes these scores identical to the published leaderboard
                # and to the paper's computed/baked.json.
                stats.missing_translations += 1
                if missing_translation == "skip":
                    stats.skipped_no_translation += 1
                    continue
                translation = ""

            rules_passed = sum(1 for v in verified if v)
            by_model[name].append(
                Outcome(
                    example_id=example.get("id"),
                    passed=all(verified),
                    rules_passed=rules_passed,
                    rules_total=len(verified) or rules_total_expected,
                    translation=translation,
                    tags=tags,
                    lang_pair=pair,
                    verified=tuple(bool(v) for v in verified),
                    example=example,
                )
            )

    merge_aliases(by_model, stats)
    stats.models_seen = len(by_model)
    return by_model


def merge_aliases(by_model: dict[str, list[Outcome]], stats: Stats) -> None:
    """Fold aliased display names into their canonical system, in place.

    Some systems appear under two LTB display names because they were run twice
    through different providers. MODEL_ALIASES says which name is canonical; on
    an example both scored, the canonical run wins. Emitting them as two records
    would make one model look like two to every consumer of the datastore.
    """
    for alias, canonical in MODEL_ALIASES.items():
        alias_outcomes = by_model.pop(alias, None)
        if not alias_outcomes:
            continue
        canonical_outcomes = by_model.setdefault(canonical, [])
        already = {o.example_id for o in canonical_outcomes}
        added = [o for o in alias_outcomes if o.example_id not in already]
        canonical_outcomes.extend(added)
        stats.aliases_merged[alias] = {
            "canonical": canonical,
            "alias_examples": len(alias_outcomes),
            "contributed": len(added),
            "overridden_by_canonical": len(alias_outcomes) - len(added),
        }
        logger.info(
            "merged %r into %r: %d of its %d examples were already covered by "
            "%r and kept from there, %d added",
            alias, canonical, len(alias_outcomes) - len(added), len(alias_outcomes),
            canonical, len(added),
        )


# ---------------------------------------------------------------------------
# Aggregate record
# ---------------------------------------------------------------------------

def _uncertainty(score: float, n: int) -> Uncertainty:
    se = math.sqrt(max(score * (1.0 - score), 0.0) / n) if n else 0.0
    return Uncertainty(
        standard_error=StandardError(value=se, method="analytic"),
        num_samples=n,
    )


def _source_data(
    subset: str, pair: str | None, outcomes: list[Outcome], max_sample_ids: int
) -> SourceDataHf:
    details = {"subset": subset, "dataset_version": DATASET_VERSION}
    if pair:
        details["language_pair"] = pair
    sample_ids = (
        [str(o.example_id) for o in outcomes]
        if max_sample_ids and len(outcomes) <= max_sample_ids
        else None
    )
    return SourceDataHf(
        dataset_name="Last Translation Benchmark",
        source_type="hf_dataset",
        hf_repo=LTB_HF_REPO,
        hf_split="train",
        samples_number=len(outcomes),
        sample_ids=sample_ids,
        additional_details=details,
    )


def _llm_scoring() -> dict[str, str]:
    """The judge configuration, as ``metric_config.additional_details`` carries it."""
    return llm_scoring_details(
        [
            {
                "model_info": EeeModelInfo(**judge["model_info"]),
                "weight": judge.get("weight"),
            }
            for judge in LLM_SCORING["judges"]
        ],
        LLM_SCORING["input_prompt"],
        additional_details=dict(LLM_SCORING["additional_details"]),
    )


def _generation_config(model: ModelInfo | None) -> GenerationConfig:
    """Decoding parameters and prompt format actually used for this system.

    The OpenRouter-served LLMs (scripts/20b) were queried with defaults and a
    single generic prompt. The dedicated MT systems (scripts/22) each have real,
    published decoding parameters and, in several cases, their own prompt format.
    """
    gen_args: dict[str, Any] = {}
    details: dict[str, str] = {}

    if model is not None and model.is_reference:
        pass
    elif model is not None and model.gen_args:
        gen_args.update(model.gen_args)
    else:
        details["decoding"] = (
            "LTB does not publish decoding parameters for the API-served systems; "
            "they were queried with provider defaults"
        )

    prompt = model.prompt if model is not None else None
    if prompt is PROMPT_NOT_REPRODUCIBLE:
        details["prompt_format"] = (
            (model.prompt_note if model is not None else None)
            or "not reproducible from the public release"
        )
    elif isinstance(prompt, str):
        gen_args["prompt_template"] = prompt
    else:
        gen_args["prompt_template"] = TRANSLATE_PROMPT_TEMPLATE

    return GenerationConfig(
        generation_args=GenerationArgs(**gen_args) if gen_args else None,
        additional_details=details or None,
    )


def _result(
    *,
    subset: str,
    pair: str | None,
    metric: dict,
    outcomes: list[Outcome],
    rule_level: bool,
    max_sample_ids: int,
    suffix: str = "",
    model: ModelInfo | None = None,
) -> EvaluationResult:
    if rule_level:
        total = sum(o.rules_total for o in outcomes)
        passed = sum(o.rules_passed for o in outcomes)
        score = passed / total if total else 0.0
        n = total
    else:
        n = len(outcomes)
        score = sum(1 for o in outcomes if o.passed) / n if n else 0.0

    scope = pair or "overall"
    name = f"{subset} {pair}" if pair else subset
    description = (
        f"Fraction of individual verification rules passed on {subset}"
        if rule_level
        else f"Fraction of {subset} examples whose translation passed all verification rules"
    )
    if pair:
        description += f" for language pair {pair}"

    if pair:
        aggregation_level = "language_pair"
    elif subset == TAGS[0]:
        aggregation_level = "overall"
    else:
        aggregation_level = "subset"

    metric_config = MetricConfig(
        evaluation_description=description,
        metric_id=metric["metric_id"],
        metric_name=metric["metric_name"],
        metric_kind=metric["metric_kind"],
        metric_unit=metric["metric_unit"],
        lower_is_better=metric["lower_is_better"],
        score_type=ScoreType(metric["score_type"]),
        min_score=metric["min_score"],
        max_score=metric["max_score"],
        additional_details=_llm_scoring(),
    )

    return EvaluationResult(
        evaluation_result_id=f"{BENCHMARK_NAME}/{subset}/{scope}/{metric['metric_id']}{suffix}",
        evaluation_name=name,
        source_data=_source_data(subset, pair, outcomes, max_sample_ids),
        metric_config=metric_config,
        score_details=ScoreDetails(
            score=score,
            uncertainty=_uncertainty(score, n),
            additional_details={
                "aggregation_level": aggregation_level,
                "examples_scored": str(len(outcomes)),
                "examples_passed": str(sum(1 for o in outcomes if o.passed)),
                "rules_scored": str(sum(o.rules_total for o in outcomes)),
                "rules_passed": str(sum(o.rules_passed for o in outcomes)),
            },
        ),
        generation_config=_generation_config(model),
    )


def build_aggregate(
    model: ModelInfo,
    outcomes: list[Outcome],
    retrieved_timestamp: str,
    min_pair_size: int,
    max_sample_ids: int,
    per_language: bool,
    disambiguate: bool = False,
) -> EvaluationLog:
    """Return an ``EvaluationLog`` for one LTB system.

    ``evaluation_id`` is keyed on ``DATASET_VERSION`` and the raw LTB display
    name (never on ``retrieved_timestamp`` or the registry-resolved ``model_id``)
    so repeated conversions are idempotent and resilient to registry remaps.
    """
    raw_key = slugify(model.display_name).lower()
    suffix = f"@{raw_key}" if disambiguate else ""
    evaluation_id = f"{BENCHMARK_NAME}/{DATASET_VERSION}/{raw_key}"

    results: list[EvaluationResult] = []
    for subset in TAGS:
        subset_outcomes = [o for o in outcomes if subset in o.tags]
        if not subset_outcomes:
            continue
        results.append(
            _result(
                subset=subset,
                pair=None,
                metric=METRIC_PASS_RATE,
                outcomes=subset_outcomes,
                rule_level=False,
                max_sample_ids=max_sample_ids,
                suffix=suffix,
                model=model,
            )
        )
        results.append(
            _result(
                subset=subset,
                pair=None,
                metric=METRIC_RULE_PASS_RATE,
                outcomes=subset_outcomes,
                rule_level=True,
                max_sample_ids=max_sample_ids,
                suffix=suffix,
                model=model,
            )
        )

    primary = TAGS[0]
    if per_language:
        primary_outcomes = [o for o in outcomes if primary in o.tags]
        by_pair: dict[str, list[Outcome]] = collections.defaultdict(list)
        for o in primary_outcomes:
            by_pair[o.lang_pair].append(o)
        for pair in sorted(by_pair):
            pair_outcomes = by_pair[pair]
            if len(pair_outcomes) < min_pair_size:
                continue
            results.append(
                _result(
                    subset=primary,
                    pair=pair,
                    metric=METRIC_PASS_RATE,
                    outcomes=pair_outcomes,
                    rule_level=False,
                    max_sample_ids=max_sample_ids,
                    suffix=suffix,
                    model=model,
                )
            )

    model_details: dict[str, str] = {
        "deployment_type": model.deployment_type,
        "model_availability": model.availability,
        "ltb_display_name": model.display_name,
    }
    if model.source_model_id:
        model_details["ltb_source_model_id"] = model.source_model_id
    model_details.update(model.resolution_details)

    merged_from = sorted(a for a, c in MODEL_ALIASES.items() if c == model.display_name)
    if merged_from:
        model_details["ltb_merged_display_names"] = "; ".join(merged_from)
        model_details["ltb_merge_note"] = (
            "the same model run twice under two LTB display names; this record is the "
            f"{model.display_name!r} run, which already covers every example the other "
            "one scored"
        )
    if model.needs_review:
        model_details["id_provenance"] = model.needs_review

    model_info = EeeModelInfo(
        name=model.display_name,
        id=model.model_id,
        developer=model.developer,
        inference_platform=model.platform,
        inference_engine=InferenceEngine(name=model.engine) if model.engine else None,
        additional_details=model_details,
    )

    source_metadata = SourceMetadata(
        source_name=SOURCE_METADATA["source_name"],
        source_type=SourceType(SOURCE_METADATA["source_type"]),
        source_organization_name=SOURCE_METADATA["source_organization_name"],
        source_organization_url=SOURCE_METADATA["source_organization_url"],
        evaluator_relationship=EvaluatorRelationship(SOURCE_METADATA["evaluator_relationship"]),
        additional_details=dict(SOURCE_METADATA["additional_details"]),
    )

    eval_library = EvalLibrary(
        name=EVAL_LIBRARY["name"],
        version=EVAL_LIBRARY["version"],
        additional_details=dict(EVAL_LIBRARY["additional_details"]),
    )

    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=evaluation_id,
        retrieved_timestamp=retrieved_timestamp,
        source_metadata=source_metadata,
        eval_library=eval_library,
        model_info=model_info,
        evaluation_results=results,
    )


# ---------------------------------------------------------------------------
# Conversion and publication
# ---------------------------------------------------------------------------

def convert_examples(
    examples: list[dict],
    *,
    retrieved_timestamp: str,
    include_human: bool = False,
    missing_translation: str = "fail",
    min_examples: int = 100,
    min_pair_size: int = 5,
    max_sample_ids: int = 200,
    per_language: bool = True,
    aggregate_only: bool = False,
    only_models: list[str] | None = None,
    random_uuid: bool = False,
    registry_resolve: bool = True,
) -> tuple[
    list[tuple[EvaluationLog, str, list[InstanceLevelEvaluationLog]]],
    SourceConversionResult[EvaluationLog],
    Stats,
]:
    """Convert raw LTB examples into validated Pydantic logs and instance rows."""
    stats = Stats()
    by_model = collect_outcomes(
        examples,
        stats,
        include_human=include_human,
        missing_translation=missing_translation,
    )

    if only_models:
        wanted = set(only_models)
        by_model = {k: v for k, v in by_model.items() if k in wanted}

    total_systems = len(by_model)
    exclusions: list[SourceRecordExclusion] = []
    failures: list[SourceRecordFailure] = []

    # Systems that were only run on a handful of examples produce a score that
    # is not comparable to the rest of the table; drop them by default.
    thin = {name: len(o) for name, o in by_model.items() if len(o) < min_examples}
    if thin:
        logger.warning(
            "%d system(s) below --min-examples=%d, skipped: %s",
            len(thin),
            min_examples,
            ", ".join(f"{n} ({c})" for n, c in sorted(thin.items(), key=lambda kv: -kv[1])),
        )
        for name, count in sorted(thin.items()):
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=name,
                    reason=f"scored on {count} examples, below min_examples={min_examples}",
                    source_record={"display_name": name, "examples_scored": count},
                )
            )
        by_model = {k: v for k, v in by_model.items() if k not in thin}
        stats.models_thin = thin

    resolved: dict[str, ModelInfo] = {}
    for name in sorted(by_model):
        model = resolve_model(name, stats, registry_resolve=registry_resolve)
        if model is None:
            failures.append(
                SourceRecordFailure(
                    source_ref=name,
                    reason="display name not in MODEL_REGISTRY",
                    source_record={
                        "display_name": name,
                        "examples_scored": len(by_model[name]),
                    },
                )
            )
            continue
        resolved[name] = model

    collisions: dict[str, list[str]] = collections.defaultdict(list)
    for name, model in resolved.items():
        collisions[model.model_id].append(name)
    shared_ids = {mid for mid, names in collisions.items() if len(names) > 1}
    for model_id, names in sorted(collisions.items()):
        if len(names) > 1:
            logger.warning(
                "model id %s is shared by %d LTB display names (%s); writing one result "
                "file per display name in the same folder, with the display name appended to "
                "evaluation_result_id - add a MODEL_ALIASES entry if they are one model run twice",
                model_id,
                len(names),
                ", ".join(names),
            )

    bundles: list[tuple[EvaluationLog, str, list[InstanceLevelEvaluationLog]]] = []
    converted_logs: list[EvaluationLog] = []
    for display_name, model in resolved.items():
        outcomes = by_model[display_name]
        log = build_aggregate(
            model,
            outcomes,
            retrieved_timestamp,
            min_pair_size=min_pair_size,
            max_sample_ids=max_sample_ids,
            per_language=per_language,
            disambiguate=model.model_id in shared_ids,
        )
        if not log.evaluation_results:
            logger.warning(
                "no results for %s (no examples in tags %s) - skipped",
                model.display_name,
                TAGS,
            )
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=display_name,
                    reason=f"no scored examples matching tags {TAGS}",
                    source_record={
                        "display_name": display_name,
                        "examples_scored": len(outcomes),
                    },
                )
            )
            continue

        file_uuid = (
            str(uuid_mod.uuid4())
            if random_uuid
            else deterministic_uuid(BENCHMARK_NAME, DATASET_VERSION, model.display_name)
        )

        instance_rows: list[InstanceLevelEvaluationLog] = []
        if not aggregate_only:
            primary = TAGS[0]
            primary_result_id = next(
                (
                    r.evaluation_result_id
                    for r in log.evaluation_results
                    if r.evaluation_result_id
                    and r.evaluation_result_id.startswith(f"{BENCHMARK_NAME}/{primary}/overall/")
                    and METRIC_PASS_RATE["metric_id"] in r.evaluation_result_id
                ),
                None,
            )
            if primary_result_id is not None:
                primary_outcomes = [o for o in outcomes if primary in o.tags]
                for outcome in sorted(primary_outcomes, key=lambda x: x.example_id):
                    instance_rows.append(
                        build_instance_record(
                            outcome,
                            model,
                            evaluation_id=log.evaluation_id,
                            evaluation_name=primary,
                            evaluation_result_id=primary_result_id,
                        )
                    )
                stats.instance_rows += len(instance_rows)

        bundles.append((log, file_uuid, instance_rows))
        converted_logs.append(log)

    result = SourceConversionResult(
        source_name=BENCHMARK_NAME,
        total_records=total_systems,
        records=converted_logs,
        failures=failures,
        exclusions=exclusions,
    )
    return bundles, result, stats


def publish_bundles(
    bundles: list[tuple[EvaluationLog, str, list[InstanceLevelEvaluationLog]]],
    output_dir: Path,
) -> list[Path]:
    """Stage sidecar JSONLs and atomically publish all logs via ``publish_evaluation_logs``."""
    if not bundles:
        return []

    with tempfile.TemporaryDirectory(prefix=f"eee-{BENCHMARK_NAME}-") as staging:
        staging_root = Path(staging)
        logs: list[EvaluationLog] = []
        file_uuids: list[str] = []
        has_instances = False

        for log, file_uuid, instance_rows in bundles:
            if instance_rows:
                has_instances = True
                sample_name = f"{file_uuid}_samples.jsonl"
                staged_dir = datastore_output_dir(
                    staging_root,
                    BENCHMARK_NAME,
                    log.model_info.id,
                    log.model_info.developer,
                )
                staged_dir.mkdir(parents=True, exist_ok=True)
                staged_file = staged_dir / sample_name

                hasher = hashlib.sha256()
                with staged_file.open("wb") as handle:
                    for row in instance_rows:
                        line_bytes = (
                            json.dumps(
                                row.model_dump(mode="json", exclude_none=True),
                                ensure_ascii=False,
                                allow_nan=False,
                            )
                            + "\n"
                        ).encode("utf-8")
                        hasher.update(line_bytes)
                        handle.write(line_bytes)

                primary_result_id = instance_rows[0].evaluation_result_id or ""
                log.detailed_evaluation_results = DetailedEvaluationResults(
                    format=Format.jsonl,
                    file_path=datastore_repo_file_path(
                        BENCHMARK_NAME,
                        log.model_info.id,
                        log.model_info.developer,
                        sample_name,
                    ),
                    # Each row's score is the example's pass/fail verdict.
                    item_score_type=infer_item_score_type(
                        row.evaluation.score for row in instance_rows
                    ),
                    hash_algorithm=HashAlgorithm.sha256,
                    checksum=hasher.hexdigest(),
                    total_rows=len(instance_rows),
                    additional_details={
                        "linked_result": primary_result_id,
                        "note": (
                            "one row per LTBv1 example; per-language-pair aggregate results "
                            "reuse these rows, grouped by metadata.language_pair"
                        ),
                    },
                )

            logs.append(log)
            file_uuids.append(file_uuid)

        return publish_evaluation_logs(
            logs,
            output_dir,
            file_uuids,
            staged_output_dir=staging_root if has_instances else None,
            collection_override=BENCHMARK_NAME,
        )


def _failure_report_target(output_dir: Path) -> Path:
    return output_dir / BENCHMARK_NAME if output_dir.name == "data" else output_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--input-path",
        required=True,
        help="path to LTB v1.json (list of examples)",
    )
    ap.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=(
            f"base data root passed to publish_evaluation_logs "
            f"(writes under <output-dir>/{BENCHMARK_NAME}/<dev>/<model>/; "
            f"default: {DEFAULT_OUTPUT_DIR})"
        ),
    )
    ap.add_argument(
        "--failure-report",
        default=None,
        help="optional path for the failure/exclusion report (defaults outside data/)",
    )
    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="skip the instance-level {uuid}_samples.jsonl files",
    )
    ap.add_argument(
        "--include-human",
        action="store_true",
        help="also emit the human contributor translations as a reference row",
    )
    ap.add_argument(
        "--no-per-language",
        action="store_true",
        help="omit per-language-pair results, keep overall only",
    )
    ap.add_argument(
        "--missing-translation",
        choices=["fail", "skip"],
        default="fail",
        help=(
            "how to treat a null/empty translation that still carries a judge "
            "verdict: 'fail' keeps it in the denominator, reproducing LTB's "
            "published numbers exactly (default); 'skip' excludes it"
        ),
    )
    ap.add_argument(
        "--min-examples",
        type=int,
        default=100,
        help=(
            "skip systems scored on fewer than this many examples; LTBv1 has a "
            "long tail of systems run on <50 examples (default: 100)"
        ),
    )
    ap.add_argument(
        "--min-pair-size",
        type=int,
        default=5,
        help="minimum examples for a per-language-pair result (default: 5)",
    )
    ap.add_argument(
        "--max-sample-ids",
        type=int,
        default=200,
        help=(
            "include source_data.sample_ids when a result has at most this many "
            "examples; 0 disables (default: 200)"
        ),
    )
    ap.add_argument(
        "--only-model",
        action="append",
        default=None,
        help="restrict to these LTB display names (repeatable)",
    )
    ap.add_argument(
        "--random-uuid",
        action="store_true",
        help="use a fresh uuid4 per file instead of a deterministic one",
    )
    ap.add_argument(
        "--retrieved-timestamp",
        default=None,
        help="Unix epoch string; defaults to now",
    )
    ap.add_argument(
        "--no-registry-resolve",
        action="store_true",
        help="skip live eval-card-registry model id resolution and use local MODEL_REGISTRY ids",
    )
    return ap.parse_args(argv)


def run(args: argparse.Namespace) -> list[Path]:
    input_path = Path(args.input_path).expanduser()
    if not input_path.exists():
        raise FileNotFoundError(
            f"input not found: {input_path} "
            f"(download data/v1.json from https://hf.co/datasets/{LTB_HF_REPO})"
        )

    examples = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(examples, list):
        raise ValueError(
            f"expected v1.json to be a list of examples, got {type(examples).__name__}"
        )

    retrieved_timestamp = args.retrieved_timestamp or f"{time.time():.6f}"
    output_dir = Path(args.output_dir).expanduser()

    bundles, result, stats = convert_examples(
        examples,
        retrieved_timestamp=retrieved_timestamp,
        include_human=args.include_human,
        missing_translation=args.missing_translation,
        min_examples=args.min_examples,
        min_pair_size=args.min_pair_size,
        max_sample_ids=args.max_sample_ids,
        per_language=not args.no_per_language,
        aggregate_only=args.aggregate_only,
        only_models=args.only_model,
        random_uuid=args.random_uuid,
        registry_resolve=not args.no_registry_resolve,
    )

    published = publish_bundles(bundles, output_dir)
    stats.files_written = len(published)

    logger.info("---")
    logger.info("examples in release:       %d", stats.examples_total)
    logger.info("systems converted:         %d", stats.files_written)
    logger.info("instance-level rows:       %d", stats.instance_rows)
    logger.info(
        "missing translations:      %d (policy: %s)",
        stats.missing_translations,
        args.missing_translation,
    )
    logger.info("  of those, skipped:       %d", stats.skipped_no_translation)
    logger.info("skipped, no judge verdict: %d", stats.skipped_unverified)
    logger.info("skipped, blocklisted:      %d", stats.skipped_blocklisted)

    if result.failures or result.exclusions or args.failure_report:
        report_path = (
            Path(args.failure_report).expanduser()
            if args.failure_report
            else default_failure_report_path(_failure_report_target(output_dir))
        )
        save_failure_report(result, report_path)
        logger.info("failure/exclusion report:  %s", report_path)

    result.raise_if_incomplete()
    return published


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args)
    except (FileNotFoundError, ValueError, SourceRecordsError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
