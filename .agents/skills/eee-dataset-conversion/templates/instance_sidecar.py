"""Template: instance `_items.jsonl` sidecar -- one row per graded sample x result.

Verified against every_eval_ever/adapters/openeval + instance_level_eval.schema.json.
Encodes output-required-for-single_turn, answer_attribution-as-list, token_usage
all-or-nothing, the exact sample_hash recipe, and the
mint-uuid -> stage items -> publish sequence that the repo's publisher enforces.

An items row says WHAT WAS GRADED and never holds a transcript. When producing the
result took more than one model call (interaction_type multi_turn or agentic), the
transcript is that rollout's row in the traces file (templates/trace_sidecar.py),
staged under the SAME `run_uuid` before the one publish call, and this row's
`rollout_id` is the join. The gate rejects a multi_turn or agentic row that has no
traces row.

`stage_instances` writes the items file under `flat/objects/<aa>/<bb>/` and links
it from the aggregate; `export_with_instances` wraps it with the uuid mint and the
publish call (which compresses companions to `.jsonl.zst` by default).
"""
import hashlib
import json
import uuid
from pathlib import Path

from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    Format,
    HashAlgorithm,
    ItemScoreType,
)
from every_eval_ever.helpers import SCHEMA_VERSION
from every_eval_ever.helpers.io import flat_object_path
from every_eval_ever.instance_level_types import (
    AnswerAttributionItem,
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    InteractionType,
    Output,
    TokenUsage,
)
from every_eval_ever.io import ITEMS_SUFFIX

SRC = "<src>"
COLLECTION = "<src>"          # same collection as the aggregate adapter


def _sample_hash(raw: str, reference: list[str]) -> str:   # ONE recipe — every adapter MUST match
    payload = json.dumps({"raw": raw, "reference": reference},   # FULL list, not first elem / not a str
                         sort_keys=True, separators=(",", ":"))  # canonical JSON; [] when empty
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()   # == adapters/openeval.sample_hash


def _instance(
    item,
    evaluation_id,
    evaluation_name,
    evaluation_result_id,
    model_id,
    *,
    run_uuid,
):
    tok = None                                             # token_usage is ALL-OR-NOTHING:
    if item.in_tok is not None and item.out_tok is not None:   # build it only if you have all three
        tok = TokenUsage(input_tokens=item.in_tok, output_tokens=item.out_tok,
                         total_tokens=item.in_tok + item.out_tok)
    return InstanceLevelEvaluationLog(
        schema_version=SCHEMA_VERSION,                     # same version as the aggregate
        run_uuid=run_uuid,                                 # REQUIRED FK: == aggregate.run_uuid == filename UUID
        evaluation_id=evaluation_id,                       # REQUIRED provenance id: matches aggregate's
        evaluation_result_id=evaluation_result_id,         # FK to THIS evaluation_results[] row
        evaluation_name=evaluation_name,                   # REQUIRED on the instance too (fallback FK)
        model_id=model_id,                                 # REQUIRED flat HF id == model_info.id
        sample_id=item.sample_id,                          # REQUIRED dataset id (e.g. gsm8k_0001)
        sample_hash=_sample_hash(item.raw, item.reference),# optional cross-model fallback for sample_id
        # The SOURCE's name for this attempt (an epoch, a trial name). None for one-shot
        # Q&A; on a multi_turn/agentic row it MUST equal its traces row's rollout_id.
        rollout_id=item.rollout_id,
        # single_turn = one model call; multi_turn = several, no tools; agentic = tools.
        interaction_type=InteractionType(item.interaction_type),
        input=Input(raw=item.raw,                          # bare question: model-INDEPENDENT, answer-FREE
                    reference=item.reference,              # list[str], NOT a str
                    formatted=item.prompt),                # optional: chat-templated / few-shot string
        # The final answer that was graded, list[str]. REQUIRED for single_turn. A
        # multi_turn/agentic row sets it only when the source records a final answer;
        # None when the grade came from the environment's end state.
        output=Output(raw=item.output) if item.output else None,
        answer_attribution=[AnswerAttributionItem(         # REQUIRED list ([] when nothing was extracted)
            # Where the value came from: the output, or one step of the rollout's trace
            # (step_id = that step's ATIF step_id). Leave step_id None for the output.
            step_id=item.answer_step_id,
            source=("output.raw" if item.answer_step_id is None
                    else f"trace.steps[{item.answer_step_id}].message"),
            extracted_value=item.parsed,                   # parsed answer (re-run scorer if source lacks it)
            extraction_method=item.scorer,                 # PLACEHOLDER: the scorer you ACTUALLY ran (e.g. "match")
            is_terminal=True)],                            # true = final answer
        evaluation=Evaluation(score=item.score),           # per-item score; scale -> aggregate metric_config, binary-vs-continuous -> item_score_type
        token_usage=tok,                                   # None unless all three counts present
        metadata={"subject": str(item.subject)})           # extras go HERE; str values only


def stage_instances(log, developer, items, staged_root, file_uuid,
                    collection=COLLECTION):
    """Write `flat/objects/<aa>/<bb>/<file_uuid>_items.jsonl` under `staged_root`.

    Sets `log.run_uuid` and `log.detailed_evaluation_results`; nothing is published
    until `publish_evaluation_logs` is called with the same uuid (which compresses
    the staged file to `.jsonl.zst` and updates `file_path`/`checksum` automatically).
    """
    del developer, collection
    model_id = log.model_info.id
    log.run_uuid = file_uuid
    repo_path = flat_object_path(file_uuid, suffix=ITEMS_SUFFIX)
    staged_path = Path(staged_root) / repo_path
    staged_path.parent.mkdir(parents=True, exist_ok=True)

    # READ the join keys off the aggregate instead of recomputing them: the instance FK
    # must equal the aggregate's evaluation_result_id, and re-deriving it by formula means
    # the two silently diverge the day either side's id scheme changes.
    result_ids = {r.evaluation_name: r.evaluation_result_id for r in log.evaluation_results}

    lines, digest = [], hashlib.sha256()
    for item in items:
        # DEFAULT one-log-per-model grain: look up the result PER ITEM so each line attaches
        # to the right aggregate result. An item with no matching result is an orphan FK --
        # fail loudly rather than emit a line pointing at nothing.
        name = f"{SRC}.{item.benchmark}"
        if name not in result_ids:
            raise ValueError(
                f"sample {item.sample_id!r} names {name!r}, which is not one of the "
                f"aggregate's results {sorted(result_ids)}")
        rec = _instance(
            item,
            log.evaluation_id,
            name,
            result_ids[name],
            model_id,
            run_uuid=file_uuid,
        )
        line = (json.dumps(rec.model_dump(mode="json", exclude_none=True),
                           ensure_ascii=False) + "\n").encode("utf-8")
        digest.update(line)                                # checksum the EXACT bytes
        lines.append(line)
    # write_bytes, not write_text: text mode would translate newlines on Windows and the
    # checksum would no longer match the published file.
    staged_path.write_bytes(b"".join(lines))

    # Set 'binary' only when every emitted sample score is strictly {0, 1} for a
    # binary metric (ready for binary IRT); otherwise set 'continuous'.
    item_score_type = (
        ItemScoreType.binary
        if lines and all(item.score in (0.0, 1.0) for item in items)
        else ItemScoreType.continuous
    )
    log.detailed_evaluation_results = DetailedEvaluationResults(
        format=Format.jsonl,
        # Canonical flat/objects path: flat/objects/<aa>/<bb>/<uuid>_items.jsonl.
        # publish_evaluation_logs appends .zst and updates checksum when compressing.
        file_path=repo_path,
        item_score_type=item_score_type,
        hash_algorithm=HashAlgorithm.sha256,               # REQUIRED on v0.4.0+
        checksum=digest.hexdigest(), total_rows=len(lines))  # total_rows = real line count


def export_with_instances(log, developer, model_name, items, out_root, staged_root,
                          collection=COLLECTION):
    """Mint the uuid, stage the sidecar, then let the publisher write both files.

    `out_root` is a `.../data` directory (companions are written alongside it under
    `out_root.parent/flat/objects/`). The publisher re-validates the log, re-reads
    and re-checksums the staged items, compresses to `.jsonl.zst`, verifies every
    row's `run_uuid` and `model_id`, refuses to overwrite an existing file, and
    rolls back anything it created on failure.
    """
    file_uuid = str(uuid.uuid4())                          # WE own it; publisher demands UUIDv4
    stage_instances(log, developer, items, staged_root, file_uuid, collection)
    return publish_evaluation_logs([log], out_root, [file_uuid],
                                   staged_output_dir=staged_root,
                                   # pass the override so the collection is YOUR choice and
                                   # not whatever evaluation_results[0].source_data happens
                                   # to be named (fields.md §collection):
                                   collection_override=collection)
