"""Template: `_trajectories.jsonl` sidecar -- one row per ROLLOUT (one attempt at one sample).

Use it when the source kept the agent's transcript (its messages, tool calls and what
each tool returned). A row is an EEE envelope around an ATIF trajectory
(trajectory.schema.json; reference/trajectories.md). Verified against
every_eval_ever/adapters/bountybench, which builds its rows the same way.

The repo's helpers do the writing: `trajectory_from_messages` builds the ATIF object
from the SAME `messages` an agentic samples row carries, and `stage_trajectories`
validates every row, writes the staged file and returns the `detailed_trajectories`
block for the aggregate.
"""
import uuid

from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.helpers import SCHEMA_VERSION
from every_eval_ever.helpers.trajectories import (
    stage_trajectories,
    trajectory_from_messages,
)

SRC = "<src>"
COLLECTION = "<src>"          # same collection as the aggregate adapter


def _row(rollout, log, result_ids):
    name = f"{SRC}.{rollout.benchmark}"
    if name not in result_ids:                             # same orphan-FK rule as the samples file
        raise ValueError(
            f"rollout of sample {rollout.sample_id!r} names {name!r}, which is not one "
            f"of the aggregate's results {sorted(result_ids)}")
    row = {
        "schema_version": SCHEMA_VERSION,                  # the EEE version -- NOT the ATIF version
        "evaluation_id": log.evaluation_id,                # REQUIRED FK: byte-identical to aggregate's
        "model_id": log.model_info.id,                     # REQUIRED == model_info.id
        "evaluation_name": name,                           # optional; set it when a log covers several evals
        "sample_id": rollout.sample_id,                    # REQUIRED; the SAME id the samples row uses
        # The SOURCE's own name for this attempt (an epoch, a trial name, a run timestamp).
        # (sample_id, rollout_id) must be unique in the file; None only when the sample was
        # attempted once.
        "rollout_id": rollout.rollout_id,
        "trajectory": trajectory_from_messages(
            rollout.messages,                              # instance-level Message objects or dicts
            agent_name=rollout.agent_name,                 # the agent/scaffold that ran, NOT the model
            agent_version=rollout.agent_version,           # "unknown" when the source does not state it
            model_name=log.model_info.name,
            # Say so when the transcript is not whole (truncated tool output, dropped
            # images) -- a reader cannot tell from the steps alone.
            notes=rollout.notes),
    }
    # `scores` is THIS rollout's own score, and only when the source scored the rollout
    # itself. Never copy the sample's reduced score (a mean or max over rollouts) here.
    if rollout.score is not None:
        row["scores"] = [{"evaluation_result_id": result_ids[name], "score": rollout.score}]
    return row


def stage_rollouts(log, developer, rollouts, staged_root, file_uuid,
                   collection=COLLECTION):
    """Write `<file_uuid>_trajectories.jsonl` under `staged_root` and link it from `log`.

    `staged_root` is a `.../data` directory. Sets `log.detailed_trajectories`, which stays
    None (and no file is left behind) when there are no rollouts.
    """
    result_ids = {r.evaluation_name: r.evaluation_result_id for r in log.evaluation_results}
    log.detailed_trajectories = stage_trajectories(
        (_row(rollout, log, result_ids) for rollout in rollouts),
        staged_output_dir=staged_root, collection=collection,
        model_id=log.model_info.id, developer=developer, file_uuid=file_uuid)


def export_with_trajectories(log, developer, rollouts, out_root, staged_root,
                             collection=COLLECTION, file_uuid=None):
    """Stage the trajectories file, then let the publisher write it with the aggregate.

    `out_root` and `staged_root` are both `.../data` directories. A trajectories file
    needs no samples file. When the run has both, mint ONE uuid, call the samples
    template's `stage_instances` with it first, and pass the same `file_uuid` here: all
    three files must share the uuid and the folder, and the publisher writes them (or
    none of them) in this one call.
    """
    file_uuid = file_uuid or str(uuid.uuid4())             # WE own it; publisher demands UUIDv4
    stage_rollouts(log, developer, rollouts, staged_root, file_uuid, collection)
    return publish_evaluation_logs([log], out_root, [file_uuid],
                                   staged_output_dir=staged_root,
                                   collection_override=collection)
