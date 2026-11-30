#!/usr/bin/env bash
# Regenerate the Pydantic types from the JSON schemas.
#
# Run from the repository root:
#   scripts/regenerate_types.sh
# The generator and formatter are pinned in .github/ci-types so the output is
# the same on every machine.
set -euo pipefail

project=(--project .github/ci-types)
types=(
    every_eval_ever/eval_types.py
    every_eval_ever/instance_level_types.py
    every_eval_ever/trajectory_types.py
)

generate() {
    uv run "${project[@]}" datamodel-codegen \
        --input "every_eval_ever/schemas/$1" \
        --output "every_eval_ever/$2" \
        --class-name "$3" \
        --output-model-type pydantic_v2.BaseModel \
        --input-file-type jsonschema \
        --disable-timestamp \
        --formatters ruff-format ruff-check
}

generate eval.schema.json eval_types.py EvaluationLog
generate instance_level_eval.schema.json instance_level_types.py InstanceLevelEvaluationLog
generate trajectory.schema.json trajectory_types.py TrajectoryLog
uv run "${project[@]}" python -m every_eval_ever.post_codegen
uv run "${project[@]}" ruff check --fix "${types[@]}"
uv run "${project[@]}" ruff format "${types[@]}"
