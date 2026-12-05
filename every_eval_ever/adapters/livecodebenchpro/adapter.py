"""Migrate legacy Live Code Bench Pro data to the current EEE schema.

Moves top-level source_data URLs into per-evaluation_result source_data fields
using SourceDataUrl, matches each URL to its evaluation by difficulty, and
backfills metadata required by the current validation rules.

Usage:
    uv run python -m every_eval_ever.adapters.livecodebenchpro.adapter
"""

import json
import re
from pathlib import Path

from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers.developer import developer_for, get_developer
from every_eval_ever.helpers.eval_card_registry import hf_namespace_of
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.validation_core import (
    check_model_deployment,
    check_score_metadata,
)

BASE_URL = 'https://webhook.cp-bench.orzzh.com/leaderboard/llm/difficulty'
DATA_DIR = Path(__file__).resolve().parents[3] / 'data' / 'livecodebenchpro'
TARGET_SCHEMA_VERSION = get_schema_version()
LEGACY_SCHEMA_VERSIONS = {
    '0.1.0',
    '0.2.0',
    '0.2.1',
    '0.2.2',
    '0.2.3',
}

# Map evaluation_name -> difficulty for URL matching
DIFFICULTY_FOR_EVAL = {
    'Hard Problems': 'hard',
    'Medium Problems': 'medium',
    'Easy Problems': 'easy',
}

#: Difficulty -> the eval-card-registry benchmark id for that split.
BENCHMARK_FOR_DIFFICULTY = {
    'hard': 'livecodebench-pro-hard',
    'medium': 'livecodebench-pro-medium',
    'easy': 'livecodebench-pro-easy',
}

#: Prefixes that name the inference platform a model was served on, not its
#: developer: the developer then comes from the model name.
PLATFORM_PREFIXES = {'aliyun'}

#: A Volcano Engine (Ark) endpoint handle, which names a deployment, not a model.
_ENDPOINT_HANDLE = re.compile(r'^ep-\d{14}-[a-z0-9]+$')


def model_identity(model_info: dict) -> tuple[str, str, dict[str, str]] | None:
    """Return ``(model_info.id, developer, details)``, or None when unattributable.

    The developer is the registry's canonical org for the record's developer
    label. The id prefix is kept when it is that org or the HuggingFace
    namespace the registry records for it, and becomes the org otherwise. A
    platform prefix (``aliyun/``) moves to ``inference_platform`` and the
    developer comes from the model name.
    """
    prefix, _, name = (model_info.get('id') or '').rpartition('/')
    if not name or _ENDPOINT_HANDLE.match(name):
        return None
    details: dict[str, str] = {}
    label = model_info.get('developer') or prefix
    if prefix in PLATFORM_PREFIXES:
        details['inference_platform'] = prefix
        label = get_developer(name)
        if label == 'unknown':
            return None
    developer = developer_for(label)
    if not developer:
        return None
    namespace = hf_namespace_of(developer) or ''
    if prefix.lower() not in (developer.lower(), namespace.lower()):
        prefix = developer
    return f'{prefix}/{name}', developer, details


def evaluation_name_for(raw_name: str) -> str:
    """The registry benchmark id for a difficulty split, else the name as stored."""
    difficulty = DIFFICULTY_FOR_EVAL.get(raw_name)
    return BENCHMARK_FOR_DIFFICULTY.get(difficulty, raw_name)


def make_source_data(difficulty: str) -> dict:
    """Build a SourceDataUrl dict for a given difficulty."""
    return {
        'dataset_name': f'{difficulty.capitalize()} Problems',
        'source_type': 'url',
        'url': [f'{BASE_URL}?difficulty={difficulty}&benchmark_mode=live'],
    }


def migrate_file(filepath: Path) -> bool:
    """Migrate one legacy JSON file to the current packaged schema."""
    with open(filepath, 'r') as f:
        data = json.load(f)

    source_version = data.get('schema_version')
    if source_version == TARGET_SCHEMA_VERSION:
        print(f'Skipping (already {TARGET_SCHEMA_VERSION}): {filepath}')
        return False
    if source_version not in LEGACY_SCHEMA_VERSIONS:
        raise ValueError(
            f'{filepath}: expected a legacy schema version, got '
            f'{source_version!r}'
        )

    # Remove top-level source_data
    data.pop('source_data', None)

    scores = [
        result.get('score_details', {}).get('score')
        for result in data.get('evaluation_results', [])
    ]
    max_score = (
        100.0
        if any(
            isinstance(score, (int, float))
            and not isinstance(score, bool)
            and score > 1
            for score in scores
        )
        else 1.0
    )

    # Add source_data to each evaluation_result
    for result in data['evaluation_results']:
        eval_name = result.get('evaluation_name')
        if not eval_name:
            raise ValueError(
                f'{filepath}: evaluation_result missing evaluation_name'
            )

        difficulty = DIFFICULTY_FOR_EVAL.get(eval_name)
        if not difficulty:
            raise ValueError(
                f"{filepath}: unknown evaluation_name '{eval_name}'"
            )

        result.setdefault('source_data', make_source_data(difficulty))
        metric_config = result.setdefault('metric_config', {})
        if evaluation_name_for(eval_name) != eval_name:
            metric_config.setdefault('additional_details', {}).setdefault(
                'raw_evaluation_name', eval_name
            )
            result['evaluation_name'] = evaluation_name_for(eval_name)
        metric_config.setdefault('lower_is_better', False)
        metric_config.setdefault('score_type', 'continuous')
        if metric_config.get('score_type') == 'continuous':
            metric_config.setdefault('min_score', 0.0)
            metric_config.setdefault('max_score', max_score)

    model_info = data.get('model_info', {})
    identity = model_identity(model_info)
    if identity is None:
        raise ValueError(
            f'{filepath}: {model_info.get("id")!r} names no attributable model'
        )
    model_id, developer, platform = identity
    model_details = model_info.setdefault('additional_details', {})
    if model_id != model_info.get('id'):
        model_details.setdefault('raw_model_id', model_info.get('id'))
    model_info['id'] = model_id
    model_info['developer'] = developer
    model_info.update(platform)
    model_details.setdefault('deployment_type', 'unknown')
    model_details.setdefault('model_availability', 'unknown')

    data['schema_version'] = TARGET_SCHEMA_VERSION

    EvaluationLog.model_validate(data)
    rule_errors = check_score_metadata(data) + check_model_deployment(data)
    if rule_errors:
        raise ValueError(
            f'{filepath}: migrated data violates current rules: {rule_errors}'
        )

    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write('\n')
    return True


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f'Data directory not found: {DATA_DIR}')

    files = list(DATA_DIR.rglob('*.json'))
    if not files:
        raise FileNotFoundError(f'No JSON files found in {DATA_DIR}')

    print(
        f'Migrating {len(files)} files in {DATA_DIR} '
        f'to schema {TARGET_SCHEMA_VERSION}...'
    )

    migrated = 0
    for filepath in files:
        if migrate_file(filepath):
            migrated += 1
            print(f'Migrated: {filepath}')

    print(f'\nDone! Migrated {migrated} files to {TARGET_SCHEMA_VERSION}.')


if __name__ == '__main__':
    main()
