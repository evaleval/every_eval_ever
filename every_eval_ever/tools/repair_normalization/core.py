"""Plan the one-time normalization repair of published datastore records.

Input is a local mirror of ``data/<collection>/...`` for the collections being
repaired. Each aggregate is passed through its collection's fixer
(``every_eval_ever.adapters.<name>.repair.fix_record``); the result decides
one of four outcomes:

``unchanged``  the fixer returned the record as it was.
``rewrite``    the record changed. It is written under a **fresh** UUID, at the
               path its corrected ``model_info`` addresses, and the old file is
               deleted in the same commit. A new UUID because the flat view
               treats a UUID as immutable: reusing one with new content is
               excluded there as a conflict.
``delete``     the fixer returned ``None`` (an unattributable row, a sentinel-
               only record), or the record is a duplicate of another one.
``failed``     the fixer raised :class:`Unrepairable`, or the corrected record
               does not pass the packaged validator. The original is left in
               place and reported.

Sample and trace sidecars move with their aggregate.
"""

from __future__ import annotations

import copy
import importlib
import json
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Optional

from every_eval_ever.helpers.io import datastore_repo_file_path
from every_eval_ever.schema import get_schema_version
from every_eval_ever.validator.check_duplicate_entries import normalized_hash

#: Collection -> adapter package whose ``repair.fix_record`` repairs it.
COLLECTION_REPAIRS: Dict[str, str] = {
    'artificial-analysis-llms': 'artificial_analysis',
    'llm-stats': 'llm_stats',
    'vals-ai': 'vals_ai',
    'epoch-ai-benchmarking': 'epoch_ai',
    'hle': 'hle',
    'livebench': 'livebench',
    'paperswithcode': 'paperswithcode',
    'openeval': 'openeval',
    'wild': 'wild',
    'exgentic': 'exgentic',
    'hal': 'hal',
    'lexam': 'lexam',
    'lm-harmony': 'lm_harmony',
    'arc-agi': 'arc_agi',
    'tau-bench': 'tau_bench',
    'mmlu-pro': 'mmlu_pro',
    'multi-swe-bench-leaderboard': 'multi_swe_bench',
    'swe-bench-verified-leaderboard': 'swe_bench_verified',
    'swe-polybench-leaderboard': 'swe_polybench',
    'terminal-bench-2.0': 'terminal_bench',
    'terminal-bench-2.1': 'terminal_bench',
    'bfcl': 'bfcl',
    'global-mmlu-lite': 'global_mmlu_lite',
    'cocoabench': 'cocoabench',
    'apex-agents': 'mercor_eval',
    'apex-v1': 'mercor_eval',
    'aixamine_hallucination': 'aixamine',
    'aixamine_code_security': 'aixamine',
    'aixamine_model_data_privacy': 'aixamine',
    'aixamine_over_refusal': 'aixamine',
    'aixamine_safety_alignment': 'aixamine',
    'helm_classic': 'helm',
    'helm_capabilities': 'helm',
    'helm_safety': 'helm',
    'helm_instruct': 'helm',
    'helm_lite': 'helm',
    'helm_mmlu': 'helm',
    'hfopenllm_v2': 'hfopenllm_v2',
    'mt-bench': 'mt_bench',
    'open-medical-llm-leaderboard': 'open_medical_llm',
    'reward-bench': 'rewardbench',
    'reward-bench-2': 'rewardbench',
    'vectara-hallucination-leaderboard': 'vectara_hallucination_leaderboard',
    'livecodebenchpro': 'livecodebenchpro',
    'sciarena': 'sciarena',
    'alpaca_eval_v1': 'alpaca_eval',
    'alpaca_eval_v2': 'alpaca_eval',
}

LEGACY_SCHEMA_VERSIONS = {'0.1.0', '0.2.0', '0.2.1', '0.2.2', '0.2.3'}

#: Provenance the cron stamps on every record: not part of what a record says.
CRON_STAMP_KEYS = {
    'type_of_addition',
    'cron_run_date',
    'cron_adapter',
    'cron_run_url',
    'cron_unknown_inferred_fields',
}

SIDECAR_SUFFIXES = ('_samples.jsonl', '_traces.jsonl')


class Unrepairable(Exception):
    """A record the fixer cannot correct from what the record itself says."""


Fixer = Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]


def load_fixer(collection: str) -> Fixer:
    package = COLLECTION_REPAIRS[collection]
    module = importlib.import_module(f'every_eval_ever.adapters.{package}.repair')
    return module.fix_record


def upgrade_legacy(record: Dict[str, Any]) -> Dict[str, Any]:
    """Bring a pre-0.3.0 record to the packaged schema without inventing values.

    The two deployment axes the 0.3.0 schema requires are written ``unknown``
    (the schema default); a top-level ``source_data`` moves onto each result
    that lacks one; ``inference_platform: unknown`` is dropped.
    """
    if record.get('schema_version') not in LEGACY_SCHEMA_VERSIONS:
        return record
    out = copy.deepcopy(record)
    out['schema_version'] = get_schema_version()
    model_info = out.setdefault('model_info', {})
    details = model_info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        model_info['additional_details'] = details
    details.setdefault('deployment_type', 'unknown')
    details.setdefault('model_availability', 'unknown')
    if model_info.get('inference_platform') == 'unknown':
        model_info.pop('inference_platform')
    top_source = out.pop('source_data', None)
    if isinstance(top_source, dict):
        for result in out.get('evaluation_results') or []:
            result.setdefault('source_data', copy.deepcopy(top_source))
    return out


def content_key(record: Dict[str, Any]) -> str:
    """What a record says, ignoring its ids, timestamps, sidecar path and cron stamp."""
    payload = copy.deepcopy(record)
    source_metadata = payload.get('source_metadata') or {}
    details = source_metadata.get('additional_details')
    if isinstance(details, dict):
        for key in CRON_STAMP_KEYS:
            details.pop(key, None)
        if not details:
            source_metadata.pop('additional_details')
    detailed = payload.get('detailed_evaluation_results')
    if isinstance(detailed, dict):
        detailed.pop('file_path', None)
    for result in payload.get('evaluation_results') or []:
        if isinstance(result, dict):
            result.pop('evaluation_result_id', None)
    return normalized_hash(payload)


def _timestamp(record: Dict[str, Any]) -> float:
    try:
        return float(record.get('retrieved_timestamp') or 0)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class RecordAction:
    collection: str
    old_path: str
    action: str  # unchanged | rewrite | delete | failed
    reason: str = ''
    new_path: Optional[str] = None
    record: Optional[Dict[str, Any]] = None
    sidecars: Dict[str, str] = field(default_factory=dict)  # old -> new
    delete_sidecars: List[str] = field(default_factory=list)

    def summary(self) -> Dict[str, Any]:
        return {
            'collection': self.collection,
            'action': self.action,
            'old_path': self.old_path,
            'new_path': self.new_path,
            'reason': self.reason,
            'sidecars': self.sidecars,
            'delete_sidecars': self.delete_sidecars,
        }


def _aggregate_paths(data_root: Path, collection: str) -> Iterable[Path]:
    base = data_root / collection
    if not base.is_dir():
        return []
    return sorted(
        path
        for path in base.glob('*/*/*.json')
        if not path.name.endswith(SIDECAR_SUFFIXES)
    )


def _repo_path(data_root: Path, path: Path) -> str:
    return str(PurePosixPath('data', *path.relative_to(data_root).parts))


def plan_collection(
    data_root: Path, collection: str, fixer: Optional[Fixer] = None
) -> List[RecordAction]:
    """Decide what happens to every aggregate of one collection under *data_root*."""
    fixer = fixer or load_fixer(collection)
    actions: List[RecordAction] = []
    for path in _aggregate_paths(data_root, collection):
        old_repo = _repo_path(data_root, path)
        try:
            original = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            actions.append(RecordAction(collection, old_repo, 'failed', f'unreadable: {exc}'))
            continue
        try:
            fixed = fixer(upgrade_legacy(original))
        except Unrepairable as exc:
            actions.append(RecordAction(collection, old_repo, 'failed', str(exc)))
            continue
        if fixed is None:
            actions.append(
                RecordAction(collection, old_repo, 'delete', 'fixer: not attributable')
            )
            continue
        if fixed == original:
            actions.append(RecordAction(collection, old_repo, 'unchanged', record=original))
            continue
        actions.append(RecordAction(collection, old_repo, 'rewrite', 'fixer', record=fixed))

    _dedupe(actions)
    for action in actions:
        if action.action == 'rewrite':
            _address(action, data_root)
        elif action.action == 'delete':
            action.delete_sidecars = _existing_sidecars(action.old_path, data_root)
    return actions


def _existing_sidecars(aggregate_path: str, data_root: Path) -> List[str]:
    path = PurePosixPath(aggregate_path)
    return [
        str(path.parent / f'{path.stem}{suffix}')
        for suffix in SIDECAR_SUFFIXES
        if (data_root.parent / path.parent / f'{path.stem}{suffix}').exists()
    ]


def _dedupe(actions: List[RecordAction]) -> None:
    """Keep the earliest of records that say the same thing about the same model."""
    groups: Dict[tuple, List[RecordAction]] = {}
    for action in actions:
        if action.action not in ('unchanged', 'rewrite') or action.record is None:
            continue
        info = action.record.get('model_info') or {}
        key = (str(info.get('id')), content_key(action.record))
        groups.setdefault(key, []).append(action)
    for members in groups.values():
        if len(members) < 2:
            continue
        # Prefer a record that needs no rewrite, then the earliest retrieval.
        members.sort(
            key=lambda a: (a.action != 'unchanged', _timestamp(a.record), a.old_path)
        )
        keeper = members[0]
        for duplicate in members[1:]:
            duplicate.action = 'delete'
            duplicate.reason = f'duplicate of {keeper.old_path}'
            duplicate.record = None


def _address(action: RecordAction, data_root: Path) -> None:
    """Give a rewritten record its new UUID path and carry its sidecars along."""
    record = action.record
    assert record is not None
    info = record.get('model_info') or {}
    new_uuid = str(uuid.uuid4())
    try:
        action.new_path = datastore_repo_file_path(
            action.collection, info.get('id'), info.get('developer'), f'{new_uuid}.json'
        )
    except ValueError as exc:
        action.action, action.reason, action.record = 'failed', str(exc), None
        return
    old_uuid = PurePosixPath(action.old_path).stem
    old_dir = PurePosixPath(action.old_path).parent
    new_dir = PurePosixPath(action.new_path).parent
    for old_sidecar in _existing_sidecars(action.old_path, data_root):
        suffix = old_sidecar[len(str(old_dir / old_uuid)) :]
        action.sidecars[old_sidecar] = str(new_dir / f'{new_uuid}{suffix}')
    detailed = record.get('detailed_evaluation_results')
    if isinstance(detailed, dict) and detailed.get('file_path') in action.sidecars:
        detailed['file_path'] = action.sidecars[detailed['file_path']]


def stage(actions: List[RecordAction], data_root: Path, staging: Path) -> None:
    """Write every rewritten record and its moved sidecars under *staging*/data."""
    if staging.exists():
        shutil.rmtree(staging)
    for action in actions:
        if action.action != 'rewrite' or action.new_path is None:
            continue
        target = staging / action.new_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(action.record, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        for old, new in action.sidecars.items():
            shutil.copyfile(data_root.parent / old, staging / new)


def apply_validation(actions: List[RecordAction], staging: Path) -> None:
    """Fail every staged record the packaged validator rejects or warns about."""
    if not any(a.action == 'rewrite' for a in actions):
        return
    from every_eval_ever.cron.runner import _run_cli

    pattern = str(staging.resolve() / 'data' / '*' / '*' / '*' / '*.json*')
    _, stdout, _ = _run_cli(['validate', '--format', 'json', pattern])
    reports = json.loads(stdout)
    problems: Dict[str, List[str]] = {}
    for report in reports:
        messages = [f'{e["loc"]}: {e["msg"]}' for e in report['errors']]
        messages += [f'warning: {w["loc"]}: {w["msg"]}' for w in report['warnings']]
        if messages:
            name = PurePosixPath(str(report['file']).replace('\\', '/')).name
            problems[name.split('_')[0].removesuffix('.json')] = messages
    for action in actions:
        if action.action != 'rewrite' or action.new_path is None:
            continue
        stem = PurePosixPath(action.new_path).stem
        if stem in problems:
            action.action = 'failed'
            action.reason = 'validation: ' + '; '.join(problems[stem][:5])
            action.record = None
            (staging / action.new_path).unlink(missing_ok=True)
            for new in action.sidecars.values():
                (staging / new).unlink(missing_ok=True)


def plan(
    data_root: Path, collections: Iterable[str], staging: Path
) -> List[RecordAction]:
    """Plan, stage and validate the repair of *collections* under *data_root*."""
    actions: List[RecordAction] = []
    for collection in collections:
        actions.extend(plan_collection(data_root, collection))
    stage(actions, data_root, staging)
    apply_validation(actions, staging)
    return actions


def summarize(actions: List[RecordAction]) -> Dict[str, Dict[str, int]]:
    counts: Dict[str, Dict[str, int]] = {}
    for action in actions:
        per = counts.setdefault(action.collection, {})
        per[action.action] = per.get(action.action, 0) + 1
    return counts
