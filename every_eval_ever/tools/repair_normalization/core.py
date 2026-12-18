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
import hashlib
import importlib
import json
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Dict, Iterable, List, Optional

from every_eval_ever.helpers.io import datastore_repo_file_path
from every_eval_ever.schema import get_schema_version
from every_eval_ever.tools.migrate_v040 import MigrationError, migrate_aggregate
from every_eval_ever.validator.check_duplicate_entries import normalized_hash
from every_eval_ever.validator.legacy_schemas import is_legacy_aggregate_version

#: Collection -> module whose ``fix_record`` repairs it.
COLLECTION_REPAIRS: Dict[str, str] = {
    'artificial-analysis-llms': 'every_eval_ever.adapters.artificial_analysis.repair',
    'llm-stats': 'every_eval_ever.adapters.llm_stats.repair',
    'vals-ai': 'every_eval_ever.adapters.vals_ai.repair',
    'epoch-ai-benchmarking': 'every_eval_ever.adapters.epoch_ai.repair',
    'hle': 'every_eval_ever.adapters.hle.repair',
    'livebench': 'every_eval_ever.adapters.livebench.repair',
    'paperswithcode': 'every_eval_ever.adapters.paperswithcode.repair',
    'openeval': 'every_eval_ever.adapters.openeval.repair',
    'wild': 'every_eval_ever.adapters.wild.repair',
    'exgentic': 'every_eval_ever.adapters.exgentic.repair',
    'hal-assistantbench': 'every_eval_ever.adapters.hal.repair',
    'hal-corebench-hard': 'every_eval_ever.adapters.hal.repair',
    'hal-gaia': 'every_eval_ever.adapters.hal.repair',
    'hal-online-mind2web': 'every_eval_ever.adapters.hal.repair',
    'hal-scicode': 'every_eval_ever.adapters.hal.repair',
    'hal-scienceagentbench': 'every_eval_ever.adapters.hal.repair',
    'hal-swebench-verified-mini': 'every_eval_ever.adapters.hal.repair',
    'hal-taubench-airline': 'every_eval_ever.adapters.hal.repair',
    'hal-usaco': 'every_eval_ever.adapters.hal.repair',
    'lexam': 'every_eval_ever.adapters.lexam.repair',
    'lm-harmony': 'every_eval_ever.adapters.lm_harmony.repair',
    'arc-agi': 'every_eval_ever.adapters.arc_agi.repair',
    'tau-bench': 'every_eval_ever.adapters.tau_bench.repair',
    'mmlu-pro': 'every_eval_ever.adapters.mmlu_pro.repair',
    'multi-swe-bench-leaderboard': 'every_eval_ever.adapters.multi_swe_bench.repair',
    'swe-bench-verified-leaderboard': 'every_eval_ever.adapters.swe_bench_verified.repair',
    'swe-polybench-leaderboard': 'every_eval_ever.adapters.swe_polybench.repair',
    'terminal-bench-2.0': 'every_eval_ever.adapters.terminal_bench.repair',
    'terminal-bench-2.1': 'every_eval_ever.adapters.terminal_bench.repair',
    'terminal-bench-3.0': 'every_eval_ever.adapters.terminal_bench.repair',
    'terminal-bench-4.0': 'every_eval_ever.adapters.terminal_bench.repair',
    'bfcl': 'every_eval_ever.adapters.bfcl.repair',
    'global-mmlu-lite': 'every_eval_ever.adapters.global_mmlu_lite.repair',
    'cocoabench': 'every_eval_ever.adapters.cocoabench.repair',
    'apex-agents': 'every_eval_ever.adapters.mercor_eval.repair',
    'apex-v1': 'every_eval_ever.adapters.mercor_eval.repair',
    'aixamine_adversarial_robustness': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_code_security': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_cybersecurity_knowledge': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_fairness_bias': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_hallucination': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_jailbreak': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_model_data_privacy': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_ood_robustness': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_over_refusal': 'every_eval_ever.adapters.aixamine.repair',
    'aixamine_safety_alignment': 'every_eval_ever.adapters.aixamine.repair',
    'helm_air_bench': 'every_eval_ever.adapters.helm.repair',
    'helm_capabilities': 'every_eval_ever.adapters.helm.repair',
    'helm_classic': 'every_eval_ever.adapters.helm.repair',
    'helm_instruct': 'every_eval_ever.adapters.helm.repair',
    'helm_lite': 'every_eval_ever.adapters.helm.repair',
    'helm_mmlu': 'every_eval_ever.adapters.helm.repair',
    'helm_safety': 'every_eval_ever.adapters.helm.repair',
    'hfopenllm_v2': 'every_eval_ever.adapters.hfopenllm_v2.repair',
    'mt-bench': 'every_eval_ever.adapters.mt_bench.repair',
    'open-medical-llm': 'every_eval_ever.adapters.open_medical_llm.repair',
    'reward-bench': 'every_eval_ever.adapters.rewardbench.repair',
    'reward-bench-2': 'every_eval_ever.adapters.rewardbench.repair',
    'vectara-hallucination-leaderboard': 'every_eval_ever.adapters.vectara_hallucination_leaderboard.repair',
    'livecodebenchpro': 'every_eval_ever.adapters.livecodebenchpro.repair',
    'sciarena': 'every_eval_ever.adapters.sciarena.repair',
    'alpaca_eval_v1': 'every_eval_ever.converters.alpaca_eval.repair',
    'alpaca_eval_v2': 'every_eval_ever.converters.alpaca_eval.repair',
}

LEGACY_SCHEMA_VERSIONS = {'0.1.0', '0.2.0', '0.2.1', '0.2.2', '0.2.3'}

#: The record shape the fixers read and write. A rewrite keeps its stored
#: version (the validator checks 0.3.0 records against the archived schema);
#: tools.migrate_v040 moves the datastore to the bundled version separately.
FIXER_SCHEMA_VERSION = '0.3.0'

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


class LeaveInPlace(Exception):
    """A record deliberately kept as it is and flagged for a maintainer.

    Unlike :class:`Unrepairable` this is an expected outcome (a decision the
    fixer refuses to make, such as deleting a row that may be legitimate), so
    it does not fail the run.
    """


Fixer = Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]
#: Returns a copy of a record without provenance that changes on every
#: republication of the same results (for example a source commit).
DedupeView = Callable[[Dict[str, Any]], Dict[str, Any]]


def load_fixer(collection: str) -> Fixer:
    return importlib.import_module(COLLECTION_REPAIRS[collection]).fix_record


def load_dedupe_view(collection: str) -> Optional[DedupeView]:
    """The repair module's optional ``dedupe_view``, or None."""
    module = importlib.import_module(COLLECTION_REPAIRS[collection])
    return getattr(module, 'dedupe_view', None)


def upgrade_legacy(record: Dict[str, Any]) -> Dict[str, Any]:
    """Bring a pre-0.3.0 record to schema 0.3.0 without inventing values.

    The two deployment axes the 0.3.0 schema requires are written ``unknown``
    (the schema default); a top-level ``source_data`` moves onto each result
    that lacks one; ``inference_platform: unknown`` is dropped.
    """
    if record.get('schema_version') not in LEGACY_SCHEMA_VERSIONS:
        return record
    out = copy.deepcopy(record)
    out['schema_version'] = FIXER_SCHEMA_VERSION
    model_info = out.setdefault('model_info', {})
    _stamp_deployment_axes(model_info)
    if model_info.get('inference_platform') == 'unknown':
        model_info.pop('inference_platform')
    for result in out.get('evaluation_results') or []:
        scoring = ((result or {}).get('metric_config') or {}).get('llm_scoring')
        for judge in (scoring or {}).get('judges') or []:
            if isinstance(judge, dict) and isinstance(
                judge.get('model_info'), dict
            ):
                _stamp_deployment_axes(judge['model_info'])
    top_source = out.pop('source_data', None)
    if isinstance(top_source, dict):
        for result in out.get('evaluation_results') or []:
            result.setdefault('source_data', copy.deepcopy(top_source))
    return out


def _stamp_deployment_axes(model_info: Dict[str, Any]) -> None:
    details = model_info.get('additional_details')
    if not isinstance(details, dict):
        details = {}
        model_info['additional_details'] = details
    details.setdefault('deployment_type', 'unknown')
    details.setdefault('model_availability', 'unknown')


def _in_stored_shape(
    record: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Re-encode fixer output for a record already at the bundled version."""
    if (
        record is None
        or record.get('schema_version') == FIXER_SCHEMA_VERSION
        or record.get('schema_version') != get_schema_version()
    ):
        return record
    return migrate_aggregate(record)


def _comparable(record: Dict[str, Any]) -> Dict[str, Any]:
    """*record* in the bundled shape, so copies stored at two versions compare."""
    try:
        payload = migrate_aggregate(record)
    except MigrationError:
        payload = copy.deepcopy(record)
    payload.pop('schema_version', None)
    return payload


def content_key(record: Dict[str, Any]) -> str:
    """What a record says, ignoring its ids, timestamps, sidecar path and cron stamp.

    Records stored at different schema versions are compared in the bundled
    shape.
    """
    payload = _comparable(record)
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
    action: str  # unchanged | rewrite | delete | flagged | failed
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
    data_root: Path,
    collection: str,
    fixer: Optional[Fixer] = None,
    dedupe_view: Optional[DedupeView] = None,
) -> List[RecordAction]:
    """Decide what happens to every aggregate of one collection under *data_root*.

    Without *fixer*, the collection's repair module supplies ``fix_record``
    and, when it defines one, ``dedupe_view``.
    """
    if fixer is None:
        fixer = load_fixer(collection)
        dedupe_view = dedupe_view or load_dedupe_view(collection)
    actions: List[RecordAction] = []
    for path in _aggregate_paths(data_root, collection):
        old_repo = _repo_path(data_root, path)
        try:
            original = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            actions.append(
                RecordAction(
                    collection, old_repo, 'failed', f'unreadable: {exc}'
                )
            )
            continue
        try:
            _guard_supported_repair_record(original, old_repo, data_root)
            fixed = _in_stored_shape(fixer(upgrade_legacy(original)))
        except LeaveInPlace as exc:
            actions.append(
                RecordAction(collection, old_repo, 'flagged', str(exc))
            )
            continue
        except Unrepairable as exc:
            actions.append(
                RecordAction(collection, old_repo, 'failed', str(exc))
            )
            continue
        if fixed is None:
            actions.append(
                RecordAction(
                    collection, old_repo, 'delete', 'fixer: not attributable'
                )
            )
            continue
        if fixed == original:
            actions.append(
                RecordAction(collection, old_repo, 'unchanged', record=original)
            )
            continue
        actions.append(
            RecordAction(collection, old_repo, 'rewrite', 'fixer', record=fixed)
        )

    _dedupe(actions, dedupe_view)
    for action in actions:
        if action.action == 'rewrite':
            _address(action, data_root)
        elif action.action == 'delete':
            action.delete_sidecars = _existing_sidecars(
                action.old_path, data_root
            )
    return actions


def _guard_supported_repair_record(
    record: dict[str, Any], aggregate_path: str, data_root: Path
) -> None:
    """Refuse to rewrite 0.4.0+ or flat-companion records in this one-time legacy tool."""
    version = record.get('schema_version')
    if (
        isinstance(version, str)
        and version == get_schema_version()
        and not is_legacy_aggregate_version(version)
    ):
        for ref_key in ('detailed_evaluation_results', 'detailed_traces'):
            ref = record.get(ref_key)
            if isinstance(ref, dict) and str(ref.get('file_path', '')).startswith(
                'flat/objects/'
            ):
                raise LeaveInPlace(
                    f'flat/objects/ companion ({ref_key}) is immutable in 0.4.0+'
                )
    for ref_key, suffix in (
        ('detailed_evaluation_results', '_samples.jsonl'),
        ('detailed_traces', '_traces.jsonl'),
    ):
        ref = record.get(ref_key)
        if not isinstance(ref, dict):
            continue
        file_path = str(ref.get('file_path', ''))
        if file_path.startswith('flat/objects/'):
            raise LeaveInPlace(
                f'flat/objects/ companion ({ref_key}) cannot be rewritten in place'
            )
        sibling = (
            data_root.parent
            / PurePosixPath(aggregate_path).parent
            / f'{PurePosixPath(aggregate_path).stem}{suffix}'
        )
        if not sibling.exists():
            raise LeaveInPlace(
                f'companion sidecar for {ref_key} is not present locally under data/'
            )


def _existing_sidecars(aggregate_path: str, data_root: Path) -> List[str]:
    path = PurePosixPath(aggregate_path)
    return [
        str(path.parent / f'{path.stem}{suffix}')
        for suffix in SIDECAR_SUFFIXES
        if (data_root.parent / path.parent / f'{path.stem}{suffix}').exists()
    ]


def _dedupe(
    actions: List[RecordAction], dedupe_view: Optional[DedupeView] = None
) -> None:
    """Keep the earliest of records that say the same thing about the same model."""
    groups: Dict[tuple, List[RecordAction]] = {}
    for action in actions:
        if (
            action.action not in ('unchanged', 'rewrite')
            or action.record is None
        ):
            continue
        info = action.record.get('model_info') or {}
        view = dedupe_view(action.record) if dedupe_view else action.record
        key = (str(info.get('id')), content_key(view))
        groups.setdefault(key, []).append(action)
    for members in groups.values():
        if len(members) < 2:
            continue
        # Prefer a record that needs no rewrite, then the earliest retrieval.
        members.sort(
            key=lambda a: (
                a.action != 'unchanged',
                _timestamp(a.record),
                a.old_path,
            )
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
            action.collection,
            info.get('id'),
            info.get('developer'),
            f'{new_uuid}.json',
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
    if isinstance(detailed, dict) and isinstance(
        detailed.get('file_path'), str
    ):
        current = detailed['file_path']
        for old, new in action.sidecars.items():
            if current == old:
                detailed['file_path'] = new
            elif '/' not in current and current == PurePosixPath(old).name:
                # Older records name the sidecar by file name alone; the
                # validator wants the full repository path.
                detailed['file_path'] = new


def stage(actions: List[RecordAction], data_root: Path, staging: Path) -> None:
    """Write every rewritten record and its moved sidecars under *staging*/data.

    A moved sidecar's rows name the record's model, so each row's ``model_id``
    follows the corrected ``model_info.id``, and the aggregate's checksum is
    recomputed over the rewritten file.
    """
    if staging.exists():
        shutil.rmtree(staging)
    for action in actions:
        if action.action != 'rewrite' or action.new_path is None:
            continue
        record = action.record
        assert record is not None
        model_id = (record.get('model_info') or {}).get('id')
        detailed = record.get('detailed_evaluation_results')
        for old, new in action.sidecars.items():
            target = staging / new
            target.parent.mkdir(parents=True, exist_ok=True)
            content = _retarget_rows(
                (data_root.parent / old).read_bytes(), model_id
            )
            target.write_bytes(content)
            if isinstance(detailed, dict) and detailed.get('file_path') in (
                new,
                PurePosixPath(new).name,
            ):
                if detailed.get('checksum') is not None:
                    detailed['checksum'] = hashlib.sha256(content).hexdigest()
        target = staging / action.new_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(record, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )


def _retarget_rows(content: bytes, model_id: Any) -> bytes:
    """Set ``model_id`` on every JSONL row that has one; other bytes are kept."""
    if not isinstance(model_id, str):
        return content
    # Split on newlines only: JSON strings may hold U+2028 and other separators.
    lines = [line + '\n' for line in content.decode('utf-8').split('\n')]
    lines[-1] = lines[-1][:-1]
    out = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            out.append(line)
            continue
        row = json.loads(stripped)
        if (
            isinstance(row, dict)
            and 'model_id' in row
            and row['model_id'] != model_id
        ):
            row['model_id'] = model_id
            line = json.dumps(row, ensure_ascii=False) + '\n'
        out.append(line)
    return ''.join(out).encode('utf-8')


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
        messages += [
            f'warning: {w["loc"]}: {w["msg"]}' for w in report['warnings']
        ]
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
