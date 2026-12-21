"""Validate the eee-dataset-conversion skill's own output against the live validator.

Two frozen artifacts, both re-checked through the CLI (semantic checks only run at a
canonical ``data/<collection>/<developer>/<model>/`` path):

* ``.agents/skills/eee-dataset-conversion/templates/`` — the code the skill tells a
  contributor to copy. The tests below execute it.
* ``tests/data/skill_reference_conversion/`` — one committed conversion produced by
  those templates: an aggregate with its samples and traces files.

Scope: this catches drift in what the templates emit. A new validator rule that the
reference conversion already satisfies leaves it green, so re-derive
``reference/datastore-gate.md`` from ``REGISTERED_CHECKS`` when adding a check.

Regenerate the frozen conversion after a deliberate change:

    uv run python -c "from tests.test_skill_conversion import regenerate_frozen_reference as r; r()"
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import types
import uuid
from pathlib import Path

import pytest

from every_eval_ever.helpers import SCHEMA_VERSION
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import main as validate_main

# --------------------------------------------------------------------------- setup

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / '.agents' / 'skills' / 'eee-dataset-conversion'
TEMPLATE_DIR = SKILL_DIR / 'templates'
FROZEN_DIR = REPO_ROOT / 'tests' / 'data' / 'skill_reference_conversion'

# Pinned so the frozen conversion is byte-reproducible.
FROZEN_UUID = 'f3a1c0de-4b2e-4c1a-9f6d-1b7e5a2c8d40'
FROZEN_EVAL_TS = '1750000000'
FROZEN_RETRIEVED_TS = '1750000001'
SRC_SLUG = 'demo-source'

REGENERATE_CMD = (
    'uv run python -c "from tests.test_skill_conversion import '
    'regenerate_frozen_reference as r; r()"'
)


def _remedy(what_broke: str, *, where: str, regenerate: bool = True) -> str:
    """Build a failure message that names the fix, not just the symptom."""
    lines = [
        f'{what_broke}',
        f'Fix: {where}',
    ]
    if regenerate:
        lines.append(f'Then regenerate the frozen conversion: {REGENERATE_CMD}')
    return '\n'.join(lines)


# ------------------------------------------------------------------ skill templates


def _load_template(name: str) -> types.ModuleType:
    """Import a skill template by path, substituting a real slug for its placeholder.

    The datastore path helpers reject `<src>`, so the substitution is required to run.
    """
    path = TEMPLATE_DIR / name
    if not path.is_file():
        pytest.skip(f'skill template not present: {path}')
    spec = importlib.util.spec_from_file_location(f'_skill_{path.stem}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.SRC == '<src>', _remedy(
        f'{name} no longer uses the `<src>` placeholder this test substitutes.',
        where=f'keep the placeholder in {name}, or update SRC_SLUG wiring here',
        regenerate=False,
    )
    module.SRC = SRC_SLUG
    module.COLLECTION = SRC_SLUG
    return module


# ------------------------------------------------------------------- source fixtures


def _valid_row() -> dict:
    """One convertible source row, in the dict shape the template documents."""
    return {
        'model': 'demo-model',
        'developer': 'demo-org',
        'eval_ts': FROZEN_EVAL_TS,
        'results': [
            {
                'benchmark': 'demo_bench',
                'score': 0.75,
                'dataset_url': 'https://example.invalid/demo_bench',
            }
        ],
    }


def _unconvertible_row() -> dict:
    """A row the template must report as a failure rather than skip."""
    return {'model': 'broken-model'}  # no developer / results


def _sample_item() -> types.SimpleNamespace:
    """One per-item record, shaped as the sidecar template consumes it."""
    return types.SimpleNamespace(
        benchmark='demo_bench',
        sample_id='demo_0001',
        raw='What is 2 + 2?',
        reference=['4'],
        prompt='Q: What is 2 + 2?\nA:',
        output=['The answer is 4.'],
        parsed='4',
        scorer='match',
        score=1.0,
        in_tok=12,
        out_tok=5,
        subject='arithmetic',
        interaction_type='single_turn',
        rollout_id=None,
        answer_step_id=None,
    )


def _agentic_item() -> types.SimpleNamespace:
    """The same item graded on an agent run: its transcript is `_rollout()`."""
    return types.SimpleNamespace(
        **{
            **vars(_sample_item()),
            'interaction_type': 'agentic',
            'rollout_id': '1',
            # The final answer is the last step of the rollout's trace.
            'answer_step_id': 3,
        }
    )


def _rollout() -> types.SimpleNamespace:
    """One rollout of the sample above, shaped as the traces template consumes it."""
    return types.SimpleNamespace(
        benchmark='demo_bench',
        sample_id='demo_0001',
        rollout_id='1',
        score=1.0,
        agent_name='demo-agent',
        agent_version='1.0',
        notes=None,
        messages=[
            {'role': 'user', 'content': 'What is 2 + 2?'},
            {
                'role': 'assistant',
                'content': 'I will use the calculator.',
                'tool_calls': [
                    {
                        'id': 'call_1',
                        'name': 'calculator',
                        'arguments': {'expression': '2 + 2'},
                    }
                ],
            },
            {
                'role': 'tool',
                'content': '4',
                'tool_call_id': ['call_1'],
            },
            {'role': 'assistant', 'content': 'The answer is 4.'},
        ],
    )


# ------------------------------------------------------------------------- the gate


def _assert_gate_clean(paths: list[Path], capsys) -> None:
    """Run the real validator CLI over `paths`; require errors AND warnings empty."""
    exit_code = validate_main([str(path) for path in paths] + ['--format', 'json'])
    reports = json.loads(capsys.readouterr().out)
    # Warnings count as failures here: fix the skill, don't drop the assertion.
    complaints = [
        {'file': report['file'], 'errors': report['errors'], 'warnings': report['warnings']}
        for report in reports
        if not report['valid'] or report['errors'] or report['warnings']
    ]
    assert exit_code == 0 and not complaints, _remedy(
        "The skill's own output no longer passes the merge gate:\n"
        + json.dumps(complaints, indent=2),
        where=(
            'update the rule in .agents/skills/eee-dataset-conversion/reference/'
            'datastore-gate.md and whichever templates/ file emits the field'
        ),
    )


# ----------------------------------------------------------------------------- tests


def test_skill_records_the_current_schema_version():
    """A schema bump must force a re-read of the skill's field claims."""
    skill_text = (SKILL_DIR / 'SKILL.md').read_text(encoding='utf-8')
    recorded = re.search(r'`SCHEMA_VERSION`\s+`([0-9]+\.[0-9]+\.[0-9]+)`', skill_text)
    assert recorded, _remedy(
        'SKILL.md no longer records the schema version it was written against.',
        where='restore the "Written against EEE `SCHEMA_VERSION` `x.y.z`" line',
        regenerate=False,
    )
    assert recorded.group(1) == SCHEMA_VERSION, _remedy(
        f'The skill is written against schema {recorded.group(1)} but the library is '
        f'at {SCHEMA_VERSION}.',
        where=(
            're-verify .agents/skills/eee-dataset-conversion/reference/*.md against '
            'the new schema, then bump the marker in SKILL.md'
        ),
    )


def test_aggregate_template_publishes_gate_clean_records(tmp_path, capsys):
    """The aggregate template alone produces a submittable record."""
    aggregate = _load_template('aggregate_adapter.py')
    out_root = tmp_path / 'data'

    result = aggregate.convert_rows([_valid_row()], out_root, FROZEN_RETRIEVED_TS)
    paths = aggregate.save_evaluation_logs(result.records)

    assert [path.parent for path in paths] == [
        out_root / SRC_SLUG / 'demo-org' / 'demo-model'
    ], _remedy(
        f'The template published to {[str(p) for p in paths]}.',
        where='the collection/developer/model routing in templates/aggregate_adapter.py',
    )
    _assert_gate_clean(paths, capsys)


def test_aggregate_template_accounts_for_unconvertible_rows(tmp_path):
    """A row that cannot be converted is reported and fails the command."""
    aggregate = _load_template('aggregate_adapter.py')
    out_root = tmp_path / 'data'

    result = aggregate.convert_rows(
        [_valid_row(), _unconvertible_row()], out_root, FROZEN_RETRIEVED_TS
    )

    assert (result.total_records, len(result.records), len(result.failures)) == (2, 1, 1), _remedy(
        'The template silently dropped or silently kept an unconvertible row.',
        where=(
            'the SourceRecordFailure branch in templates/aggregate_adapter.py '
            '(see reference/datastore-gate.md §partial conversions)'
        ),
    )

    report_path = aggregate.save_failure_report(
        result, aggregate.default_failure_report_path(out_root / SRC_SLUG)
    )
    assert out_root not in report_path.parents, _remedy(
        f'The failure report landed inside the validated data tree at {report_path}.',
        where='use default_failure_report_path so reports go to adapter_reports/',
    )
    json.loads(report_path.read_text(encoding='utf-8'))  # strict JSON

    with pytest.raises(SourceRecordsError):
        result.raise_if_incomplete()


def _published_tree_files(root: Path) -> list[Path]:
    from every_eval_ever import io as eee_io

    roots = [
        subdir
        for subdir in (root / 'data', root / 'flat' / 'objects')
        if subdir.is_dir()
    ]
    return sorted(eee_io.iter_eee_results(roots))


def test_instance_template_publishes_gate_clean_pair(tmp_path, capsys):
    """Aggregate + items companion publish together, sharing one run_uuid."""
    from every_eval_ever import io as eee_io

    aggregate = _load_template('aggregate_adapter.py')
    sidecar = _load_template('instance_sidecar.py')

    log = aggregate.make_log(_valid_row(), FROZEN_RETRIEVED_TS)
    sidecar.export_with_instances(
        log,
        'demo-org',
        'demo-model',
        [_sample_item()],
        tmp_path / 'data',
        tmp_path / 'staged',
        collection=SRC_SLUG,
    )

    published = _published_tree_files(tmp_path)
    assert sorted(eee_io.is_eee_result(path) for path in published) == [
        'aggregate',
        'samples',
    ], _remedy(
        f'Expected one aggregate + one items sidecar, got {[p.name for p in published]}.',
        where='the staging/publish sequence in templates/instance_sidecar.py',
    )
    _assert_gate_clean(published, capsys)


def test_instance_template_refuses_an_orphan_sample(tmp_path):
    """A sample naming no aggregate result must fail, not emit a dangling FK."""
    aggregate = _load_template('aggregate_adapter.py')
    sidecar = _load_template('instance_sidecar.py')

    log = aggregate.make_log(_valid_row(), FROZEN_RETRIEVED_TS)
    with pytest.raises(ValueError, match='not one of'):
        sidecar.export_with_instances(
            log,
            'demo-org',
            'demo-model',
            [_sample_item(), types.SimpleNamespace(**{**vars(_sample_item()), 'benchmark': 'absent_bench'})],
            tmp_path / 'data',
            tmp_path / 'staged',
            collection=SRC_SLUG,
        )


def test_trace_template_publishes_gate_clean_pair(tmp_path, capsys):
    """Aggregate + traces publish together; no items file is needed."""
    from every_eval_ever import io as eee_io

    aggregate = _load_template('aggregate_adapter.py')
    traces = _load_template('trace_sidecar.py')

    log = aggregate.make_log(_valid_row(), FROZEN_RETRIEVED_TS)
    traces.export_with_traces(
        log,
        'demo-org',
        [_rollout()],
        tmp_path / 'data',
        tmp_path / 'staged',
        collection=SRC_SLUG,
    )

    published = _published_tree_files(tmp_path)
    assert sorted(eee_io.is_eee_result(path) for path in published) == [
        'aggregate',
        'traces',
    ], _remedy(
        f'Expected one aggregate + one traces file, got {[p.name for p in published]}.',
        where='the staging/publish sequence in templates/trace_sidecar.py',
    )
    _assert_gate_clean(published, capsys)


def test_templates_publish_gate_clean_aggregate_samples_and_traces(
    tmp_path, capsys
):
    """All three files publish in one call, sharing one run_uuid."""
    aggregate = _load_template('aggregate_adapter.py')
    sidecar = _load_template('instance_sidecar.py')
    traces = _load_template('trace_sidecar.py')

    file_uuid = str(uuid.uuid4())
    staged = tmp_path / 'staged'
    log = aggregate.make_log(_valid_row(), FROZEN_RETRIEVED_TS)
    sidecar.stage_instances(
        log, 'demo-org', [_agentic_item()], staged, file_uuid, SRC_SLUG
    )
    traces.export_with_traces(
        log,
        'demo-org',
        [_rollout()],
        tmp_path / 'data',
        staged,
        collection=SRC_SLUG,
        file_uuid=file_uuid,
    )

    published = _published_tree_files(tmp_path)
    assert sorted(path.name for path in published) == sorted(
        [
            f'{file_uuid}.json',
            f'{file_uuid}_items.jsonl.zst',
            f'{file_uuid}_traces.jsonl.zst',
        ]
    ), _remedy(
        f'Expected aggregate + items + traces, got {[p.name for p in published]}.',
        where=(
            'stage_instances in templates/instance_sidecar.py and the publish '
            'sequence in templates/trace_sidecar.py'
        ),
    )
    _assert_gate_clean(published, capsys)


def test_trace_template_refuses_an_orphan_rollout(tmp_path):
    """A rollout naming no aggregate result must fail, not emit a dangling FK."""
    aggregate = _load_template('aggregate_adapter.py')
    traces = _load_template('trace_sidecar.py')

    log = aggregate.make_log(_valid_row(), FROZEN_RETRIEVED_TS)
    with pytest.raises(ValueError, match='not one of'):
        traces.export_with_traces(
            log,
            'demo-org',
            [types.SimpleNamespace(**{**vars(_rollout()), 'benchmark': 'absent_bench'})],
            tmp_path / 'data',
            tmp_path / 'staged',
            collection=SRC_SLUG,
        )
    assert not (tmp_path / 'data').exists(), _remedy(
        'A rejected rollout still left published files behind.',
        where='the staging/publish sequence in templates/trace_sidecar.py',
        regenerate=False,
    )


def test_frozen_reference_conversion_still_passes_the_gate(capsys):
    """The committed conversion a contributor would submit, re-checked as-is."""
    files = _frozen_record_files()
    if not files:
        pytest.skip(f'no frozen reference conversion under {FROZEN_DIR}')
    _assert_gate_clean(files, capsys)


def _logical_snapshot(root: Path) -> dict[Path, bytes]:
    """Compare decompressed companion bytes and verify actual stored checksums."""
    import hashlib

    from every_eval_ever import io as eee_io

    snapshot: dict[Path, bytes] = {}
    for path in _frozen_record_files(root):
        rel = path.relative_to(root)
        kind = eee_io.is_eee_result(path)
        if kind == 'aggregate':
            data = json.loads(eee_io.read_eee_text(path))
            for field in ('detailed_evaluation_results', 'detailed_traces'):
                detail = data.get(field)
                if isinstance(detail, dict) and detail.get('file_path'):
                    companion = root / detail['file_path']
                    actual_sha = hashlib.sha256(
                        companion.read_bytes()
                    ).hexdigest()
                    assert detail.get('checksum') == actual_sha, (
                        f'{rel}: {field}.checksum does not match stored bytes'
                    )
                    detail = {**detail, 'checksum': '<verified>'}
                    data[field] = detail
            snapshot[rel] = json.dumps(data, sort_keys=True).encode('utf-8')
        else:
            snapshot[rel] = eee_io.read_eee_bytes(path)
    return snapshot


def test_frozen_reference_conversion_matches_the_templates(tmp_path):
    """The frozen conversion must match the templates' logical output & checksums."""
    if not _frozen_record_files():
        pytest.skip(f'no frozen reference conversion under {FROZEN_DIR}')
    regenerate_frozen_reference(tmp_path / 'regenerated')

    committed = _logical_snapshot(FROZEN_DIR)
    rebuilt = _logical_snapshot(tmp_path / 'regenerated')
    assert committed == rebuilt, _remedy(
        'The templates no longer produce the committed frozen conversion.',
        where=(
            'if the template change was intentional, nothing — just regenerate; '
            'otherwise reconcile templates/ with reference/'
        ),
    )


# ---------------------------------------------------------------------- regeneration

FROZEN_README = f"""Frozen output of the `eee-dataset-conversion` skill templates — the
artifact a contributor following the skill would submit to the EEE_datastore.

Re-validated as-is by tests/test_skill_conversion.py using the CLI semantic checks,
and compared logically (decompressed bytes + verified stored SHA-256 checksums)
against what the templates produce today.

Do not hand-edit. Regenerate with:

    {REGENERATE_CMD}
"""


def _frozen_record_files(root: Path | None = None) -> list[Path]:
    """Every record file in a frozen conversion tree, in a stable order."""
    from every_eval_ever import io as eee_io

    root = FROZEN_DIR if root is None else root
    roots = [
        subdir
        for subdir in (root / 'data', root / 'flat' / 'objects')
        if subdir.is_dir()
    ]
    if not roots:
        return []
    return sorted(eee_io.iter_eee_results(roots))


def regenerate_frozen_reference(dest: Path | None = None) -> list[Path]:
    """Rewrite a frozen conversion tree from the skill's templates."""
    dest = FROZEN_DIR if dest is None else Path(dest)
    aggregate = _load_template('aggregate_adapter.py')
    sidecar = _load_template('instance_sidecar.py')
    traces = _load_template('trace_sidecar.py')

    if dest.exists():
        shutil.rmtree(dest)
    staged = dest / '_staged'

    log = aggregate.make_log(_valid_row(), FROZEN_RETRIEVED_TS)
    sidecar.stage_instances(
        log, 'demo-org', [_agentic_item()], staged, FROZEN_UUID, SRC_SLUG
    )
    paths = traces.export_with_traces(
        log,
        'demo-org',
        [_rollout()],
        dest / 'data',
        staged,
        collection=SRC_SLUG,
        file_uuid=FROZEN_UUID,
    )
    shutil.rmtree(dest / '_staged')
    (dest / 'README.md').write_text(FROZEN_README, encoding='utf-8')
    return paths
