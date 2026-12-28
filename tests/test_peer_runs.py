"""Contract tests exercise the production validator in all three file roles."""

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft7Validator

from every_eval_ever.schema import schema_json
from every_eval_ever.validate import validate_file

FIXTURE = Path(__file__).parent / 'data/peer_run'


def rows():
    agg = next(FIXTURE.glob('data/**/*.json'))
    aggregate = json.loads(agg.read_text())
    items, traces = (
        [
            json.loads(line)
            for line in (FIXTURE / aggregate[key]['file_path'])
            .read_text()
            .splitlines()
        ]
        for key in ('detailed_evaluation_results', 'detailed_traces')
    )
    return aggregate, items, traces[0]


def reports(
    tmp_path, data, items, trace, *, selected=('aggregate', 'items', 'traces')
):
    uid = data['run_uuid']
    agg_path = f'data/checks/systems/cross-check-v1/{uid}.json'
    paths = {'aggregate': agg_path}
    contents = {}
    for kind, field, lines in (
        ('items', 'detailed_evaluation_results', items),
        ('traces', 'detailed_traces', [trace]),
    ):
        name = paths[kind] = data[field]['file_path']
        body = ''.join(json.dumps(row) + '\n' for row in lines)
        data[field]['checksum'] = hashlib.sha256(body.encode()).hexdigest()
        data[field]['total_rows'] = len(lines)
        contents[name] = body
    contents[agg_path] = json.dumps(data)
    out = {}
    for role in selected:
        path = paths[role]
        local = tmp_path / path
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(contents[path])
        out[role] = validate_file(
            local,
            repo_path=path,
            available_files=set(contents),
            read_repo_file=contents.__getitem__,
            aggregates_by_run_uuid={uid: [agg_path]},
            run_semantic_checks=True,
        )
    return out


def test_two_model_run_passes_all_three_production_entry_points(tmp_path):
    agg, items, trace = rows()
    for name, row in [
        ('eval', agg),
        ('instance_level_eval', items[0]),
        ('trace', trace),
    ]:
        Draft7Validator(schema_json(name + '.schema.json')).validate(row)
    out = reports(tmp_path, agg, items, trace)
    assert {key: v.errors for key, v in out.items() if not v.valid} == {}
    # This citation is outside the harness and red's step range.
    assert items[0]['answer_attribution'][1]['step_id'] == 3
    assert len(trace['trace']['steps']) == 2


@pytest.mark.parametrize(
    'change,expected',
    [
        ('duplicate-agent', 'duplicate agent_id'),
        ('swapped-model', 'model'),
        ('swapped-step', 'model'),
        ('unknown-model', 'model'),
        ('duplicate-message', 'message id'),
        ('duplicate-seq', 'seq'),
        ('fake-receipt', 'message reference'),
        ('wrong-sender', 'sender'),
        ('invalid-recipient', 'recipient'),
        ('wrong-recipient', 'recipient'),
        ('unknown-channel', 'channel'),
        ('bad-edge', 'edge'),
        ('backwards-reply', 'seq'),
        ('bad-round', 'round'),
        ('unknown-score', 'agent_id'),
        ('unknown-item-agent', 'agent_id'),
        ('wrong-step-owner', 'agent_id'),
        ('wrong-step-range', 'step_id'),
        ('missing-trajectory', 'trajectory'),
        ('first-model-as-team', 'systems/'),
        ('harness-did-inference', 'harness'),
        ('duplicate-score', 'score'),
        ('no-roster', 'participants'),
    ],
)
def test_corruptions_fail_at_the_real_gate(tmp_path, change, expected):
    agg, items, row = rows()
    root = row['trace']
    red, blue = root['subagent_trajectories']
    first = red['steps'][0]['extra']['eee_message']
    second = blue['steps'][1]['extra']['eee_message']
    attr = items[0]['answer_attribution'][1]
    if change == 'duplicate-agent':
        agg['participants'][1]['agent_id'] = 'red'
    if change == 'swapped-model':
        red['agent']['model_name'] = 'fiction/maple'
    if change == 'swapped-step':
        red['steps'][0]['model_name'] = 'fiction/maple'
    if change == 'unknown-model':
        blue['steps'][1]['model_name'] = 'fiction/ghost'
    if change == 'duplicate-message':
        second['id'] = first['id']
    if change == 'duplicate-seq':
        second['seq'] = first['seq']
    if change == 'fake-receipt':
        blue['steps'][0]['extra']['eee_message_refs'] = ['missing']
    if change == 'wrong-sender':
        first['from'] = 'blue'
    if change == 'invalid-recipient':
        first['to'] = ['absent']
    if change == 'wrong-recipient':
        blue['steps'][0]['extra']['eee_message_refs'] = ['m2']
    if change == 'unknown-channel':
        first['channel'] = 'missing'
    if change == 'bad-edge':
        root['extra']['eee_topology']['edges'].pop()
    if change == 'backwards-reply':
        first['seq'], second['seq'] = second['seq'], first['seq']
    if change == 'bad-round':
        first['round'] = 2
    if change == 'unknown-score':
        row['scores'][1]['agent_id'] = 'absent'
    if change == 'unknown-item-agent':
        items[1]['evaluation']['agent_id'] = 'absent'
    if change == 'wrong-step-owner':
        attr['agent_id'] = 'red'
    if change == 'wrong-step-range':
        attr['step_id'] = 4
    if change == 'missing-trajectory':
        attr['trajectory_id'] = 'absent'
    if change == 'first-model-as-team':
        agg['model_info'] = agg['participants'][0]['model_info']
        for r in [*items, row]:
            r['model_id'] = agg['model_info']['id']
    if change == 'harness-did-inference':
        root['steps'][0]['llm_call_count'] = 1
    if change == 'duplicate-score':
        row['scores'].append(dict(row['scores'][1]))
    if change == 'no-roster':
        del agg['participants']
    findings = reports(tmp_path, agg, items, row)
    errors = [
        f'{e["loc"]} {e["msg"]}'
        for each in findings.values()
        for e in each.errors
    ]
    assert any(expected in e for e in errors), (change, errors)


def test_same_model_agents_stay_distinct_and_absent_receipts_are_not_faked(
    tmp_path,
):
    agg, items, row = rows()
    red, blue = row['trace']['subagent_trajectories']
    agg['participants'][1]['model_info'] = dict(
        agg['participants'][0]['model_info']
    )
    blue['agent']['model_name'] = red['agent']['model_name']
    # A broadcast is not proof of a read. No receipt is mandatory and none is added.
    for peer in (red, blue):
        for step in peer['steps']:
            step.get('extra', {}).pop('eee_message_refs', None)
    original = json.dumps(row, sort_keys=True)
    out = reports(tmp_path, agg, items, row)
    assert all(each.valid for each in out.values()), out
    assert json.dumps(row, sort_keys=True) == original
    assert [s.get('agent_id') for s in row['scores']] == [None, 'red', 'blue']


def test_physical_trajectory_order_does_not_set_message_order(tmp_path):
    agg, items, row = rows()
    row['trace']['subagent_trajectories'].reverse()
    for each in reports(tmp_path, agg, items, row).values():
        assert each.valid, each.errors


def test_citation_must_resolve_in_the_named_trajectory_not_another_branch(
    tmp_path,
):
    agg, items, row = rows()
    cite = items[0]['answer_attribution'][1]
    cite['trajectory_id'] = cite['agent_id'] = 'red'
    result = reports(tmp_path, agg, items, row)['items']
    assert not result.valid and any(
        'step_id 3' in e['msg'] for e in result.errors
    )


@pytest.mark.parametrize('bad', [None, 0, True])
def test_trajectory_id_requires_a_positive_integer_step(bad):
    from pydantic import ValidationError

    from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog

    _, items, _ = rows()
    items[0]['answer_attribution'][0]['step_id'] = bad
    assert list(
        Draft7Validator(
            schema_json('instance_level_eval.schema.json')
        ).iter_errors(items[0])
    )
    with pytest.raises(ValidationError):
        InstanceLevelEvaluationLog.model_validate(items[0])


def test_peer_registration_and_individual_vs_group_identity(tmp_path):
    agg, items, row = rows()
    row['trace']['steps'][0].pop('observation')
    assert not reports(tmp_path, agg, items, row)['traces'].valid
    agg, items, row = rows()
    agg['participants'][1]['count'] = 2
    assert not reports(tmp_path, agg, items, row)['traces'].valid


def test_no_false_model_ownership_for_a_named_linked_trajectory(tmp_path):
    agg, items, row = rows()
    root = row['trace']
    root.pop('extra')
    for peer in root['subagent_trajectories']:
        for step in peer['steps']:
            step.pop('extra', None)
    linked = json.loads(json.dumps(root['subagent_trajectories'][1]))
    linked['trajectory_id'] = 'review'
    row['linked_traces'] = {'review.json': linked}
    attr = items[0]['answer_attribution'][1]
    attr.pop('agent_id')
    attr['trajectory_id'] = 'review'
    assert all(x.valid for x in reports(tmp_path, agg, items, row).values())
    linked['trajectory_id'] = 'blue'
    attr['trajectory_id'] = 'blue'
    assert not reports(tmp_path, agg, items, row)['items'].valid


def test_system_cannot_be_filed_at_a_worker_path():
    from every_eval_ever.validator.peer_runs import roster_errors

    agg, _, _ = rows()
    assert roster_errors(agg, 'data/checks/fiction/cedar/file.json')
    assert not roster_errors(
        agg, 'data/checks/systems/cross-check-v1/file.json'
    )


def test_known_but_absent_participant_cannot_claim_an_attempt(tmp_path):
    agg, items, row = rows()
    spare = dict(agg['participants'][0], agent_id='green')
    agg['participants'].append(spare)
    items[1]['evaluation']['agent_id'] = 'green'
    for each in reports(tmp_path, agg, items, row).values():
        assert not each.valid and any(
            'not active' in e['msg'] for e in each.errors
        )


@pytest.mark.parametrize('index', [0, 1])
def test_duplicate_team_or_worker_items_do_not_double_count(tmp_path, index):
    agg, items, row = rows()
    items.append(dict(items[index]))
    for r in reports(tmp_path, agg, items, row).values():
        assert not r.valid and any(
            'duplicate items score' in e['msg'] for e in r.errors
        )


def test_one_team_outcome_is_not_overwritten_by_correct_worker(tmp_path):
    agg, items, row = rows()
    items[0]['evaluation']['score'] = 0
    row['scores'][0]['score'] = 0
    assert [
        r['evaluation']['score']
        for r in items
        if r['evaluation'].get('agent_id') is None
    ] == [0]
    assert {
        r['agent_id']: r['score']
        for r in row['scores']
        if r.get('agent_id') is not None
    } == {'red': 1, 'blue': 1}
    assert all(r.valid for r in reports(tmp_path, agg, items, row).values())


def test_omitted_extensions_stay_absent_in_default_legacy_serialization():
    from every_eval_ever.instance_level_types import InstanceLevelEvaluationLog
    from every_eval_ever.trace_types import TraceLog
    from tests.test_trace_schema import sample_row, trace_row

    row = sample_row()
    row['answer_attribution'] = [
        {
            'source': 'output.raw',
            'extracted_value': 'answer',
            'extraction_method': 'match',
            'is_terminal': True,
        }
    ]
    for key in ('trajectory_id', 'agent_id'):
        assert (
            key
            not in InstanceLevelEvaluationLog.model_validate(row).model_dump()[
                'answer_attribution'
            ][0]
        )
    evalrow = InstanceLevelEvaluationLog.model_validate(row).model_dump()
    assert 'agent_id' not in evalrow['evaluation']
    assert (
        InstanceLevelEvaluationLog.model_validate(evalrow).model_dump()
        == evalrow
    )
    raw = TraceLog.model_validate(
        trace_row(scores=[{'score': 1.0}])
    ).model_dump()
    assert 'agent_id' not in raw['scores'][0]
    assert TraceLog.model_validate(raw).model_dump() == raw


def test_declared_rater_override_is_valid_outside_the_peer_convention(tmp_path):
    agg, items, row = rows()
    root = row['trace']
    root.pop('extra')
    for peer in root['subagent_trajectories']:
        for step in peer['steps']:
            step.pop('extra', None)
    red = root['subagent_trajectories'][0]
    red['steps'][0]['model_name'] = 'fiction/maple'
    assert all(
        report.valid for report in reports(tmp_path, agg, items, row).values()
    )


def test_all_three_file_roles_reject_a_misfiled_declared_peer_team(tmp_path):
    agg, items, row = rows()
    agg['model_info'] = agg['participants'][0]['model_info']
    for record in [*items, row]:
        record['model_id'] = agg['model_info']['id']
    assert all(
        not report.valid
        for report in reports(tmp_path, agg, items, row).values()
    )
