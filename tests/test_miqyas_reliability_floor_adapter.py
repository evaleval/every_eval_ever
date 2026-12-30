import hashlib
import json

import pytest

from every_eval_ever.adapters.miqyas_reliability_floor import adapter
from every_eval_ever.validate import validate_file

# Successes per scenario over 4 repeats, and pass^1 to pass^4 by hand:
# (1 + 1/2) / 2, (1 + 1/6) / 2, (1 + 0) / 2, (1 + 0) / 2
SUCCESSES = {'s1': 4, 's2': 2}
PUBLISHED = {1: 75.0, 2: 58.3, 3: 50.0, 4: 50.0}
FOLDERS = {
    False: 'results/rf01/jais3-7b-rf01-tool',
    True: 'results/rf01/reference/rf01-ref-lab',
}


def make_run(scenario, repeat, arm):
    call = {
        'id': 'c1',
        'function': {'name': 'book', 'arguments': '{"day": 3, "name": "x"}'},
    }
    return {
        'episode': scenario,
        'category': 'booking',
        'arm': arm,
        'rep': repeat,
        'ts': f'2026-01-0{repeat - 4}T10:00:00',
        'turns': [{'wall_s': 0.5}, {'wall_s': 0.25}],
        'final': {'added': []},
        'steps': [
            {'prompt_n': 10, 'cached_n': 5, 'gen_n': 3},
            {'prompt_n': 20, 'gen_n': 4},
        ],
        'messages': [
            {'role': 'system', 'content': 'rules'},
            {'role': 'user', 'content': 'hello'},
            {'role': 'assistant', 'content': '', 'tool_calls': [call]},
            {'role': 'tool', 'content': 'ok', 'tool_call_id': 'c1'},
            {'role': 'assistant', 'content': 'done'},
        ],
    }


def make_source(hosted=False):
    """Return a two-scenario study in the layout of the published one."""
    arm = 'base' if hosted else 'tool'
    name = 'Hosted' if hosted else 'Jais 3 7B'
    runs = [
        make_run(scenario, repeat, arm)
        for scenario in SUCCESSES
        for repeat in range(5, 9)
    ]
    runs_file = '\n'.join(json.dumps(r) for r in runs).encode()
    part = {
        'id': 'part',
        'key': 'lab' if hosted else 'jais3-7b',
        'name': name,
        'arm': arm,
        'reference_only': hosted,
        'conversations': 8,
        'scenarios': 2,
        'runs_sha256': hashlib.sha256(runs_file).hexdigest(),
        'pass_k': {
            str(k): {'pct': pct, 'ci95_pct': [10.0, 90.5]}
            for k, pct in PUBLISHED.items()
        },
    }
    meta = {
        'harness': {'commit': 'abc'},
        'n_predict': 64,
        'max_steps': 6,
        'system_prompts': {arm: 'rules'},
        'sampling': {'jais': {'temperature': 0.6, 'top_p': 0.9, 'top_k': 40}},
    }
    if hosted:
        meta['api'] = {
            'provider': 'lab',
            'model_requested': 'model',
            'models_returned': ['model-1'],
            'sampling': 'provider default',
            'effort': ['low'],
            'endpoint': 'chat',
        }
    outcomes = [
        {
            'model': name,
            'setup': arm,
            'scenario': scenario,
            'repeat': repeat,
            'success': repeat - 5 < wins,
        }
        for scenario, wins in SUCCESSES.items()
        for repeat in range(5, 9)
    ]
    scenarios = [
        {'id': s, 'split': 'test', 'turns': ['a', 'b'], 'accept': {'ok': 1}}
        for s in SUCCESSES
    ]
    folder = FOLDERS[hosted]
    return {
        adapter.RESULTS: json.dumps(
            {'part2': {'conversations': 8, 'parts': [part]}}
        ).encode(),
        adapter.TRIAL: b'job: {tools: [book, find_date (tool setup only)]}',
        adapter.SCENARIOS: '\n'.join(map(json.dumps, scenarios)).encode(),
        adapter.OUTCOMES: '\n'.join(map(json.dumps, outcomes)).encode(),
        adapter.REVIEW: (
            'model,arm,episode,rep,flag,found,confirmed_1_or_0,note\n'
            f'{name},{arm},s2,8,invented_time,x,1,\n'
            f'{name},{arm},s2,7,invented_time,x,0,\n'
        ).encode('utf-8-sig'),
        f'{folder}/runs.jsonl': runs_file,
        f'{folder}/meta.json': json.dumps(meta).encode(),
    }


def convert(source, output_dir):
    [path] = adapter.convert(source.__getitem__, output_dir, '1')
    [samples] = output_dir.rglob('*_samples.jsonl')
    lines = [json.loads(x) for x in samples.read_text('utf-8').splitlines()]
    return path, json.loads(path.read_text('utf-8')), samples, lines


def test_pass_hat_k_matches_hand_computed_values(tmp_path):
    path, record, samples, _ = convert(make_source(), tmp_path / 'data')

    results = record['evaluation_results']
    assert [r['metric_config']['metric_id'] for r in results] == [
        'pass-at-1',
        'pass-hat-2',
        'pass-hat-3',
        'pass-hat-4',
    ]
    assert [r['score_details']['score'] for r in results] == pytest.approx(
        [3 / 4, 7 / 12, 1 / 2, 1 / 2]
    )
    interval = results[0]['score_details']['uncertainty']['confidence_interval']
    assert (interval['lower'], interval['upper']) == (0.1, 0.905)
    assert validate_file(path).valid
    assert validate_file(samples).valid


def test_samples_carry_the_published_outcomes(tmp_path):
    _, record, samples, lines = convert(make_source(), tmp_path / 'data')

    detail = record['detailed_evaluation_results']
    assert detail['total_rows'] == len(lines) == 8
    assert (
        detail['checksum'] == hashlib.sha256(samples.read_bytes()).hexdigest()
    )
    wins = [x['evaluation']['is_correct'] for x in lines]
    assert wins == [True] * 4 + [True, True, False, False]
    first, last = lines[0], lines[-1]
    assert {x['evaluation_result_id'] for x in lines} == {
        record['evaluation_results'][0]['evaluation_result_id']
    }
    # The input holds the patient's turns only, never a reply.
    assert first['input']['raw'] == 'a\nb'
    assert first['messages'][2]['tool_calls'][0]['arguments'] == {
        'day': '3',
        'name': 'x',
    }
    assert first['evaluation']['tool_calls_count'] == 1
    assert first['performance']['latency_ms'] == 750.0
    # Only the error a reviewer confirmed is reported.
    flagged = [
        x['sample_id']
        for x in lines
        if 'critical_errors_after_hand_review' in x['metadata']
    ]
    assert flagged == [last['sample_id']] == ['s2-rep8']


@pytest.mark.parametrize(
    ('hosted', 'model_id', 'tools', 'input_tokens'),
    [
        (False, 'inception42/Jais-3-7B', ['book', 'find_date'], 35),
        (True, 'lab/model-1', ['book'], 30),
    ],
)
def test_open_and_hosted_setups(
    tmp_path, hosted, model_id, tools, input_tokens
):
    _, record, _, lines = convert(make_source(hosted), tmp_path / 'data')

    info = record['model_info']
    assert info['id'] == model_id
    assert ('inference_platform' in info) == hosted
    assert ('inference_engine' in info) == (not hosted)
    source = record['source_metadata']['additional_details']
    assert ('reference_line' in source) == hosted
    arguments = record['evaluation_results'][0]['generation_config'][
        'generation_args'
    ]
    available = arguments['agentic_eval_config']['available_tools']
    assert [t['name'] for t in available] == tools
    # Cached tokens are added for llama.cpp and already counted by providers.
    assert lines[0]['token_usage']['input_tokens'] == input_tokens


def change_runs(source):
    source[f'{FOLDERS[False]}/runs.jsonl'] += b'\n'


def change_published_score(source):
    study = json.loads(source[adapter.RESULTS])
    study['part2']['parts'][0]['pass_k']['4']['pct'] = 50.1
    source[adapter.RESULTS] = json.dumps(study).encode()


def drop_a_conversation(source):
    path = f'{FOLDERS[False]}/runs.jsonl'
    source[path] = source[path].rsplit(b'\n', 1)[0]
    study = json.loads(source[adapter.RESULTS])
    study['part2']['parts'][0]['runs_sha256'] = hashlib.sha256(
        source[path]
    ).hexdigest()
    source[adapter.RESULTS] = json.dumps(study).encode()


@pytest.mark.parametrize(
    ('change', 'message'),
    [
        (change_runs, 'not the published runs'),
        (change_published_score, r'pass\^4: 50.0 from the'),
        (drop_a_conversation, 'a conversation is missing'),
    ],
)
def test_a_source_that_differs_writes_nothing(tmp_path, change, message):
    source = make_source()
    change(source)

    with pytest.raises(ValueError, match=message):
        adapter.convert(source.__getitem__, tmp_path / 'data', '1')
    assert not (tmp_path / 'data').exists()


def test_two_runs_give_identical_files(tmp_path):
    first = convert(make_source(), tmp_path / 'a' / 'data')
    second = convert(make_source(), tmp_path / 'b' / 'data')

    assert first[0].name == second[0].name
    assert first[0].read_bytes() == second[0].read_bytes()
    assert first[2].read_bytes() == second[2].read_bytes()
