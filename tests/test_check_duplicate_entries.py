import json
from pathlib import Path

import pytest

from every_eval_ever import check_duplicate_entries as check_module

DATA_ROOT = Path(__file__).resolve().parents[1] / 'data'
SAMPLE_FILES = [
    Path(__file__).resolve().parent
    / 'data'
    / '98ea850e-7019-4728-a558-8b1819ec47c2.json',
    Path(__file__).resolve().parent
    / 'data'
    / '98ea850e-7019-4728-a558-8b1819ec47c2.json',
]


@pytest.fixture(scope='module')
def sample_payloads():
    missing = [path for path in SAMPLE_FILES if not path.exists()]
    if missing:
        pytest.skip(f'Sample data file missing: {missing[0]}')
    return [
        json.loads(path.read_text(encoding='utf-8')) for path in SAMPLE_FILES
    ]


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding='utf-8')


def clone_payload(payload: dict) -> dict:
    return json.loads(json.dumps(payload))


def simulate_rescrape(payload: dict) -> dict:
    cloned = clone_payload(payload)
    cloned['evaluation_id'] = 'simulated-duplicate'
    cloned['retrieved_timestamp'] = '1234567890.0'
    if isinstance(cloned.get('evaluation_results'), list):
        cloned['evaluation_results'] = list(
            reversed(cloned['evaluation_results'])
        )
    return cloned


def test_normalized_hash_ignores_keys_and_list_order(sample_payloads):
    payload_a = clone_payload(sample_payloads[0])
    payload_b = simulate_rescrape(sample_payloads[0])

    assert check_module.normalized_hash(
        payload_a
    ) == check_module.normalized_hash(payload_b)


def test_normalized_hash_detects_real_changes(sample_payloads):
    payload_a = clone_payload(sample_payloads[0])
    payload_c = clone_payload(sample_payloads[0])
    payload_c['evaluation_id'] = 'eval-c'
    payload_c['retrieved_timestamp'] = '2024-01-03'
    if (
        isinstance(payload_c.get('evaluation_results'), list)
        and payload_c['evaluation_results']
    ):
        payload_c['evaluation_results'][0]['score_details']['score'] = (
            payload_c['evaluation_results'][0]['score_details']['score'] + 0.001
        )

    assert check_module.normalized_hash(
        payload_a
    ) != check_module.normalized_hash(payload_c)


def test_expand_paths_returns_json_files(tmp_path):
    top = tmp_path / 'top.json'
    nested_dir = tmp_path / 'nested'
    nested_dir.mkdir()
    nested = nested_dir / 'nested.json'
    ignored = nested_dir / 'note.txt'
    top.write_text('{}', encoding='utf-8')
    nested.write_text('{}', encoding='utf-8')
    ignored.write_text('nope', encoding='utf-8')

    expanded = check_module.expand_paths([str(tmp_path)])
    assert set(expanded) == {str(top), str(nested)}

    expanded_file = check_module.expand_paths([str(top)])
    assert expanded_file == [str(top)]

    missing = tmp_path / 'missing.json'
    with pytest.raises(Exception, match='Could not find file or directory'):
        check_module.expand_paths([str(missing)])


def test_overlapping_inputs_check_a_file_once(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    nested = tmp_path / 'data' / 'model'
    nested.mkdir(parents=True)
    record = nested / 'score.json'
    write_json(record, {'evaluation_id': 'one'})
    paths = [str(record), 'data', str(nested), str(record)]

    assert check_module.expand_paths(paths) == [str(record)]
    assert check_module.main(paths) == 0
    assert 'No duplicates found' in capsys.readouterr().out


def test_overlapping_inputs_still_report_distinct_files(tmp_path, capsys):
    first = tmp_path / 'score.json'
    second = tmp_path / 'model' / 'score.json'
    second.parent.mkdir()
    write_json(first, {'evaluation_id': 'one', 'score': 0.75})
    write_json(second, {'evaluation_id': 'two', 'score': 0.75})

    assert check_module.main([str(second), str(tmp_path)]) == 1
    assert 'Duplicate group 1 (2 files)' in capsys.readouterr().out


def test_annotate_error_emits_github_annotation(monkeypatch, capsys):
    monkeypatch.setenv('GITHUB_ACTIONS', 'true')

    check_module.annotate_error(
        'data/example.json',
        'invalid JSON',
        title='JSONDecodeError',
        line=4,
    )

    assert capsys.readouterr().out == (
        '::error file=data/example.json,title=JSONDecodeError,line=4::invalid JSON\n'
    )


def test_main_reports_duplicates(sample_payloads, tmp_path, capsys):
    payload = sample_payloads[0]
    file_a = tmp_path / 'a.json'
    file_b = tmp_path / 'b.json'
    write_json(file_a, payload)

    write_json(file_b, simulate_rescrape(payload))

    assert check_module.main([str(file_a), str(file_b)]) == 1
    captured = capsys.readouterr().out
    assert 'Found duplicate entries' in captured
