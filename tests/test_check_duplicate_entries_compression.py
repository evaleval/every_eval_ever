import json
from pathlib import Path

import pytest

from every_eval_ever.validator import check_duplicate_entries as checker


def test_explicit_unsupported_file_is_not_silently_ignored(tmp_path: Path):
    path = tmp_path / 'wrong.txt'
    path.write_text('{}', encoding='utf-8')
    with pytest.raises(SystemExit):
        checker.main([str(path)])


def test_explicit_samples_file_is_not_silently_ignored(tmp_path: Path):
    path = tmp_path / 'x_samples.jsonl'
    path.write_text('{}\n', encoding='utf-8')
    with pytest.raises(SystemExit):
        checker.main([str(path)])


@pytest.mark.parametrize('suffix', ['', '.gz'])
def test_explicit_trajectories_file_is_not_silently_ignored(
    tmp_path: Path, suffix: str
):
    path = tmp_path / f'x_trajectories.jsonl{suffix}'
    path.write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='expected an aggregate'):
        checker.expand_paths([str(path)])
    with pytest.raises(SystemExit):
        checker.main([str(path)])


def test_directory_scan_skips_identical_companions(tmp_path: Path, capsys):
    for name in ('a', 'b'):
        folder = tmp_path / name
        folder.mkdir()
        (folder / f'{name}.json').write_text(
            json.dumps({'evaluation_id': name, 'model': name}),
            encoding='utf-8',
        )
        for companion in ('samples', 'trajectories'):
            (folder / f'{name}_{companion}.jsonl').write_text(
                '{"row": 1}\n', encoding='utf-8'
            )

    assert checker.expand_paths([str(tmp_path)]) == [
        str(tmp_path / 'a' / 'a.json'),
        str(tmp_path / 'b' / 'b.json'),
    ]
    assert checker.main([str(tmp_path)]) == 0
    assert 'Checking 2 aggregate result files' in capsys.readouterr().out


def test_non_object_aggregate_is_reported_not_crashed(tmp_path: Path):
    path = tmp_path / 'x.json'
    path.write_text('[]', encoding='utf-8')
    assert checker.main([str(path)]) == 1
