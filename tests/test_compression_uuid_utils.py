from pathlib import Path
from types import SimpleNamespace

import pytest

from every_eval_ever import io as eee_io
from every_eval_ever.converters.common.utils import (
    extract_file_uuid_from_detailed_results,
)
from every_eval_ever.helpers.io import flat_object_path

UUID = '5cd3f6ca-2fd0-4f88-8f19-9d53089641df'


@pytest.mark.parametrize('codec', ['gz', 'zst', 'bz2', 'xz', 'lz4'])
@pytest.mark.parametrize('suffix', ['_samples.jsonl', '_items.jsonl', '_traces.jsonl'])
def test_extract_uuid_accepts_compressed_companion_paths(codec: str, suffix: str):
    log = SimpleNamespace(
        detailed_evaluation_results=SimpleNamespace(
            file_path=f'flat/objects/{UUID[:2]}/{UUID[2:4]}/{UUID}{suffix}.{codec}'
        )
    )
    assert extract_file_uuid_from_detailed_results(log) == UUID


def test_extract_uuid_prefers_top_level_run_uuid():
    other = '11111111-2222-4333-8444-555555555555'
    log = SimpleNamespace(
        run_uuid=UUID,
        detailed_evaluation_results=SimpleNamespace(
            file_path=f'flat/objects/{other[:2]}/{other[2:4]}/{other}_items.jsonl.zst'
        ),
    )
    assert extract_file_uuid_from_detailed_results(log) == UUID


def test_flat_object_path_and_items_stem():
    path = flat_object_path(UUID.upper(), eee_io.ITEMS_SUFFIX, 'zst')
    assert path == f'flat/objects/5c/d3/{UUID}_items.jsonl.zst'
    assert eee_io.eee_uuid_stem(path) == UUID
    assert eee_io.is_eee_result(path) == 'samples'


def test_zstd_write_read_round_trip(tmp_path: Path):
    target = tmp_path / f'{UUID}_items.jsonl.zst'
    payload = '{"sample_id": "1"}\n' * 10
    with eee_io.open_eee_text(target, 'w') as handle:
        handle.write(payload)
    assert eee_io.read_eee_text(target) == payload
    assert eee_io.read_eee_bytes(target) == payload.encode('utf-8')
