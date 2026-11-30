from argparse import Namespace

import pytest

from every_eval_ever import cli
from tests.test_transcode import _write_triple


def test_compression_parser_defaults():
    args = cli.build_parser().parse_args(
        ['convert', 'lm_eval', '--log-path', 'input.json']
    )
    assert cli._resolved_compression(args, 'aggregate') == 'none'
    assert cli._resolved_compression(args, 'samples') == 'none'
    assert cli._resolved_compression(args, 'trajectories') == 'none'


def test_compression_parser_overrides():
    args = cli.build_parser().parse_args(
        [
            'convert',
            'inspect',
            '--log-path',
            'input.eval',
            '--compress',
            'gz',
            '--compress-aggregate',
            'none',
            '--compress-samples',
            'xz',
            '--compress-trajectories',
            'bz2',
        ]
    )
    assert cli._resolved_compression(args, 'aggregate') == 'none'
    assert cli._resolved_compression(args, 'samples') == 'xz'
    assert cli._resolved_compression(args, 'trajectories') == 'bz2'


def test_trajectories_compression_falls_back_to_compress():
    args = cli.build_parser().parse_args(
        ['convert', 'inspect', '--log-path', 'input.eval', '--compress', 'gz']
    )
    assert cli._resolved_compression(args, 'trajectories') == 'gz'
    assert cli._publication_compression_kwargs(args) == {
        'aggregate_compression': 'gz',
        'samples_compression': 'gz',
        'trajectories_compression': 'gz',
    }


@pytest.mark.parametrize(
    'source',
    ['lm_eval', 'inspect', 'helm', 'alpaca_eval', 'sayf_eval', 'deepeval'],
)
def test_every_convert_source_accepts_compress_trajectories(source):
    argv = ['convert', source, '--log-path', 'input', '--model-id', 'dev/m']
    if source != 'deepeval':
        argv = argv[:4]
    args = cli.build_parser().parse_args(
        [*argv, '--compress_trajectories', 'xz']
    )
    assert args.compress_trajectories == 'xz'


def test_compression_resolution_accepts_legacy_namespace():
    args = Namespace()
    assert cli._resolved_compression(args, 'aggregate') == 'none'
    assert cli._resolved_compression(args, 'samples') == 'none'
    assert cli._resolved_compression(args, 'trajectories') == 'none'
    assert cli._publication_compression_kwargs(args) == {}


def test_publication_kwargs_omit_default_compression():
    args = Namespace(
        compress='gz',
        compress_aggregate='none',
        compress_samples='xz',
        compress_trajectories='none',
    )
    assert cli._publication_compression_kwargs(args) == {
        'samples_compression': 'xz',
    }


def test_publication_kwargs_carry_trajectories_override():
    args = Namespace(
        compress='none',
        compress_trajectories='zst',
    )
    assert cli._publication_compression_kwargs(args) == {
        'trajectories_compression': 'zst',
    }


def test_compression_resolution_rejects_unknown_result_kind():
    with pytest.raises(ValueError, match='unsupported result kind'):
        cli._resolved_compression(Namespace(), 'media')


def test_compression_resolution_validates_legacy_namespace():
    args = Namespace(compress='zip')
    with pytest.raises(ValueError, match='unsupported compression'):
        cli._resolved_compression(args, 'aggregate')


def test_transcode_parser():
    args = cli.build_parser().parse_args(
        ['transcode', 'data', '--to', 'gz', '--dry-run']
    )
    assert args.command == 'transcode'
    assert args.paths == ['data']
    assert args.transcode_compression == 'gz'
    assert args.dry_run is True


def test_transcode_command_reports_every_file_of_a_result(tmp_path, capsys):
    aggregate, samples, trajectories, _, _ = _write_triple(tmp_path)

    assert cli.main(['transcode', str(trajectories), '--to', 'gz']) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        'Transcoded 1 of 1 logical result(s) to gz.',
        f'  {aggregate} -> {aggregate}.gz',
        f'  {samples} -> {samples}.gz',
        f'  {trajectories} -> {trajectories}.gz',
    ]
    assert not trajectories.exists()


def test_transcode_command_fails_for_orphan_trajectories(tmp_path, capsys):
    orphan = tmp_path / 'x_trajectories.jsonl'
    orphan.write_text('{}\n', encoding='utf-8')

    assert cli.main(['transcode', str(orphan), '--to', 'gz']) == 1

    assert 'trajectories file has no sibling aggregate' in (
        capsys.readouterr().err
    )
    assert orphan.is_file()
