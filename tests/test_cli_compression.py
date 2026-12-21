from argparse import Namespace

import pytest

from every_eval_ever import cli


def test_compression_parser_defaults():
    args = cli.build_parser().parse_args(
        ['convert', 'lm_eval', '--log-path', 'input.json']
    )
    assert cli._resolved_compression(args, 'aggregate') == 'none'
    assert cli._resolved_compression(args, 'samples') == 'zst'
    assert cli._resolved_compression(args, 'traces') == 'zst'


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
            '--compress-traces',
            'bz2',
        ]
    )
    assert cli._resolved_compression(args, 'aggregate') == 'none'
    assert cli._resolved_compression(args, 'samples') == 'xz'
    assert cli._resolved_compression(args, 'traces') == 'bz2'


def test_traces_compression_falls_back_to_compress():
    args = cli.build_parser().parse_args(
        ['convert', 'inspect', '--log-path', 'input.eval', '--compress', 'gz']
    )
    assert cli._resolved_compression(args, 'traces') == 'gz'
    assert cli._publication_compression_kwargs(args) == {
        'aggregate_compression': 'gz',
        'samples_compression': 'gz',
        'traces_compression': 'gz',
    }


@pytest.mark.parametrize(
    'source',
    ['lm_eval', 'inspect', 'helm', 'alpaca_eval', 'sayf_eval', 'deepeval'],
)
def test_every_convert_source_accepts_compress_traces(source):
    argv = ['convert', source, '--log-path', 'input', '--model-id', 'dev/m']
    if source != 'deepeval':
        argv = argv[:4]
    args = cli.build_parser().parse_args([*argv, '--compress_traces', 'xz'])
    assert args.compress_traces == 'xz'


def test_compression_resolution_accepts_legacy_namespace():
    args = Namespace()
    assert cli._resolved_compression(args, 'aggregate') == 'none'
    assert cli._resolved_compression(args, 'samples') == 'zst'
    assert cli._resolved_compression(args, 'traces') == 'zst'
    assert cli._publication_compression_kwargs(args) == {}


def test_publication_kwargs_omit_default_compression():
    args = Namespace(
        compress='gz',
        compress_aggregate='none',
        compress_samples='xz',
        compress_traces='zst',
    )
    assert cli._publication_compression_kwargs(args) == {
        'samples_compression': 'xz',
    }


def test_publication_kwargs_carry_traces_override():
    args = Namespace(
        compress='none',
        compress_traces='gz',
    )
    assert cli._publication_compression_kwargs(args) == {
        'samples_compression': 'none',
        'traces_compression': 'gz',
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
    import json

    from tests.test_validation_scope import UUID, valid_aggregate

    folder = tmp_path / 'data' / 'bench' / 'dev' / 'model'
    folder.mkdir(parents=True, exist_ok=True)
    agg_data = valid_aggregate()
    agg_data['schema_version'] = '0.2.2'
    agg_data.pop('run_uuid', None)
    aggregate = folder / f'{UUID}.json'
    aggregate.write_text(json.dumps(agg_data, indent=2) + '\n', encoding='utf-8')

    assert cli.main(['transcode', str(aggregate), '--to', 'gz']) == 0

    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        'Transcoded 1 of 1 logical result(s) to gz.',
        f'  {aggregate} -> {aggregate}.gz',
    ]
    assert not aggregate.exists()
    assert (folder / f'{UUID}.json.gz').is_file()


def test_transcode_command_fails_for_orphan_traces(tmp_path, capsys):
    orphan = tmp_path / 'x_traces.jsonl'
    orphan.write_text('{}\n', encoding='utf-8')

    assert cli.main(['transcode', str(orphan), '--to', 'gz']) == 1

    assert 'traces file has no sibling aggregate' in (capsys.readouterr().err)
    assert orphan.is_file()
