"""CLI for converting Harbor evaluation output to every_eval_ever format."""

from __future__ import annotations

import argparse


def main() -> int:
    """Run the Harbor converter from the command line."""
    parser = argparse.ArgumentParser(
        description='Convert Harbor evaluation output to every_eval_ever format'
    )
    parser.add_argument(
        '--log_path',
        type=str,
        required=True,
        help=(
            'Path to a Harbor job result.json file, a Harbor job directory, '
            'or a directory containing Harbor job directories'
        ),
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='data',
        help='Output directory for converted files',
    )
    parser.add_argument(
        '--model_id',
        type=str,
        default=None,
        help=(
            'Optional HF-format id of the model under test '
            '(e.g. anthropic/claude-sonnet-4-5). Used when Harbor logs omit '
            'model_info or record a flat model name without a provider prefix.'
        ),
    )
    parser.add_argument(
        '--model_name',
        type=str,
        default=None,
        help='Optional display name of the model under test.',
    )
    parser.add_argument(
        '--dataset_name',
        type=str,
        default=None,
        help=(
            'Optional dataset name override. Defaults to the dataset recorded '
            'in the Harbor job results.'
        ),
    )
    parser.add_argument(
        '--source_organization_name',
        type=str,
        default='',
        help='Name of the organization that ran the evaluation',
    )
    parser.add_argument(
        '--evaluator_relationship',
        type=str,
        default='third_party',
        choices=['first_party', 'third_party', 'collaborative', 'other'],
        help='Relationship of the evaluator to the model',
    )
    parser.add_argument(
        '--source_organization_url',
        type=str,
        default=None,
        help='URL of the source organization',
    )
    parser.add_argument(
        '--source_organization_logo_url',
        type=str,
        default=None,
        help='Logo of the source organization',
    )
    parser.add_argument(
        '--eval_library_name',
        type=str,
        default='harbor',
        help='Name of the evaluation library (e.g. harbor)',
    )
    parser.add_argument(
        '--eval_library_version',
        type=str,
        default='unknown',
        help='Version of the evaluation library (e.g. 0.28.0).',
    )

    args = parser.parse_args()
    from every_eval_ever.cli import _cmd_convert_harbor

    return _cmd_convert_harbor(args)


if __name__ == '__main__':
    raise SystemExit(main())
