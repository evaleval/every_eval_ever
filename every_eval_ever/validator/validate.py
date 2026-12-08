"""CLI and compatibility exports for shared EEE validation."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from every_eval_ever import io as eee_io
from every_eval_ever.datastore import DEFAULT_ITEMS_REPO, DEFAULT_TRACES_REPO
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)
from every_eval_ever.validator.validation_core import (
    DEFAULT_MAX_ERRORS,
    CompanionMetadata,
    InstanceFileSummary,
    TraceFileSummary,
    ValidationMode,
    ValidationReport,
    check_companion_exists,
    check_model_deployment,
    check_model_identity_path,
    check_path_structure,
    check_removed_fields,
    check_rollout_identity,
    check_sample_id_redaction,
    check_score_metadata,
    check_trace_media_paths,
    check_traces_aggregate,
    check_traces_companion_exists,
    format_error,
    format_warning,
    get_schema_fingerprint,
    get_schema_version,
    resolve_companion_repo_path,
    resolve_traces_repo_path,
    validate_aggregate,
    validate_file,
    validate_instance_file,
    validate_trace_file,
)

__all__ = [
    'CompanionMetadata',
    'DEFAULT_MAX_ERRORS',
    'ValidationMode',
    'ValidationReport',
    'check_companion_exists',
    'check_model_deployment',
    'check_model_identity_path',
    'check_path_structure',
    'check_removed_fields',
    'check_rollout_identity',
    'check_sample_id_redaction',
    'check_score_metadata',
    'check_traces_aggregate',
    'check_traces_companion_exists',
    'check_trace_media_paths',
    'expand_paths',
    'format_error',
    'format_warning',
    'get_schema_fingerprint',
    'get_schema_version',
    'main',
    'render_report_github',
    'render_report_json',
    'render_report_rich',
    'render_summary_rich',
    'resolve_companion_repo_path',
    'resolve_traces_repo_path',
    'validate_aggregate',
    'validate_file',
    'validate_instance_file',
    'validate_trace_file',
]


class _LocalRepositoryFiles:
    """Read canonical datastore paths from one local checkout or data root."""

    def __init__(self, root: Path = Path('.')) -> None:
        self.root = root

    def __contains__(self, repo_path: object) -> bool:
        if not isinstance(repo_path, str):
            return False
        path = Path(repo_path)
        return not path.is_absolute() and (self.root / path).is_file()

    def _resolve(self, repo_path: str) -> Path:
        path = Path(repo_path)
        if path.is_absolute():
            raise OSError(f'expected a repository-relative path: {repo_path}')
        return self.root / path

    def read_text(self, repo_path: str) -> str:
        return eee_io.read_eee_text(self._resolve(repo_path))

    def iter_lines(self, repo_path: str) -> Iterator[str]:
        return eee_io.iter_eee_text_lines(self._resolve(repo_path))

    def sha256_file(self, repo_path: str) -> str:
        with self._resolve(repo_path).open('rb') as handle:
            return hashlib.file_digest(handle, 'sha256').hexdigest()


def _local_path_context(
    path: Path,
    *,
    repo_root: Path | None = None,
) -> tuple[str, _LocalRepositoryFiles]:
    """Map a local file to its canonical datastore path and file reader.

    When ``repo_root`` is provided, paths inside it are resolved relative to
    ``repo_root``. Otherwise, relative paths are read from the current
    checkout, and for absolute local smoke-output paths we walk ``path.parents``
    innermost-first looking for ``data`` or ``flat/objects`` so canonical
    datastore paths are preserved without copying files into a checkout.
    """
    if repo_root is not None:
        resolved_root = repo_root.resolve()
        resolved_path = path.resolve()
        try:
            rel = resolved_path.relative_to(resolved_root).as_posix()
        except ValueError:
            pass
        else:
            return rel, _LocalRepositoryFiles(resolved_root)

    if not path.is_absolute():
        return path.as_posix(), _LocalRepositoryFiles()

    for ancestor in path.parents:
        if ancestor.name == 'data':
            return (
                path.relative_to(ancestor.parent).as_posix(),
                _LocalRepositoryFiles(ancestor.parent),
            )
        if ancestor.name == 'objects' and ancestor.parent.name == 'flat':
            root = ancestor.parent.parent
            return (
                path.relative_to(root).as_posix(),
                _LocalRepositoryFiles(root),
            )

    # Let the standard path validator explain why an arbitrary absolute
    # location cannot be treated as datastore data.
    return path.as_posix(), _LocalRepositoryFiles()


def _discover_repo_files(repo_root: Path) -> list[Path]:
    """Discover all EEE result files under ``<repo_root>/data`` and ``flat/objects``."""
    found: list[Path] = []
    seen: set[Path] = set()
    for subdir in (repo_root / 'data', repo_root / 'flat' / 'objects'):
        if not subdir.is_dir():
            continue
        for file_path in sorted(eee_io.iter_eee_results([subdir])):
            resolved = file_path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(file_path)
    return found


def _build_aggregates_by_run_uuid(
    local_contexts: list[tuple[Path, str, _LocalRepositoryFiles]],
) -> dict[Path, dict[str, list[str]]]:
    """Build per-root ``run_uuid -> [aggregate_repo_path, ...]`` lookup maps."""
    by_root: dict[Path, dict[str, list[str]]] = {}
    for path, repo_path, local_repository in local_contexts:
        if eee_io.is_eee_result(path) != 'aggregate':
            continue
        root_key = local_repository.root.resolve()
        root_map = by_root.setdefault(root_key, {})
        try:
            raw = eee_io.read_eee_text(path)
            loaded = strict_json_loads(raw)
        except (
            eee_io.CodecUnavailableError,
            eee_io.CompressedReadError,
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            StrictJSONError,
        ):
            continue
        if not isinstance(loaded, dict):
            continue
        run_uuid = loaded.get('run_uuid')
        if isinstance(run_uuid, str) and run_uuid.strip():
            root_map.setdefault(run_uuid.strip(), []).append(repo_path)
    return by_root


def _make_hub_companion_metadata_checker(
    *,
    items_repo_id: str,
    traces_repo_id: str,
) -> Callable[[Literal['items', 'traces'], str], CompanionMetadata | None]:
    """Build a cached Hub ``get_paths_info`` checker for aggregate-only mode."""
    from huggingface_hub import HfApi

    api = HfApi()
    cache: dict[tuple[str, str], CompanionMetadata] = {}

    def check(
        kind: Literal['items', 'traces'], lookup_path: str
    ) -> CompanionMetadata:
        key = (kind, lookup_path)
        if key in cache:
            return cache[key]
        repo_id = items_repo_id if kind == 'items' else traces_repo_id
        infos = api.get_paths_info(
            repo_id=repo_id,
            paths=[lookup_path],
            repo_type='dataset',
        )
        if not infos:
            meta = CompanionMetadata(exists=False)
        else:
            info = infos[0]
            size = getattr(info, 'size', None)
            lfs = getattr(info, 'lfs', None)
            lfs_sha256: str | None = None
            if lfs is not None:
                if isinstance(lfs, dict):
                    raw_sha = lfs.get('sha256')
                else:
                    raw_sha = getattr(lfs, 'sha256', None)
                if isinstance(raw_sha, str) and raw_sha.strip():
                    lfs_sha256 = raw_sha.strip()
            meta = CompanionMetadata(
                exists=True,
                size=size if isinstance(size, int) else None,
                lfs_sha256=lfs_sha256,
            )
        cache[key] = meta
        return meta

    return check


def expand_paths(paths: list[str]) -> list[Path]:
    """Expand explicit glob arguments without accepting directories."""
    result: list[Path] = []
    seen: set[Path] = set()
    for value in paths:
        matches = (
            sorted(glob.glob(value, recursive='**' in value))
            if glob.has_magic(value)
            else [value]
        )
        if not matches:
            raise ValueError(f'file pattern matched no files: {value!r}')
        for match in matches:
            path = Path(match)
            if path.is_dir():
                raise ValueError(
                    f'directory arguments are not supported: {match!r}; '
                    'pass files or a fixed-depth glob'
                )
            if path not in seen:
                result.append(path)
                seen.add(path)
    return result


def render_report_json(reports: list[ValidationReport]) -> str:
    """Render all reports as a JSON array."""
    output = []
    for report in reports:
        output.append(
            {
                'file': str(report.file_path),
                'valid': report.valid,
                'file_type': report.file_type,
                'line_count': report.line_count,
                'errors': report.errors,
                'warnings': report.warnings,
            }
        )
    return json.dumps(output, indent=2, default=str)


def _truncate(value: object, max_len: int = 80) -> str:
    text = repr(value)
    return text if len(text) <= max_len else text[: max_len - 3] + '...'


def render_report_rich(report: ValidationReport, console: Console) -> None:
    """Render one validation report with visible errors and warnings."""
    if report.valid:
        if report.warnings:
            label = Text(' WARN ', style='bold black on yellow')
            border_style = 'yellow'
        else:
            label = Text(' PASS ', style='bold white on green')
            border_style = 'green'
    else:
        label = Text(' FAIL ', style='bold white on red')
        border_style = 'red'

    if report.file_type == 'aggregate':
        kind = 'Aggregate (EvaluationLog)'
    elif report.file_type == 'instance':
        kind = (
            'Instance '
            f'(InstanceLevelEvaluationLog, {report.line_count} lines)'
        )
    elif report.file_type == 'trace':
        kind = f'Traces (TraceLog, {report.line_count} lines)'
    else:
        kind = report.file_type or 'Unsupported'

    lines = [Text.assemble(label, '  ', (kind, 'dim'))]
    if report.errors or report.warnings:
        lines.append(Text(''))
    for index, error in enumerate(report.errors, 1):
        lines.append(Text(f'  {index}. {error["loc"]}', style='cyan'))
        lines.append(Text(f'     {error["msg"]}'))
        if (
            error.get('type') != 'secret_detected'
            and error.get('input') is not None
        ):
            lines.append(
                Text(f'     Got: {_truncate(error["input"])}', style='dim')
            )
        lines.append(Text(''))
    for warning in report.warnings:
        lines.append(
            Text(f'  Warning: {format_warning(warning)}', style='yellow')
        )
    console.print(
        Panel(
            Text('\n').join(lines),
            title=f'[blue underline]{report.file_path}[/]',
            title_align='left',
            border_style=border_style,
        )
    )


def render_summary_rich(
    reports: list[ValidationReport], console: Console
) -> None:
    """Render clean-pass, warning-only, and failure counts."""
    passed = sum(
        1 for report in reports if report.valid and not report.warnings
    )
    warned = sum(1 for report in reports if report.valid and report.warnings)
    failed = sum(1 for report in reports if not report.valid)
    total_errors = sum(len(report.errors) for report in reports)
    total_warnings = sum(len(report.warnings) for report in reports)
    message = (
        f'{passed} passed, {warned} warning-only, {failed} failed '
        f'({total_errors} errors, {total_warnings} warnings)'
    )
    if failed:
        style = 'bold red'
    elif warned:
        style = 'bold yellow'
        message += '\nValid locally, but not merge-ready. Fix all warnings.'
    else:
        style = 'bold green'
        message += '\nAll files passed validation.'
    console.print()
    console.print(
        Panel(Text(message, style=style), title='Summary', border_style='dim')
    )


def render_report_github(reports: list[ValidationReport]) -> str:
    """Render errors and warnings as GitHub Actions annotations."""
    lines: list[str] = []
    for report in reports:
        lines.extend(
            f'::error file={report.file_path}::{format_error(error)}'
            for error in report.errors
        )
        lines.extend(
            f'::warning file={report.file_path}::{format_warning(warning)}'
            for warning in report.warnings
        )
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='eee-validate',
        description='Validate EEE files using strict JSON and bundled schemas',
        epilog='Exit codes: 0 clean, 1 errors, 2 warnings only.',
    )
    parser.add_argument(
        'paths',
        nargs='*',
        help=(
            'Files or glob patterns to validate. Optional when --repo-root is '
            'provided (discovers data/ and flat/objects/ automatically).'
        ),
    )
    parser.add_argument(
        '--repo-root',
        type=Path,
        default=None,
        help=(
            'Staging or datastore root directory containing data/ and/or '
            'flat/objects/.'
        ),
    )
    parser.add_argument(
        '--mode',
        choices=['staging', 'companion', 'aggregate-only'],
        default='staging',
        help='Validation mode (default: staging).',
    )
    parser.add_argument(
        '--items-repo-id',
        default=None,
        help=(
            'Hugging Face dataset repo id for items companions in '
            'aggregate-only mode (default: $EEE_ITEMS_REPO_ID or '
            f'{DEFAULT_ITEMS_REPO}).'
        ),
    )
    parser.add_argument(
        '--traces-repo-id',
        default=None,
        help=(
            'Hugging Face dataset repo id for traces companions in '
            'aggregate-only mode (default: $EEE_TRACES_REPO_ID or '
            f'{DEFAULT_TRACES_REPO}).'
        ),
    )
    parser.add_argument(
        '--max-errors',
        type=int,
        default=DEFAULT_MAX_ERRORS,
        help=f'Maximum errors per JSONL file (default: {DEFAULT_MAX_ERRORS})',
    )
    parser.add_argument(
        '--format',
        choices=['rich', 'json', 'github'],
        default='rich',
        dest='output_format',
        help='Output format.',
    )
    args = parser.parse_args(argv)

    repo_root: Path | None = args.repo_root
    if args.paths:
        try:
            file_paths = expand_paths(args.paths)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    elif repo_root is not None:
        if not repo_root.is_dir():
            print(
                f'--repo-root is not a directory: {repo_root}',
                file=sys.stderr,
            )
            return 1
        file_paths = _discover_repo_files(repo_root)
    else:
        parser.error('either paths or --repo-root is required')

    if not file_paths:
        print('No files found to validate.', file=sys.stderr)
        return 1

    local_contexts = [
        (path, *_local_path_context(path, repo_root=repo_root))
        for path in file_paths
    ]
    aggregates_by_root = _build_aggregates_by_run_uuid(local_contexts)
    summary_caches: dict[
        Path, dict[str, InstanceFileSummary | TraceFileSummary]
    ] = {}
    companion_metadata = None
    if args.mode == 'aggregate-only':
        items_repo = (
            args.items_repo_id
            or os.environ.get('EEE_ITEMS_REPO_ID')
            or DEFAULT_ITEMS_REPO
        )
        traces_repo = (
            args.traces_repo_id
            or os.environ.get('EEE_TRACES_REPO_ID')
            or DEFAULT_TRACES_REPO
        )
        companion_metadata = _make_hub_companion_metadata_checker(
            items_repo_id=items_repo,
            traces_repo_id=traces_repo,
        )

    reports = []
    for path, repo_path, local_repository in local_contexts:
        root_key = local_repository.root.resolve()
        root_cache = summary_caches.setdefault(root_key, {})
        reports.append(
            validate_file(
                path,
                max_errors=args.max_errors,
                repo_path=repo_path,
                available_files=local_repository,
                read_repo_file=local_repository.read_text,
                run_semantic_checks=True,
                mode=args.mode,
                iter_repo_file_lines=local_repository.iter_lines,
                hash_repo_file=local_repository.sha256_file,
                aggregates_by_run_uuid=aggregates_by_root.get(root_key),
                summary_cache=root_cache,
                companion_metadata=companion_metadata,
            )
        )

    if args.output_format == 'json':
        print(render_report_json(reports))
    elif args.output_format == 'github':
        output = render_report_github(reports)
        if output:
            print(output)
    else:
        console = Console()
        for report in reports:
            render_report_rich(report, console)
        render_summary_rich(reports, console)

    if any(not report.valid for report in reports):
        return 1
    if any(report.warnings for report in reports):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
