#!/usr/bin/env python3
"""Validate local EEE files and folders without repository or PR access."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections.abc import Callable, Container, Iterator, Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from every_eval_ever import io as eee_io
from every_eval_ever.io import (
    ITEMS_SUFFIX,
    LEGACY_SAMPLES_SUFFIX,
    TRACES_SUFFIX,
)
from every_eval_ever.validator.json_utils import (
    StrictJSONError,
    strict_json_loads,
)
from every_eval_ever.validator.validation_core import (
    DEFAULT_MAX_ERRORS,
    InstanceFileSummary,
    TraceFileSummary,
    ValidationReport,
    check_path_structure,
    get_schema_fingerprint,
    get_schema_version,
    validate_file,
)

DATA_SUFFIXES = ('.json', '.jsonl')
_LOCAL_PARENT = PurePosixPath('data/local/local/local')
_LINE_LOCATION_RE = re.compile(r'^line \d+ -> ')
_MAX_GROUP_FILES = 5


class LocalRepositoryFiles(Container[str]):
    """Map logical repository paths used by checks to physical local files."""

    def __init__(self, files: dict[str, Path]) -> None:
        self.files = files

    def __contains__(self, repo_path: object) -> bool:
        return isinstance(repo_path, str) and repo_path in self.files

    def _lookup(self, repo_path: str) -> Path:
        try:
            return self.files[repo_path]
        except KeyError as exc:
            raise OSError(f'local file is not available: {repo_path}') from exc

    def read_text(self, repo_path: str) -> str:
        return eee_io.read_eee_text(self._lookup(repo_path))

    def iter_lines(self, repo_path: str) -> Iterator[str]:
        return eee_io.iter_eee_text_lines(self._lookup(repo_path))

    def sha256_file(self, repo_path: str) -> str:
        with self._lookup(repo_path).open('rb') as handle:
            return hashlib.file_digest(handle, 'sha256').hexdigest()


def expand_directory(directory: Path) -> list[Path]:
    """Return data files below a directory without hidden or linked trees."""

    def raise_walk_error(error: OSError) -> None:
        raise error

    files: list[Path] = []
    for parent, directories, names in os.walk(
        directory, onerror=raise_walk_error
    ):
        directories[:] = [
            name for name in directories if not name.startswith('.')
        ]
        for name in names:
            if name.startswith('.'):
                continue
            candidate = Path(parent) / name
            if eee_io.is_eee_result(candidate) is not None:
                files.append(candidate)
    files.sort()
    if not files:
        suffixes = ' or '.join(DATA_SUFFIXES)
        raise ValueError(
            f'directory contains no {suffixes} files: {directory.as_posix()!r}'
        )
    return files


def expand_inputs(
    values: list[str],
    *,
    on_directory: Callable[[Path, int], None] | None = None,
) -> list[Path]:
    """Expand files, folders, and glob patterns into unique local files."""
    result: list[Path] = []
    seen: set[Path] = set()
    for value in values:
        matches = (
            sorted(glob.glob(value, recursive='**' in value))
            if glob.has_magic(value)
            else [value]
        )
        if not matches:
            raise ValueError(f'file pattern matched no files: {value!r}')
        for match in matches:
            path = Path(match)
            if not path.exists():
                raise ValueError(f'file or directory does not exist: {match!r}')
            if path.is_dir():
                expanded = expand_directory(path)
                if on_directory is not None:
                    on_directory(path, len(expanded))
            else:
                expanded = [path]
            for file_path in expanded:
                identity = file_path.absolute()
                if identity in seen:
                    continue
                result.append(file_path)
                seen.add(identity)
    return result


def _repo_root_and_path(path: Path) -> tuple[Path | None, str | None]:
    """Return ``(repo_root, repo_path)`` if ``path`` sits under ``data/`` or ``flat/objects/``."""
    absolute = path.absolute()
    for ancestor in absolute.parents:
        if ancestor.name == 'data':
            root = ancestor.parent
            return root, absolute.relative_to(root).as_posix()
        if ancestor.name == 'objects' and ancestor.parent.name == 'flat':
            root = ancestor.parent.parent
            return root, absolute.relative_to(root).as_posix()
    return None, None


def _repo_path_under_data(path: Path) -> str | None:
    _, repo_path = _repo_root_and_path(path)
    return repo_path


def _load_object(path: Path) -> dict[str, Any] | None:
    try:
        loaded = strict_json_loads(eee_io.read_eee_text(path))
    except (
        OSError,
        UnicodeError,
        eee_io.CodecUnavailableError,
        eee_io.CompressedReadError,
        json.JSONDecodeError,
        StrictJSONError,
    ):
        return None
    return loaded if isinstance(loaded, dict) else None


def _declared_companions(data: dict[str, Any] | None) -> list[str]:
    """Return the items/samples and traces paths an aggregate declares."""
    if data is None:
        return []
    references: list[str] = []
    for field in ('detailed_evaluation_results', 'detailed_traces'):
        detail = data.get(field)
        if not isinstance(detail, dict):
            continue
        reference = detail.get('file_path')
        if isinstance(reference, str) and reference.strip():
            references.append(reference.strip())
    return references


def _aggregate_sibling(companion_path: Path) -> Path | None:
    """Return where a co-located samples/items or traces file's aggregate would be."""
    logical_name = eee_io.strip_compression_suffix(companion_path).name
    for suffix in (ITEMS_SUFFIX, LEGACY_SAMPLES_SUFFIX, TRACES_SUFFIX):
        if logical_name.endswith(suffix):
            stem = logical_name[: -len(suffix)]
            for codec in eee_io.COMPRESSION_CHOICES:
                candidate = companion_path.with_name(
                    f'{stem}.json{eee_io.compression_suffix(codec)}'
                )
                if candidate.is_file():
                    return candidate
            return companion_path.with_name(f'{stem}.json')
    return None


def _logical_parent(path: Path, actual_repo_path: str | None) -> PurePosixPath:
    if actual_repo_path is not None:
        return PurePosixPath(actual_repo_path).parent

    aggregate_data: dict[str, Any] | None = None
    kind = eee_io.is_eee_result(path)
    if kind == 'aggregate':
        aggregate_data = _load_object(path)
    elif kind in ('samples', 'traces'):
        aggregate_path = _aggregate_sibling(path)
        if aggregate_path is not None and aggregate_path.is_file():
            aggregate_data = _load_object(aggregate_path)

    for reference in _declared_companions(aggregate_data):
        if reference.startswith('flat/objects/'):
            continue
        if reference.startswith('data/'):
            return PurePosixPath(reference).parent
    return _LOCAL_PARENT


def _resolve_companion_on_disk(
    reference: str,
    *,
    path: Path,
    repo_root: Path | None,
    search_roots: Sequence[Path],
) -> Path | None:
    rel = Path(reference)
    if rel.is_absolute():
        return None
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(repo_root)
    candidates.extend(search_roots)
    candidates.append(path.parent)
    candidates.extend(path.absolute().parents)
    seen: set[Path] = set()
    for base in candidates:
        resolved_base = base.absolute()
        if resolved_base in seen:
            continue
        seen.add(resolved_base)
        candidate = resolved_base / rel
        if candidate.is_file():
            return candidate
    return None


def _repository_context(
    path: Path,
    *,
    search_roots: Sequence[Path] = (),
    batch_files: Mapping[str, Path] | None = None,
) -> tuple[str, LocalRepositoryFiles, str]:
    repo_root, actual_repo_path = _repo_root_and_path(path)
    parent = _logical_parent(path, actual_repo_path)
    repo_path = (
        actual_repo_path
        if actual_repo_path is not None
        else (parent / path.name).as_posix()
    )

    try:
        siblings = [
            sibling
            for sibling in path.parent.iterdir()
            if sibling.is_file() and eee_io.is_eee_result(sibling) is not None
        ]
    except OSError:
        siblings = [path]
    files: dict[str, Path] = {}
    if batch_files:
        files.update(batch_files)
    for sibling in siblings:
        files[(parent / sibling.name).as_posix()] = sibling
    files[repo_path] = path

    if eee_io.is_eee_result(path) == 'aggregate':
        aggregate_data = _load_object(path)
        for reference in _declared_companions(aggregate_data):
            if reference in files:
                continue
            found = _resolve_companion_on_disk(
                reference,
                path=path,
                repo_root=repo_root,
                search_roots=search_roots,
            )
            if found is not None:
                files[reference] = found

    display_path = actual_repo_path or path.as_posix()
    return repo_path, LocalRepositoryFiles(files), display_path


def _declared_path_findings(path: Path) -> list[str]:
    if eee_io.is_eee_result(path) != 'aggregate':
        return []
    return [
        finding
        for reference in _declared_companions(_load_object(path))
        for finding in check_path_structure(reference)
    ]


def _path_warning(message: str, *, location: str = '(path)') -> dict[str, Any]:
    return {
        'loc': location,
        'msg': message,
        'type': 'path_warning',
    }


def _deduplicate_findings(
    findings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for finding in findings:
        key = (
            str(finding.get('loc', '')),
            str(finding.get('msg', '')),
            str(finding.get('type', '')),
        )
        if key not in seen:
            result.append(finding)
            seen.add(key)
    return result


def _build_batch_context(
    paths: Sequence[Path],
    *,
    search_roots: Sequence[Path] = (),
) -> tuple[dict[str, Path], dict[str, list[str]]]:
    """Build shared ``repo_path -> Path`` and ``run_uuid -> [agg_repo_path]`` maps."""
    batch_files: dict[str, Path] = {}
    aggregates_by_run_uuid: dict[str, list[str]] = {}
    for file_path in paths:
        repo_root, actual_repo_path = _repo_root_and_path(file_path)
        parent = _logical_parent(file_path, actual_repo_path)
        repo_path = (
            actual_repo_path
            if actual_repo_path is not None
            else (parent / file_path.name).as_posix()
        )
        batch_files[repo_path] = file_path
        if eee_io.is_eee_result(file_path) == 'aggregate':
            data = _load_object(file_path)
            if isinstance(data, dict):
                run_uuid = data.get('run_uuid')
                if isinstance(run_uuid, str) and run_uuid.strip():
                    aggregates_by_run_uuid.setdefault(
                        run_uuid.strip(), []
                    ).append(repo_path)
                for ref in _declared_companions(data):
                    if ref not in batch_files:
                        found = _resolve_companion_on_disk(
                            ref,
                            path=file_path,
                            repo_root=repo_root,
                            search_roots=search_roots,
                        )
                        if found is not None:
                            batch_files[ref] = found
    return batch_files, aggregates_by_run_uuid


def validate_local_file(
    path: Path,
    *,
    max_errors: int = DEFAULT_MAX_ERRORS,
    search_roots: Sequence[Path] = (),
    batch_files: Mapping[str, Path] | None = None,
    aggregates_by_run_uuid: Mapping[str, Sequence[str]] | None = None,
    summary_cache: (
        dict[str, InstanceFileSummary | TraceFileSummary] | None
    ) = None,
) -> ValidationReport:
    """Validate one physical file while treating datastore paths as advisory."""
    effective_batch_files = batch_files
    effective_aggregates = aggregates_by_run_uuid
    repo_root, actual_repo_path = _repo_root_and_path(path)
    if (
        effective_aggregates is None
        and actual_repo_path is not None
        and actual_repo_path.startswith('flat/objects/')
        and repo_root is not None
        and (repo_root / 'data').is_dir()
    ):
        discovered_files, discovered_aggs = _build_batch_context(
            sorted(eee_io.iter_eee_results([repo_root / 'data'])),
            search_roots=search_roots,
        )
        merged = dict(discovered_files)
        if effective_batch_files:
            merged.update(effective_batch_files)
        effective_batch_files = merged
        effective_aggregates = discovered_aggs

    repo_path, repository, display_path = _repository_context(
        path, search_roots=search_roots, batch_files=effective_batch_files
    )
    report = validate_file(
        path,
        max_errors=max_errors,
        repo_path=repo_path,
        available_files=repository,
        read_repo_file=repository.read_text,
        run_semantic_checks=True,
        iter_repo_file_lines=repository.iter_lines,
        hash_repo_file=repository.sha256_file,
        aggregates_by_run_uuid=effective_aggregates,
        summary_cache=summary_cache,
    )

    logical_findings = check_path_structure(repo_path)
    declared_findings = _declared_path_findings(path)
    path_messages = [*logical_findings, *declared_findings]
    retained_errors: list[dict[str, Any]] = []
    path_warnings: list[dict[str, Any]] = []
    for error in report.errors:
        location = str(error.get('loc', ''))
        message = str(error.get('msg', ''))
        rendered = f'{location}: {message}' if location else message
        matched_path_message = next(
            (
                path_message
                for path_message in path_messages
                if path_message in rendered
            ),
            None,
        )
        if matched_path_message is not None:
            path_warnings.append(_path_warning(matched_path_message))
        else:
            retained_errors.append(error)

    actual_findings = check_path_structure(display_path)
    path_warnings.extend(_path_warning(message) for message in actual_findings)
    report.errors = retained_errors
    report.warnings = _deduplicate_findings([*report.warnings, *path_warnings])
    report.valid = not report.errors
    return report


def report_status(report: ValidationReport) -> str:
    if not report.valid:
        return 'fail'
    return 'warn' if report.warnings else 'pass'


def report_merge_ready(report: ValidationReport) -> bool:
    return report.valid and not report.warnings


def _normalise_finding(finding: dict[str, Any]) -> dict[str, Any]:
    return {
        'type': finding.get('type', ''),
        'location': finding.get('loc', ''),
        'message': finding.get('msg', ''),
        'input': (
            None
            if finding.get('type') == 'secret_detected'
            else finding.get('input')
        ),
    }


def _summary(
    reports: list[ValidationReport], input_errors: list[dict[str, Any]]
) -> dict[str, Any]:
    statuses = [report_status(report) for report in reports]
    error_count = sum(len(report.errors) for report in reports) + len(
        input_errors
    )
    failed = statuses.count('fail')
    warned = statuses.count('warn')
    exit_code = 1 if input_errors or failed else 2 if warned else 0
    return {
        'files': len(reports),
        'passed': statuses.count('pass'),
        'warned': warned,
        'failed': failed,
        'errors': error_count,
        'warnings': sum(len(report.warnings) for report in reports),
        'exit_code': exit_code,
        'merge_ready': (
            not input_errors
            and bool(reports)
            and all(report_merge_ready(report) for report in reports)
        ),
    }


def json_payload(
    reports: list[ValidationReport],
    *,
    input_errors: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return the stable machine-readable local validation result."""
    input_errors = input_errors or []
    return {
        'validator': {
            'schema_version': get_schema_version(),
            'schema_fingerprint': get_schema_fingerprint(),
            'scope': 'local',
        },
        'summary': _summary(reports, input_errors),
        'input_errors': [_normalise_finding(error) for error in input_errors],
        'reports': [
            {
                'file': str(report.file_path),
                'status': report_status(report),
                'valid': report.valid,
                'merge_ready': report_merge_ready(report),
                'file_type': report.file_type,
                'line_count': report.line_count,
                'errors': [
                    _normalise_finding(error) for error in report.errors
                ],
                'warnings': [
                    _normalise_finding(warning) for warning in report.warnings
                ],
            }
            for report in reports
        ],
    }


def render_json(
    reports: list[ValidationReport],
    *,
    input_errors: list[dict[str, Any]] | None = None,
) -> str:
    return json.dumps(
        json_payload(reports, input_errors=input_errors),
        indent=2,
        default=str,
    )


def _group_location(finding: dict[str, Any]) -> str:
    location = str(finding.get('loc') or '(root)')
    return _LINE_LOCATION_RE.sub('', location)


def group_findings(
    reports: list[ValidationReport], attribute: str
) -> list[tuple[tuple[str, str, str], list[tuple[Path, dict[str, Any]]]]]:
    """Group report findings by type, normalized location, and message."""
    groups: dict[tuple[str, str, str], list[tuple[Path, dict[str, Any]]]] = {}
    for report in reports:
        findings = getattr(report, attribute)
        for finding in findings:
            key = (
                str(finding.get('type') or 'validation_finding'),
                _group_location(finding),
                str(finding.get('msg') or ''),
            )
            groups.setdefault(key, []).append((report.file_path, finding))
    return list(groups.items())


def _render_finding_groups(
    reports: list[ValidationReport],
    console: Console,
    *,
    attribute: str,
    severity: str,
) -> None:
    groups = group_findings(reports, attribute)
    if not groups:
        return
    style = 'red' if severity == 'ERROR' else 'yellow'
    console.print()
    console.print(
        Text(
            f'{severity.title()}s: {len(groups)} group(s), '
            f'{sum(len(items) for _, items in groups)} occurrence(s)',
            style=f'bold {style}',
        )
    )
    for index, ((finding_type, location, message), items) in enumerate(
        groups, start=1
    ):
        files = list(dict.fromkeys(path for path, _ in items))
        shown_files = files[:_MAX_GROUP_FILES]
        lines = [
            Text(f'{location} [{finding_type}]', style=style),
            Text(message),
            Text(''),
            Text(
                f'{len(items)} occurrence(s) in {len(files)} file(s)',
                style='bold',
            ),
        ]
        lines.extend(Text(f'  {path}', style='dim') for path in shown_files)
        if len(files) > len(shown_files):
            lines.append(
                Text(
                    f'  ... and {len(files) - len(shown_files)} more',
                    style='dim',
                )
            )
        console.print(
            Panel(
                Text('\n').join(lines),
                title=f'{severity} GROUP {index}',
                title_align='left',
                border_style=style,
            )
        )


def render_summary_rich(
    reports: list[ValidationReport], console: Console
) -> None:
    summary = _summary(reports, [])
    message = (
        f'{summary["passed"]} passed, {summary["warned"]} warning-only, '
        f'{summary["failed"]} failed '
        f'({summary["errors"]} errors, {summary["warnings"]} warnings)'
    )
    if summary['failed']:
        style = 'bold red'
    elif summary['warned']:
        style = 'bold yellow'
        message += '\nValid locally, but not merge-ready. Fix all warnings.'
    else:
        style = 'bold green'
        message += '\nMerge-ready for the checks available locally.'
    console.print()
    console.print(
        Panel(Text(message, style=style), title='Summary', border_style='dim')
    )


def render_grouped_rich(
    reports: list[ValidationReport], console: Console
) -> None:
    """Render counts first, then grouped errors and warnings."""
    render_summary_rich(reports, console)
    _render_finding_groups(
        reports,
        console,
        attribute='errors',
        severity='ERROR',
    )
    _render_finding_groups(
        reports,
        console,
        attribute='warnings',
        severity='WARNING',
    )
    console.print()
    console.print(
        Text(
            'Use --format json for every individual finding, or '
            '--json-log PATH to save the detailed report.',
            style='dim',
        )
    )


def _input_error(message: str) -> dict[str, Any]:
    return {
        'loc': '(input)',
        'msg': message,
        'type': 'input_error',
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='python scripts/local_validate.py',
        description=(
            'Validate local EEE files or folders without accessing a PR.'
        ),
        epilog='Exit codes: 0 clean, 1 errors, 2 warnings only.',
    )
    parser.add_argument(
        'paths',
        nargs='+',
        help='Files, folders, or glob patterns to validate.',
    )
    parser.add_argument(
        '--format',
        choices=['rich', 'json'],
        default='rich',
        dest='output_format',
        help='Output format (default: rich).',
    )
    parser.add_argument(
        '--json-log',
        type=Path,
        default=None,
        help='Write the detailed per-file JSON report to this path.',
    )
    args = parser.parse_args(argv)

    def report_directory(directory: Path, count: int) -> None:
        print(
            f'{directory.as_posix()}: validating {count} file(s) found '
            'recursively',
            file=sys.stderr,
        )

    try:
        paths = expand_inputs(args.paths, on_directory=report_directory)
    except (OSError, ValueError) as exc:
        error = _input_error(str(exc))
        if args.output_format == 'json':
            print(render_json([], input_errors=[error]))
        else:
            print(str(exc), file=sys.stderr)
        return 1

    search_roots = [
        Path(value).absolute()
        for value in args.paths
        if not glob.has_magic(value) and Path(value).is_dir()
    ]
    batch_files, aggregates_by_run_uuid = _build_batch_context(
        paths, search_roots=search_roots
    )
    summary_cache: dict[str, InstanceFileSummary | TraceFileSummary] = {}
    reports = [
        validate_local_file(
            path,
            search_roots=search_roots,
            batch_files=batch_files,
            aggregates_by_run_uuid=aggregates_by_run_uuid,
            summary_cache=summary_cache,
        )
        for path in paths
    ]
    log_error: dict[str, Any] | None = None
    if args.json_log is not None:
        try:
            args.json_log.parent.mkdir(parents=True, exist_ok=True)
            args.json_log.write_text(render_json(reports), encoding='utf-8')
        except OSError as exc:
            log_error = _input_error(
                f'could not write JSON log {args.json_log}: {exc}'
            )
        else:
            print(f'Detailed JSON log: {args.json_log}', file=sys.stderr)

    if args.output_format == 'json':
        print(
            render_json(
                reports,
                input_errors=[log_error] if log_error is not None else None,
            )
        )
    else:
        console = Console()
        render_grouped_rich(reports, console)
        if log_error is not None:
            console.print(log_error['msg'], style='bold red')
    if log_error or any(not report.valid for report in reports):
        return 1
    if any(report.warnings for report in reports):
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
