"""Mark rows a source has stopped listing.

See "Withdrawn rows" in ``README.md``. Every run converts the whole source,
published or skipped, so a row missing from a completed run's output is one
the source no longer lists.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

MISSING_RUNS_TO_WITHDRAW = 2

#: More than this share of the last run's rows gone at once is treated as a
#: broken scrape or a rename, not as withdrawals.
MAX_VANISHED_SHARE = 0.25

MARKER_DIR = 'withdrawals'


def marker_path(adapter: str) -> str:
    return f'{MARKER_DIR}/{adapter}.jsonl'


@dataclass(frozen=True)
class RowKey:
    """One result of one model in one collection, without its value."""

    collection: str
    model_id: str
    evaluation_name: str
    metric_id: str | None
    metric_name: str | None
    metric_parameters: str | None

    def sort_key(self) -> tuple[str, ...]:
        return tuple(
            '' if part is None else part
            for part in (
                self.collection,
                self.model_id,
                self.evaluation_name,
                self.metric_id,
                self.metric_name,
                self.metric_parameters,
            )
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            'collection': self.collection,
            'model_id': self.model_id,
            'evaluation_name': self.evaluation_name,
            'metric_id': self.metric_id,
            'metric_name': self.metric_name,
            'metric_parameters': (
                None
                if self.metric_parameters is None
                else json.loads(self.metric_parameters)
            ),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> 'RowKey':
        parameters = payload.get('metric_parameters')
        return cls(
            collection=payload['collection'],
            model_id=payload['model_id'],
            evaluation_name=payload['evaluation_name'],
            metric_id=payload.get('metric_id'),
            metric_name=payload.get('metric_name'),
            metric_parameters=(
                None if parameters is None else _canonical(parameters)
            ),
        )


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def row_keys(collection: str, payload: dict[str, Any]) -> tuple[RowKey, ...]:
    """Return the rows one aggregate record lists, in record order."""
    model_info = payload.get('model_info')
    model_id = model_info.get('id') if isinstance(model_info, dict) else None
    results = payload.get('evaluation_results')
    if not isinstance(model_id, str) or not isinstance(results, list):
        return ()
    keys = []
    for result in results:
        if not isinstance(result, dict):
            continue
        metric = result.get('metric_config')
        metric = metric if isinstance(metric, dict) else {}
        parameters = metric.get('metric_parameters')
        keys.append(
            RowKey(
                collection=collection,
                model_id=model_id,
                evaluation_name=str(result.get('evaluation_name')),
                metric_id=metric.get('metric_id'),
                metric_name=metric.get('metric_name'),
                metric_parameters=(
                    None if parameters is None else _canonical(parameters)
                ),
            )
        )
    return tuple(keys)


@dataclass
class TrackedRow:
    """A listed row is its key alone, so an unchanged listing is an
    unchanged ledger."""

    key: RowKey
    missing_runs: int = 0
    #: The earliest ``retrieved_timestamp`` of the first run that did not list
    #: the row. Every copy retrieved before it is one the source listed.
    missing_since: str | None = None
    #: The run date of the run that marked it withdrawn.
    withdrawn_since: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = self.key.to_dict()
        if self.missing_runs:
            payload['missing_runs'] = self.missing_runs
            payload['missing_since'] = self.missing_since
            payload['withdrawn_since'] = self.withdrawn_since
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> 'TrackedRow':
        return cls(
            key=RowKey.from_dict(payload),
            missing_runs=int(payload.get('missing_runs') or 0),
            missing_since=payload.get('missing_since'),
            withdrawn_since=payload.get('withdrawn_since'),
        )


def ledger_text(rows: dict[RowKey, TrackedRow]) -> str:
    return ''.join(
        _canonical(rows[key].to_dict()) + '\n'
        for key in sorted(rows, key=RowKey.sort_key)
    )


def parse_ledger(text: str) -> dict[RowKey, TrackedRow]:
    rows: dict[RowKey, TrackedRow] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        payload = json.loads(line)
        if not isinstance(payload, dict):
            raise ValueError(f'line {number} is not a JSON object')
        row = TrackedRow.from_dict(payload)
        rows[row.key] = row
    return rows


def markers_text(adapter: str, rows: dict[RowKey, TrackedRow]) -> str:
    """The datastore's marker file: one line per withdrawn row.

    A consumer hides a result when the record is in ``data/<collection>/``,
    its ``model_info.id`` is ``model_id``, the result's ``evaluation_name``
    and ``metric_config`` ``metric_id``, ``metric_name`` and
    ``metric_parameters`` equal the line's, and the record's
    ``retrieved_timestamp`` is before ``missing_since``. Both are Unix epoch
    seconds written as strings, so they compare as numbers.
    """
    lines = []
    for key in sorted(rows, key=RowKey.sort_key):
        row = rows[key]
        if row.withdrawn_since is None:
            continue
        lines.append(
            _canonical(
                {
                    'adapter': adapter,
                    **key.to_dict(),
                    'missing_since': row.missing_since,
                    'withdrawn_since': row.withdrawn_since,
                }
            )
            + '\n'
        )
    return ''.join(lines)


@dataclass
class Observation:
    rows: dict[RowKey, TrackedRow]
    listed: int = 0
    ambiguous: int = 0
    newly_missing: int = 0
    withdrawn: list[TrackedRow] = field(default_factory=list)
    relisted: list[TrackedRow] = field(default_factory=list)
    #: Gone when too many went at once: forgotten, not marked.
    vanished_at_once: list[RowKey] = field(default_factory=list)
    previously_listed: int = 0

    @property
    def held_back(self) -> bool:
        return bool(self.vanished_at_once)

    def to_report(self) -> dict[str, Any]:
        return {
            'listed': self.listed,
            'ambiguous': self.ambiguous,
            'previously_listed': self.previously_listed,
            'newly_missing': self.newly_missing,
            'withdrawn': [row.key.to_dict() for row in self.withdrawn],
            'relisted': [row.key.to_dict() for row in self.relisted],
            'vanished_at_once': len(self.vanished_at_once),
            'withdrawn_total': sum(
                row.withdrawn_since is not None for row in self.rows.values()
            ),
        }

    def message(self) -> str | None:
        if self.held_back:
            sample = ', '.join(
                f'{key.model_id} {key.evaluation_name}'
                for key in self.vanished_at_once[:3]
            )
            return (
                f'withdrawals: {len(self.vanished_at_once)} of '
                f'{self.previously_listed} rows the last run listed are gone '
                f'at once (more than {MAX_VANISHED_SHARE:.0%}), so none was '
                f'marked; check the source (e.g. {sample})'
            )
        parts = []
        if self.withdrawn:
            parts.append(f'{len(self.withdrawn)} row(s) marked withdrawn')
        if self.relisted:
            parts.append(f'{len(self.relisted)} withdrawn row(s) listed again')
        if self.newly_missing:
            parts.append(
                f'{self.newly_missing} row(s) missing for the first time'
            )
        return f'withdrawals: {", ".join(parts)}' if parts else None


def observe(
    previous: dict[RowKey, TrackedRow],
    listed: Iterable[RowKey],
    *,
    run_date: str,
    retrieved_at: str,
) -> Observation:
    """Fold one counted run in.

    ``retrieved_at`` is the earliest ``retrieved_timestamp`` of the run's
    records.
    """
    counts = Counter(listed)
    ambiguous = {key for key, count in counts.items() if count > 1}

    previously_listed = {
        key
        for key, row in previous.items()
        if row.missing_runs == 0 and row.withdrawn_since is None
    }
    vanished = previously_listed - counts.keys()
    held_back = bool(previously_listed) and (
        len(vanished) / len(previously_listed) > MAX_VANISHED_SHARE
    )

    observation = Observation(
        rows={},
        listed=len(counts),
        ambiguous=len(ambiguous),
        previously_listed=len(previously_listed),
    )
    for key in sorted(counts, key=RowKey.sort_key):
        before = previous.get(key)
        if before is not None and before.withdrawn_since is not None:
            observation.relisted.append(before)
        if key in ambiguous:
            continue
        observation.rows[key] = TrackedRow(key=key)

    for key in sorted(previous.keys() - counts.keys(), key=RowKey.sort_key):
        row = previous[key]
        if row.withdrawn_since is not None:
            observation.rows[key] = row
        elif held_back and key in vanished:
            observation.vanished_at_once.append(key)
        elif held_back:
            observation.rows[key] = row
        else:
            missing = row.missing_runs + 1
            withdrawn = missing >= MISSING_RUNS_TO_WITHDRAW
            updated = TrackedRow(
                key=key,
                missing_runs=missing,
                missing_since=row.missing_since or retrieved_at,
                withdrawn_since=run_date if withdrawn else None,
            )
            observation.rows[key] = updated
            if withdrawn:
                observation.withdrawn.append(updated)
            elif missing == 1:
                observation.newly_missing += 1
    return observation


__all__ = [
    'MARKER_DIR',
    'MAX_VANISHED_SHARE',
    'MISSING_RUNS_TO_WITHDRAW',
    'Observation',
    'RowKey',
    'TrackedRow',
    'ledger_text',
    'marker_path',
    'markers_text',
    'observe',
    'parse_ledger',
    'row_keys',
]
