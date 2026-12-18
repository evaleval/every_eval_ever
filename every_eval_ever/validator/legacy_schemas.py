"""Version-dispatched validation against archived immutable legacy schemas."""

from __future__ import annotations

import functools
import json
from importlib import resources
from typing import Any

from jsonschema import Draft7Validator, ValidationError
from jsonschema.exceptions import best_match

from every_eval_ever.schema import get_schema_version

_LEGACY_INSTANCE_SCHEMA_FILES: dict[str, tuple[str, str]] = {
    '0.2.2': ('0.2.2', 'instance_level_eval.schema.json'),
    'instance_level_eval_0.2.2': ('0.2.2', 'instance_level_eval.schema.json'),
    '0.3.0': ('0.3.0', 'instance_level_eval.schema.json'),
}

_LEGACY_AGGREGATE_SCHEMA_FILES: dict[str, tuple[str, str]] = {
    '0.2.2': ('0.2.2', 'eval.schema.json'),
    '0.3.0': ('0.3.0', 'eval.schema.json'),
}

LEGACY_INSTANCE_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    _LEGACY_INSTANCE_SCHEMA_FILES
)
LEGACY_AGGREGATE_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    _LEGACY_AGGREGATE_SCHEMA_FILES
)

_MAX_VALUE_REPR_LEN = 60
_MAX_ERROR_MSG_LEN = 200

__all__ = [
    'LEGACY_AGGREGATE_SCHEMA_VERSIONS',
    'LEGACY_INSTANCE_SCHEMA_VERSIONS',
    'get_legacy_aggregate_validator',
    'get_legacy_instance_validator',
    'is_legacy_aggregate_version',
    'is_legacy_instance_version',
    'validate_legacy_aggregate',
    'validate_legacy_instance_row',
]


def is_legacy_instance_version(version: Any) -> bool:
    """Return True when ``version`` names a supported pre-current instance schema."""
    if not isinstance(version, str):
        return False
    spec = _LEGACY_INSTANCE_SCHEMA_FILES.get(version)
    if spec is None:
        return False
    canonical_version, _ = spec
    current_version = get_schema_version()
    return version != current_version and canonical_version != current_version


def is_legacy_aggregate_version(version: Any) -> bool:
    """Return True when ``version`` names a supported pre-current aggregate schema."""
    if not isinstance(version, str):
        return False
    spec = _LEGACY_AGGREGATE_SCHEMA_FILES.get(version)
    if spec is None:
        return False
    canonical_version, _ = spec
    current_version = get_schema_version()
    return version != current_version and canonical_version != current_version


@functools.lru_cache(maxsize=None)
def _load_legacy_schema(version_dir: str, filename: str) -> dict[str, Any]:
    resource = resources.files('every_eval_ever.schemas').joinpath(
        'legacy', version_dir, filename
    )
    return json.loads(resource.read_text(encoding='utf-8'))


@functools.lru_cache(maxsize=None)
def _get_cached_validator(version_dir: str, filename: str) -> Draft7Validator:
    schema = _load_legacy_schema(version_dir, filename)
    return Draft7Validator(schema)


def get_legacy_instance_validator(version: str) -> Draft7Validator:
    """Return a cached Draft-07 validator for a legacy instance schema version."""
    spec = _LEGACY_INSTANCE_SCHEMA_FILES.get(version)
    if spec is None:
        raise ValueError(
            f'Unsupported legacy instance schema version: {version!r}'
        )
    return _get_cached_validator(*spec)


def get_legacy_aggregate_validator(version: str) -> Draft7Validator:
    """Return a cached Draft-07 validator for a legacy aggregate schema version."""
    spec = _LEGACY_AGGREGATE_SCHEMA_FILES.get(version)
    if spec is None:
        raise ValueError(
            f'Unsupported legacy aggregate schema version: {version!r}'
        )
    return _get_cached_validator(*spec)


def _format_loc(loc: tuple[Any, ...]) -> str:
    parts: list[str] = []
    for part in loc:
        if isinstance(part, int):
            parts.append(f'[{part}]')
        else:
            if parts:
                parts.append(f' -> {part}')
            else:
                parts.append(str(part))
    return ''.join(parts) if parts else '(root)'


def _json_type_name(value: Any) -> str:
    if value is None:
        return 'null'
    if isinstance(value, bool):
        return 'boolean'
    if isinstance(value, int):
        return 'integer'
    if isinstance(value, float):
        return 'number'
    if isinstance(value, str):
        return 'string'
    if isinstance(value, list):
        return 'array'
    if isinstance(value, dict):
        return 'object'
    return type(value).__name__


def _short_value(value: Any, max_len: int = _MAX_VALUE_REPR_LEN) -> str:
    if isinstance(value, dict):
        return f'<object with {len(value)} keys>'
    if isinstance(value, list):
        return f'<array with {len(value)} items>'
    rendered = repr(value)
    if len(rendered) > max_len:
        return f'{rendered[: max_len - 3]}...'
    return rendered


def _missing_required_property(err: ValidationError) -> str | None:
    if isinstance(err.validator_value, list):
        for prop in err.validator_value:
            if (
                isinstance(prop, str)
                and err.message == f'{prop!r} is a required property'
            ):
                return prop
    return None


def _unexpected_properties(err: ValidationError) -> list[str]:
    if not isinstance(err.instance, dict) or not isinstance(err.schema, dict):
        return []
    allowed = set(err.schema.get('properties', ()))
    return sorted(key for key in err.instance if key not in allowed)


def _format_error_message(err: ValidationError) -> str:
    keyword = err.validator
    value = err.validator_value

    if keyword == 'type':
        actual = _json_type_name(err.instance)
        if isinstance(value, list):
            expected = ' or '.join(repr(item) for item in value)
            return f'Expected type {expected}, got {actual!r}'
        return f'Expected type {value!r}, got {actual!r}'

    if keyword == 'required':
        prop = _missing_required_property(err)
        if prop is not None:
            return f'{prop!r} is a required property'

    if keyword == 'enum':
        return f'{_short_value(err.instance)} is not one of {value!r}'

    if keyword == 'const':
        return f'{_short_value(err.instance)} was expected to be {value!r}'

    if keyword == 'minimum':
        return (
            f'{_short_value(err.instance)} is less than the minimum of '
            f'{value!r}'
        )

    if keyword == 'maximum':
        return (
            f'{_short_value(err.instance)} is greater than the maximum of '
            f'{value!r}'
        )

    if keyword == 'minItems':
        return f'Array has too few items (minimum {value})'

    if keyword == 'pattern':
        return f'{_short_value(err.instance)} does not match pattern {value!r}'

    if keyword == 'not':
        if value == {'type': 'null'}:
            return 'Value must not be null'
        return (
            f'{_short_value(err.instance)} is not allowed by schema '
            f'constraint (not {value!r})'
        )

    if keyword == 'additionalProperties' and value is False:
        extras = _unexpected_properties(err)
        if extras:
            names = ', '.join(repr(key) for key in extras)
            verb = 'was' if len(extras) == 1 else 'were'
            return (
                f'Additional properties are not allowed ({names} {verb} '
                'unexpected)'
            )
        return 'Additional properties are not allowed'

    if keyword == 'oneOf':
        if not err.context:
            return 'Value matches more than one allowed schema variant'
        non_const = [sub for sub in err.context if sub.validator != 'const']
        best = best_match(non_const or err.context)
        if best is not None:
            detail = _format_error_message(best)
            sub_path = tuple(best.relative_path)
            if sub_path:
                detail = f'{_format_loc(sub_path)}: {detail}'
            return f'Value does not match any allowed schema variant ({detail})'
        return 'Value does not match any allowed schema variant'

    msg = err.message
    if len(msg) > _MAX_ERROR_MSG_LEN:
        return f'{msg[: _MAX_ERROR_MSG_LEN - 3]}...'
    return msg


def _with_line_prefix(loc: str, line_num: int | None) -> str:
    if line_num is None:
        return loc
    return f'line {line_num} -> {loc}'


def _jsonschema_error_to_dicts(
    err: ValidationError,
    *,
    line_num: int | None = None,
) -> list[dict[str, Any]]:
    base_path = tuple(err.absolute_path)

    if err.validator == 'additionalProperties' and err.validator_value is False:
        extras = _unexpected_properties(err)
        if extras:
            return [
                {
                    'loc': _with_line_prefix(
                        _format_loc((*base_path, key)), line_num
                    ),
                    'msg': (
                        'Additional properties are not allowed '
                        f'({key!r} was unexpected)'
                    ),
                    'type': 'json_schema_error',
                }
                for key in extras
            ]

    path = base_path
    if err.validator == 'required':
        prop = _missing_required_property(err)
        if prop is not None:
            path = (*base_path, prop)

    return [
        {
            'loc': _with_line_prefix(_format_loc(path), line_num),
            'msg': _format_error_message(err),
            'type': 'json_schema_error',
        }
    ]


def _validate_with_validator(
    validator: Draft7Validator,
    data: Any,
    *,
    line_num: int | None = None,
) -> list[dict[str, Any]]:
    errors: list[dict[str, Any]] = []
    for err in validator.iter_errors(data):
        errors.extend(_jsonschema_error_to_dicts(err, line_num=line_num))
    errors.sort(key=lambda item: (item['loc'], item['msg']))
    return errors


def _resolve_version(
    data: Any,
    schema_version: str | None,
    supported: frozenset[str],
    kind: str,
) -> str:
    version = schema_version
    if version is None:
        if isinstance(data, dict):
            raw_version = data.get('schema_version')
            if isinstance(raw_version, str):
                version = raw_version
    if version not in supported:
        raise ValueError(
            f'Unsupported legacy {kind} schema version: {version!r}'
        )
    return version


def validate_legacy_instance_row(
    data: Any,
    *,
    line_num: int | None = None,
    schema_version: str | None = None,
) -> list[dict[str, Any]]:
    """Validate an instance-level row against its archived legacy JSON Schema."""
    version = _resolve_version(
        data, schema_version, LEGACY_INSTANCE_SCHEMA_VERSIONS, 'instance'
    )
    validator = get_legacy_instance_validator(version)
    return _validate_with_validator(validator, data, line_num=line_num)


def validate_legacy_aggregate(
    data: Any,
    *,
    schema_version: str | None = None,
) -> list[dict[str, Any]]:
    """Validate an aggregate log against its archived legacy JSON Schema."""
    version = _resolve_version(
        data, schema_version, LEGACY_AGGREGATE_SCHEMA_VERSIONS, 'aggregate'
    )
    validator = get_legacy_aggregate_validator(version)
    return _validate_with_validator(validator, data)
