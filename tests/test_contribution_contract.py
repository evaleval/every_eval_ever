"""What every adapter and converter in the tree must satisfy to be merged.

These read the source tree rather than run any one producer, so a new adapter
or converter is held to them without anyone adding it to a list.
"""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

import pytest
from pydantic import BaseModel

import every_eval_ever
from every_eval_ever import eval_types, instance_level_types, trajectory_types

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = Path(every_eval_ever.__file__).resolve().parent
TESTS_DIR = REPO_ROOT / 'tests'
GENERATED_MODULES = (eval_types, instance_level_types, trajectory_types)
GENERATED_FILES = {Path(module.__file__).resolve() for module in GENERATED_MODULES}
SCHEMA_MODELS: dict[str, dict[str, type[BaseModel]]] = {
    module.__name__: {
        name: value
        for name, value in vars(module).items()
        if inspect.isclass(value)
        and issubclass(value, BaseModel)
        and value.__module__ == module.__name__
    }
    for module in GENERATED_MODULES
}
# `make_evaluation_log` predates per-result source_data and has no callers.
KNOWN_STALE_KEYWORDS = {
    ('every_eval_ever/helpers/schema.py', 'EvaluationLog', 'source_data'),
}
_VERSION_LITERAL = re.compile(r'^\d+\.\d+\.\d+$')


def producer_packages(kind: str) -> list[str]:
    """Return the adapter or converter packages that ship an adapter module."""
    return sorted(
        path.parent.name
        for path in (PACKAGE_ROOT / kind).glob('*/adapter.py')
        if path.parent.name != 'common'
    )


def _test_module_sources() -> dict[str, str]:
    return {
        path.name: path.read_text(encoding='utf-8')
        for path in TESTS_DIR.glob('test_*.py')
    }


PRODUCERS = [
    (kind, name)
    for kind in ('adapters', 'converters')
    for name in producer_packages(kind)
]


@pytest.mark.parametrize(
    ('kind', 'name'), PRODUCERS, ids=[f'{kind}.{name}' for kind, name in PRODUCERS]
)
def test_every_adapter_and_converter_is_imported_by_a_test(kind, name):
    imported = re.compile(
        rf'every_eval_ever\.{kind}\.{name}\b'
        rf'|from every_eval_ever\.{kind} import [^\n]*\b{name}\b'
    )
    covering = [
        filename
        for filename, source in _test_module_sources().items()
        if imported.search(source)
    ]

    assert covering, (
        f'no module under tests/ imports every_eval_ever.{kind}.{name}. Add '
        f'an offline, fixture-based tests/test_{name}_adapter.py so the '
        'adapter is exercised in CI.'
    )


def python_sources() -> list[Path]:
    return [
        path
        for path in sorted(PACKAGE_ROOT.rglob('*.py'))
        if path.resolve() not in GENERATED_FILES
    ]


def imported_schema_models(tree: ast.Module) -> dict[str, type[BaseModel]]:
    """Map the names a module imports from the generated types to their models."""
    models: dict[str, type[BaseModel]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in SCHEMA_MODELS:
            for alias in node.names:
                model = SCHEMA_MODELS[node.module].get(alias.name)
                if model is not None:
                    models[alias.asname or alias.name] = model
    return models


def test_schema_models_are_only_built_with_fields_the_schema_defines():
    """A keyword the schema lacks is dropped silently, losing the data.

    Most generated models allow extra keys, so `ScoreDetails(details=...)`
    validates and discards the value; nothing downstream reports it.
    """
    unknown: list[str] = []
    for path in python_sources():
        tree = ast.parse(path.read_text(encoding='utf-8'))
        models = imported_schema_models(tree)
        relative = path.relative_to(REPO_ROOT).as_posix()
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in models
            ):
                continue
            model = models[node.func.id]
            fields = set(model.model_fields) | {
                field.alias
                for field in model.model_fields.values()
                if field.alias
            }
            for keyword in node.keywords:
                if (
                    keyword.arg is not None
                    and keyword.arg not in fields
                    and (relative, model.__name__, keyword.arg)
                    not in KNOWN_STALE_KEYWORDS
                ):
                    unknown.append(
                        f'{relative}:{keyword.value.lineno}: '
                        f'{model.__name__}({keyword.arg}=...)'
                    )

    assert not unknown, (
        'these calls pass a keyword that is not a field of the schema model, '
        'so its value never reaches the record:\n' + '\n'.join(unknown)
    )


def test_no_adapter_or_converter_hard_codes_a_schema_version():
    """Records carry the bundled schema's version, not a literal that goes stale."""
    hard_coded: list[str] = []
    for kind in ('adapters', 'converters'):
        for path in sorted((PACKAGE_ROOT / kind).rglob('*.py')):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            relative = path.relative_to(REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                values: list[ast.expr] = []
                if isinstance(node, ast.Call):
                    values = [
                        keyword.value
                        for keyword in node.keywords
                        if keyword.arg == 'schema_version'
                    ]
                elif isinstance(node, ast.Dict):
                    values = [
                        value
                        for key, value in zip(node.keys, node.values)
                        if isinstance(key, ast.Constant)
                        and key.value == 'schema_version'
                    ]
                hard_coded.extend(
                    f'{relative}:{value.lineno}: {value.value!r}'
                    for value in values
                    if isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                    and _VERSION_LITERAL.match(value.value)
                )

    assert not hard_coded, (
        'use every_eval_ever.helpers.SCHEMA_VERSION (adapters) or '
        'every_eval_ever.converters.SCHEMA_VERSION (converters) instead of a '
        'literal schema_version:\n' + '\n'.join(hard_coded)
    )
