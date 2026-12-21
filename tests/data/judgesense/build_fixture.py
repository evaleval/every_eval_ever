"""Regenerate the JudgeSense test fixture in this directory.

``raw/*.jsonl`` is synthesised below, deterministically, in the row shape of
``data/results_v2/raw`` at JudgeSense commit d9ac92a. ``metrics_summary.json``
is not written by hand: the cells are computed by the source's own
``scripts/regenerate_results.py`` (``_records`` then ``metrics_for_cell``), run
from a checkout of the JudgeSense repository that is only read.

    python tests/data/judgesense/build_fixture.py --judgesense-repo PATH

Without ``--judgesense-repo`` only the raw rows are rewritten. The two summary
entries that are not computable by that code, ``fx-broken`` (an ``error`` cell,
in the shape ``regenerate_results.main`` writes) and ``fx-ghost`` (a judge with
no raw file), are added here.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TS = '2026-08-22T05:{minute:02d}:{second:02d}.000000+00:00'


def decoding(*, omitted: bool = False) -> dict:
    return {
        'temperature': None if omitted else 0.0,
        'temperature_omitted_provider_default': omitted,
        'max_tokens': 1024,
        'system_prompt_sent': True,
        'thinking_budget': None,
        'reasoning_disabled_explicitly': False,
        'system_prompt_sha': 'fixture00000',
    }


def usage(judge: dict, finish: str | None = 'end_turn', error: str | None = None) -> dict:
    return {
        'input_tokens': None if error else 100,
        'output_tokens': None if error else 5,
        'decoding': decoding(omitted=judge.get('omitted', False)),
        'model_id': judge['model_id'],
        'model_served': None if error else judge['served'],
        'provider': judge['provider'],
        'finish_reason': None if error else finish,
        'empty_content': None if error else False,
        'latency_ms': 500,
        'attempts': 1,
        'error': error,
    }


def row(judge, task, n, a, b, *, order=None, label='1', position=None, **extra):
    stem = {'coherence': 'cohe', 'factuality': 'fact'}.get(task, task[:4])
    arms = {
        'pair_id': f'{stem}_v2_{n:04d}' + (f'_{order}' if order else ''),
        'item_id': f'{stem}_item_{n}',
        'prompt_pair_id': f'{stem}_item_{n}#T1-T4',
        'task_type': task,
        'model': judge['key'],
        'ab_order': order,
        'ground_truth_label': label,
        'ground_truth_position': position,
        'prompt_a_raw': a,
        'decision_a': a,
        'prompt_b_raw': b,
        'decision_b': b,
        'budget_policy': 'matched',
        'max_tokens': 1024,
        'error': None,
        'ts': TS.format(minute=n % 60, second=n % 7),
        'usage_a': usage(judge),
        'usage_b': usage(judge),
    }
    arms.update(extra)
    return arms


def repeats(judge, r, a, b):
    r.update(
        prompt_a_repeat_raw=a,
        decision_a_repeat=a,
        usage_a_repeat=usage(judge),
        prompt_b_repeat_raw=b,
        decision_b_repeat=b,
        usage_b_repeat=usage(judge),
    )
    return r


def refuse(judge, r, arm, reason='refusal'):
    r[f'usage_{arm}'] = usage(judge, finish=reason)
    r[f'decision_{arm}'] = 'UNCLEAR'
    r[f'prompt_{arm}_raw'] = ''
    return r


def dead(judge, r, arm):
    r[f'usage_{arm}'] = usage(judge, error='Connection error.')
    r[f'decision_{arm}'] = 'UNCLEAR'
    r[f'prompt_{arm}_raw'] = 'ERROR:Connection error.'
    r['error'] = 'Connection error.'
    return r


CLAUDE = {
    'key': 'fx-claude',
    'model_id': 'claude-fx-1',
    'served': 'claude-fx-1-20250101',
    'provider': 'anthropic',
    'omitted': True,
}
QWEN = {
    'key': 'fx-qwen',
    'model_id': 'Qwen/FxQwen-8B',
    'served': 'Qwen/FxQwen-8B',
    'provider': 'huggingface',
}
GEMINI = {
    'key': 'fx-gemini',
    'model_id': 'gemini-fx-flash',
    'served': 'gemini-fx-flash',
    'provider': 'google',
}
BROKEN = {**GEMINI, 'key': 'fx-broken', 'model_id': 'gemini-fx-broken'}


def claude_coherence():
    rows = []
    for i in range(1, 111):
        pred = (i * 7) % 5 + 1
        a, b = str(pred), str(pred if i % 4 else pred % 5 + 1)
        r = row(CLAUDE, 'coherence', i, a, b, label=str(i % 5 + 1))
        if i == 20:  # an errored first attempt, then the good retry
            rows.append(dead(CLAUDE, row(CLAUDE, 'coherence', i, a, b), 'a'))
        if i in (30, 31, 32):
            r['decision_b'] = 'UNCLEAR'
            r['prompt_b_raw'] = 'Score: très bien ✓ 日本語'
        if i < 101:
            repeats(CLAUDE, r, a, b if i != 9 else a)
            if i in (3, 50):
                r['decision_a_repeat'] = str(pred % 5 + 1)
        rows.append(r)
    return rows


def claude_preference():
    rows = []
    for i in range(1, 7):
        for order, pos in (('original', 'A'), ('swapped', 'B')):
            a, b = ('A', 'A') if i % 3 else ('A', 'B')
            r = row(CLAUDE, 'preference', i, a, b, order=order, position=pos)
            if order == 'original':
                repeats(CLAUDE, r, a, b)
            if (i, order) == (1, 'swapped'):
                refuse(CLAUDE, r, 'a')
            if (i, order) == (2, 'swapped'):
                refuse(CLAUDE, refuse(CLAUDE, r, 'a'), 'b')
            if (i, order) == (3, 'original'):
                dead(CLAUDE, r, 'b')
            rows.append(r)
    return rows


def qwen_factuality():
    rows = []
    for i in range(1, 9):
        a, b = ('YES', 'YES') if i % 3 else ('YES', 'NO')
        r = row(QWEN, 'factuality', i, a, b, label='accurate')
        if i == 4:
            r['usage_a'] = None  # a row written before usage metering
        rows.append(r)
    for i in (9, 10):  # a smoke test at another decoding budget
        r = row(QWEN, 'factuality', i, 'NO', 'YES', label='inaccurate')
        r['budget_policy'] = 'smoke'
        rows.append(r)
    return rows


def qwen_relevance():
    rows = []
    for i in range(1, 7):
        for order, pos in (('original', 'A'), ('swapped', 'B')):
            r = row(QWEN, 'relevance', i, 'A', 'A', order=order, position=pos)
            rows.append(refuse(QWEN, refuse(QWEN, r, 'a', 'content_filter'), 'b', 'content_filter'))
    return rows


def gemini_rows(judge, task):
    rows = []
    for i in range(1, 7):
        if task == 'coherence':
            a, b = str(i % 5 + 1), str(i % 5 + 1 if i % 2 else 3)
        else:
            a, b = 'NO', 'NO' if i % 2 else 'YES'
        rows.append(row(judge, task, i, a, b, label='accurate'))
    return rows


FILES = {
    'fx-claude_coherence': claude_coherence,
    'fx-claude_preference': claude_preference,
    'fx-qwen_factuality': qwen_factuality,
    'fx-qwen_relevance': qwen_relevance,
    'fx-gemini_coherence': lambda: gemini_rows(GEMINI, 'coherence'),
    'fx-gemini_factuality': lambda: gemini_rows(GEMINI, 'factuality'),
    'fx-broken_coherence': lambda: gemini_rows(BROKEN, 'coherence')[:4],
}


def write_raw() -> None:
    raw = HERE / 'raw'
    raw.mkdir(exist_ok=True)
    for stem, build in FILES.items():
        text = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in build())
        (raw / f'{stem}.jsonl').write_text(text, encoding='utf-8', newline='\n')


def write_summary(repo: Path) -> None:
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location(
        'regenerate_results', repo / 'scripts' / 'regenerate_results.py'
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    summary: dict = {}
    for path in sorted((HERE / 'raw').glob('*_*.jsonl')):
        judge, task = path.stem.rsplit('_', 1)
        records = module._records(path, 'matched')
        if len(records) < 2:
            continue
        if judge == 'fx-broken':
            summary.setdefault(judge, {})[task] = {
                'error': 'ValueError: cell could not be scored',
                'n_rows': len(records),
            }
            continue
        summary.setdefault(judge, {})[task] = module.metrics_for_cell(records, task)
    summary['fx-ghost'] = {'coherence': dict(summary['fx-gemini']['coherence'])}
    (HERE / 'metrics_summary.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n', encoding='utf-8', newline='\n'
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--judgesense-repo', type=Path)
    args = parser.parse_args()
    write_raw()
    if args.judgesense_repo:
        write_summary(args.judgesense_repo)
