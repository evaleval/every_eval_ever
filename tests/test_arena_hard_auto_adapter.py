"""Offline fixture tests for the Arena-Hard-Auto adapter."""

from __future__ import annotations

import json
from pathlib import Path

from every_eval_ever.adapters.arena_hard_auto import adapter
from every_eval_ever.helpers import save_evaluation_logs
from every_eval_ever.validator import validate_file

SAMPLE_V01_CSV = """model,score,rating_q025,rating_q975,CI,avg_tokens,date
gpt-4-turbo-2024-04-09,82.63,80.75,84.6,"(-1.88, +1.97)",662.0,2024-07-31
"""

SAMPLE_README = """
## Leaderboard
### Arena-Hard-v2.0-Preview

Hard Prompt, Style Control, and Gemini-2.5 as Judge **(Official Configuration)**:
```console
                                      Model  Scores (%)         CI (%)
0                             o3-2025-04-16        85.9  (-0.8 / +0.9)
```

Hard Prompt, Style Control, and GPT-4.1 as Judge **(If prefer OpenAI API)**
```console
                                      Model  Scores (%)         CI (%)
0                             o3-2025-04-16        87.0  (-1.0 / +1.0)
```

Creative Writing, Ensemble GPT-4.1 and Gemini 2.5 as Judges **(Best Configuration for Creative Writing)**
```console
                                      Model  Scores (%)         CI (%)
0                             o3-2025-04-16        88.8  (-1.1 / +1.0)
1                                  s1.1-32B         8.2  (-0.9 / +0.
```
"""

SAMPLE_PROMPT = '<|User Prompt|>\n{QUESTION}\n<|Assistant A|>\n{ANSWER_A}\n<|Assistant B|>\n{ANSWER_B}'


def _sample_snapshot() -> dict:
    return {
        'commit': adapter.DEFAULT_COMMIT,
        'v01_csv': SAMPLE_V01_CSV,
        'readme': SAMPLE_README,
        'v01_prompt_template': SAMPLE_PROMPT,
        'v20_prompt_template': SAMPLE_PROMPT,
    }


def test_convert_snapshot_separates_judges_and_handles_truncated_ci(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / 'data' / 'arena-hard-auto'
    result = adapter.convert_snapshot(
        _sample_snapshot(),
        output_dir,
        '1760000000.0',
        resolve=False,
    )
    assert result.total_records == 5
    assert len(result.failures) == 0
    assert len(result.records) == 3

    paths = save_evaluation_logs(result.records)
    by_name = {}
    for path in paths:
        report = validate_file(
            path,
            repo_path=path.relative_to(tmp_path).as_posix(),
            run_semantic_checks=True,
        )
        assert report.valid, f'validation errors: {report.errors}'
        assert report.errors == []
        assert report.warnings == []
        payload = json.loads(path.read_text(encoding='utf-8'))
        by_name[payload['model_info']['name']] = payload

    o3 = by_name['o3-2025-04-16']
    eval_names = {r['evaluation_name'] for r in o3['evaluation_results']}
    assert eval_names == {
        'arena-hard-v2.hard_prompt.gemini-2.5',
        'arena-hard-v2.hard_prompt.gpt-4.1',
        'arena-hard-v2.creative_writing.ensemble',
    }
    cw = next(
        r for r in o3['evaluation_results']
        if r['evaluation_name'] == 'arena-hard-v2.creative_writing.ensemble'
    )
    assert len(cw['metric_config']['llm_scoring']['judges']) == 2
    assert cw['metric_config']['llm_scoring']['aggregation_method'] == 'average'

    # Upstream truncated CI leaves confidence_interval unset without crashing.
    s11 = by_name['s1.1-32B']
    res = s11['evaluation_results'][0]
    assert res['score_details']['score'] == 8.2
    assert res['score_details']['uncertainty'].get('confidence_interval') is None
    assert res['score_details']['details']['source_ci_text'] == '(-0.9 / +0.'


def test_convert_snapshot_reports_invalid_score_as_failure(tmp_path: Path) -> None:
    snap = _sample_snapshot()
    snap['v01_csv'] = SAMPLE_V01_CSV.replace('82.63', '150.0')
    result = adapter.convert_snapshot(
        snap,
        tmp_path / 'data' / 'arena-hard-auto',
        '1760000000.0',
        resolve=False,
    )
    assert len(result.failures) == 1
    assert 'outside [0, 100]' in result.failures[0].reason
