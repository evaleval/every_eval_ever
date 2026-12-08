"""Tests for cited-URL provenance inference across aggregator adapters."""

from __future__ import annotations

import json

import pytest

from every_eval_ever.adapters.llm_stats import adapter as llm_stats_adapter
from every_eval_ever.adapters.paperswithcode import adapter as pwc_adapter
from every_eval_ever.helpers.provenance import (
    canonical_org,
    publisher_org_from_url,
    relationship_from_cited_urls,
)


@pytest.mark.parametrize(
    'url,expected',
    [
        ('https://www.anthropic.com/claude-haiku-5-5', 'anthropic'),
        ('https://openai.com/index/gpt-5-system-card/', 'openai'),
        ('https://deepmind.google/technologies/gemini/', 'google'),
        ('https://ai.meta.com/blog/meta-llama-3/', 'meta'),
        ('https://huggingface.co/deepseek-ai/DeepSeek-R1', 'deepseek'),
        ('https://huggingface.co/datasets/vals-ai/evals', 'vals-ai'),
        ('https://github.com/QwenLM/Qwen3', 'alibaba'),
        ('https://qwenlm.github.io/blog/qwen3/', 'alibaba'),
        ('https://artificialanalysis.ai/evaluations/gdpval-aa', 'artificial-analysis'),
        ('https://www.tbench.ai/news/terminal-bench-4-0', 'terminal-bench'),
        # Aggregators, mirrors, and editorial/paper index pages do not name the publisher.
        ('https://paperswithcode.co/paper/122987', None),
        ('https://paperswithcode.com/dataset/gdpval-aa-v2-1', None),
        ('https://llm-stats.com/models/claude-fable-5-2', None),
        ('https://api.llm-stats.com/leaderboard/benchmarks/gdpval-aa-2.1', None),
        ('https://arxiv.org/abs/2510.04374', None),
        ('https://huggingface.co/papers/2510.04374', None),
        ('', None),
        (None, None),
    ],
)
def test_publisher_org_from_url(url, expected):
    assert publisher_org_from_url(url) == expected


@pytest.mark.parametrize(
    'devs,urls,expected_rel',
    [
        # Lab blog post for its own model -> first_party
        (
            ['anthropic'],
            ['https://www.anthropic.com/claude-haiku-5-5'],
            'first_party',
        ),
        # Namespace alias matches domain (`meta-llama` <-> `ai.meta.com`)
        (
            ['meta-llama'],
            ['https://ai.meta.com/blog/llama-4/'],
            'first_party',
        ),
        # Namespace alias matches domain (`Qwen` <-> `qwen.ai`)
        (
            ['Qwen'],
            ['https://qwen.ai/blog/qwen3.8'],
            'first_party',
        ),
        # Independent leaderboard URL -> third_party
        (
            ['anthropic'],
            ['https://artificialanalysis.ai/evaluations/gdpval-aa'],
            'third_party',
        ),
        # Competitor's blog post reporting Anthropic's model -> third_party
        (
            ['anthropic'],
            ['https://openai.com/index/gpt-5-system-card/'],
            'third_party',
        ),
        # Aggregator-only or arXiv-only URLs -> other
        (
            ['anthropic'],
            [
                'https://paperswithcode.co/paper/122987',
                'https://arxiv.org/abs/2510.04374',
            ],
            'other',
        ),
        # No URLs -> other
        (['openai'], [], 'other'),
        # Unknown developer even with publisher URL -> other
        ([], ['https://openai.com/index/o3/'], 'other'),
    ],
)
def test_relationship_from_cited_urls(devs, urls, expected_rel):
    rel, _ = relationship_from_cited_urls(devs, urls)
    assert rel == expected_rel


def test_canonical_org_aliases():
    assert canonical_org('meta-llama') == 'meta'
    assert canonical_org('Qwen') == 'alibaba'
    assert canonical_org('zai-org') == 'zhipu'
    assert canonical_org('mistralai') == 'mistral'
    assert canonical_org('unknown') is None


def test_pwc_splits_model_logs_by_cited_url_relationship():
    datasets = {
        '1': {
            'id': '1',
            'name': 'GDPval-AA v2.1',
            'slug': 'gdpval-aa-v2-1',
            'url': 'https://artificialanalysis.ai/evaluations/gdpval-aa',
        },
        '2': {
            'id': '2',
            'name': 'Terminal-Bench 4.0',
            'slug': 'terminal-bench-4-0',
            'url': 'https://www.tbench.ai/news/terminal-bench-4-0',
        },
        '3': {
            'id': '3',
            'name': 'MMLU',
            'slug': 'mmlu',
            'url': None,
        },
    }
    tasks = {'1': {'id': '1', 'slug': 'agents'}}
    papers = {
        # Self-reported Anthropic blog post
        '10': {
            'id': '10',
            'title': 'Introducing Claude Haiku 5.5',
            'source_url': 'https://www.anthropic.com/claude-haiku-5-5',
            'arxiv_id': None,
        },
        # Independent benchmark release
        '11': {
            'id': '11',
            'title': 'Terminal-Bench 4.0',
            'source_url': 'https://www.tbench.ai/news/terminal-bench-4-0',
            'arxiv_id': None,
        },
        # Unattributed arXiv-only paper
        '12': {
            'id': '12',
            'title': 'Some arXiv paper',
            'source_url': 'https://arxiv.org/abs/2510.04374',
            'arxiv_id': '2510.04374',
        },
    }
    evaluations = [
        {
            'id': '100',
            'dataset_id': '1',
            'task_id': '1',
            'paper_id': '10',
            'model_name': 'Claude Haiku 5.5',
            'hf_model_url': None,
            'metrics': json.dumps({'Elo': '1620'}),
            'external': 'f',
            'external_source_url': None,
            'source_url': 'https://paperswithcode.co/paper/122987',
            'is_open': 'f',
            'evaluated_on': '2026-11-14',
        },
        {
            'id': '101',
            'dataset_id': '2',
            'task_id': '1',
            'paper_id': '11',
            'model_name': 'Claude Haiku 5.5',
            'hf_model_url': None,
            'metrics': json.dumps({'Accuracy': '62.5'}),
            'external': 't',
            'external_source_url': 'https://www.tbench.ai/news/terminal-bench-4-0',
            'source_url': 'https://paperswithcode.co/paper/122988',
            'is_open': 'f',
            'evaluated_on': '2026-11-14',
        },
        {
            'id': '102',
            'dataset_id': '3',
            'task_id': '1',
            'paper_id': '12',
            'model_name': 'Claude Haiku 5.5',
            'hf_model_url': None,
            'metrics': json.dumps({'Accuracy': '81.0'}),
            'external': 'f',
            'external_source_url': None,
            'source_url': 'https://paperswithcode.co/paper/122989',
            'is_open': 'f',
            'evaluated_on': '2026-11-14',
        },
    ]
    resolver = pwc_adapter.MetricResolver(pwc_directions={})
    res = pwc_adapter.build_logs(
        evaluations=evaluations,
        datasets_by_id=datasets,
        tasks_by_id=tasks,
        resolver=resolver,
        metric_ranges={'Elo': (1000.0, 2000.0), 'Accuracy': (0.0, 100.0)},
        metric_meta={},
        papers_by_id=papers,
        dump_version='20261129',
        retrieved_ts='1796000000',
    )

    by_rel = {
        b.log.source_metadata.evaluator_relationship.value: b.log
        for b in res.records
    }
    assert set(by_rel) == {'first_party', 'third_party', 'other'}
    assert by_rel['first_party'].evaluation_id.startswith(
        'paperswithcode/first_party/'
    )
    assert by_rel['third_party'].evaluation_id.startswith(
        'paperswithcode/third_party/'
    )
    assert by_rel['other'].evaluation_id.startswith('paperswithcode/other/')
    assert (
        by_rel['first_party']
        .evaluation_results[0]
        .score_details.details['inferred_evaluator_relationship']
        == 'first_party'
    )


def test_llm_stats_does_not_mark_uncited_self_reported_scores_first_party():
    model = {
        'id': 'minimax-m2',
        'name': 'MiniMax M2',
        'organization_id': 'minimax',
        'organization_name': 'MiniMax',
    }
    # No publisher URL -> `other`, even when `self_reported` is true.
    assert (
        llm_stats_adapter.relationship_from_score(
            {'self_reported': True, 'score': 0.72},
            model,
        )
        == 'other'
    )
    # Aggregator self-URL only -> `other`.
    assert (
        llm_stats_adapter.relationship_from_score(
            {
                'self_reported': True,
                'source_url': 'https://llm-stats.com/models/minimax-m2',
                'score': 0.72,
            },
            model,
        )
        == 'other'
    )
    # Model developer's own domain -> `first_party`.
    assert (
        llm_stats_adapter.relationship_from_score(
            {
                'self_reported': True,
                'self_reported_source': 'https://www.minimax.io/news/minimax-m2',
                'score': 0.72,
            },
            model,
        )
        == 'first_party'
    )
    # Independent leaderboard URL -> `third_party`.
    assert (
        llm_stats_adapter.relationship_from_score(
            {
                'self_reported': True,
                'self_reported_source': 'https://vals.ai/benchmarks/programbench',
                'score': 0.72,
            },
            model,
        )
        == 'third_party'
    )
