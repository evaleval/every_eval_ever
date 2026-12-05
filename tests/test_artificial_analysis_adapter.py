import json

import pytest

from every_eval_ever.adapters.artificial_analysis import adapter
from every_eval_ever.adapters.artificial_analysis.adapter import (
    convert_models,
    merge_site_scores,
)


def _model(name, creator, evaluations=None, **sections):
    return {
        'id': name,
        'name': name,
        'slug': name,
        'model_creator': {'id': f'{creator}-id', 'name': creator},
        'evaluations': evaluations or {},
        **sections,
    }


def _page(text):
    """A page whose Next.js flight data is ``text``, split over two chunks."""
    half = len(text) // 2
    return ''.join(
        f'<script>self.__next_f.push([1,{json.dumps(part)}])</script>'
        for part in (text[:half], text[half:])
    )


def _convert(models, tmp_path):
    return convert_models(
        models,
        {},
        tmp_path / 'data' / 'artificial-analysis-llms',
        '1234',
    )


def test_bad_metric_keeps_model_with_other_valid_metrics(tmp_path):
    valid = _model(
        'model-a',
        'Creator',
        {'artificial_analysis_intelligence_index': 50},
        pricing={'price_1m_input_tokens': 'not-a-price'},
    )

    result = _convert([valid], tmp_path)

    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert [
        metric.evaluation_result_id
        for metric in result.records[0].eval_log.evaluation_results
    ] == ['artificial_analysis.artificial_analysis_intelligence_index']


def test_model_without_any_values_is_excluded_not_failed(tmp_path):
    empty = _model(
        'old-model',
        'Creator',
        {'artificial_analysis_intelligence_index': None},
        pricing={'price_1m_input_tokens': None},
    )
    scored = _model(
        'model-a', 'Creator', {'artificial_analysis_intelligence_index': 50}
    )

    result = _convert([empty, scored], tmp_path)

    assert not result.failures
    assert len(result.records) == 1
    assert [e.source_record for e in result.exclusions] == [
        {'id': 'old-model', 'name': 'old-model'}
    ]
    log = result.records[0].eval_log
    assert log.source_metadata.source_name == (
        'Artificial Analysis LLM API and website'
    )


def test_bad_identity_does_not_discard_other_models(tmp_path):
    good = _model(
        'model-a', 'Creator', {'artificial_analysis_intelligence_index': 50}
    )
    bad = _model('model-b', '', {'artificial_analysis_intelligence_index': 25})

    result = _convert([good, bad], tmp_path)

    assert len(result.records) == 1
    assert len(result.failures) == 1
    assert result.failures[0].source_record == bad


@pytest.mark.parametrize(
    ('site_key', 'name', 'value'),
    [
        ('gpqa-diamond', 'gpqa', 0.748),
        ('scicode', 'scicode', 0.399),
        ('artificial-analysis-long-context-reasoning', 'lcr', 0.307),
        ('terminalbench-hard', 'terminalbench_hard', 0.440),
        ('critpt', 'critpt', 0.317),
        ('critpt-v2-hard', 'critpt_v2_hard', 0.68),
    ],
)
def test_leaderboard_scores_map_to_evaluations(tmp_path, site_key, name, value):
    model = _model('model-a', 'Creator', site_scores={site_key: value})

    result = _convert([model], tmp_path)

    assert not result.failures
    (metric,) = result.records[0].eval_log.evaluation_results
    assert metric.evaluation_name == f'artificial_analysis.{name}'
    assert metric.score_details.score == value
    assert metric.score_details.additional_details['raw_value_field'] == (
        f'site_scores.{site_key}'
    )
    assert metric.source_data.url == [adapter.LEADERBOARD_URL]
    assert metric.metric_config.min_score == 0
    assert metric.metric_config.max_score == 1


def test_critpt_v2_comes_from_its_evaluation_page(tmp_path):
    model = _model(
        'model-a', 'Creator', site_critpt_v2={'critptAgentic': 0.817}
    )

    result = _convert([model], tmp_path)

    (metric,) = result.records[0].eval_log.evaluation_results
    assert metric.evaluation_name == 'artificial_analysis.critpt_v2'
    assert metric.score_details.score == 0.817
    assert metric.source_data.url == [adapter.CRITPT_V2_URL]


def test_missing_scores_do_not_generate_results(tmp_path):
    model = _model(
        'model-a',
        'Creator',
        {'artificial_analysis_intelligence_index': 50},
        site_scores={'gpqa-diamond': None, 'critpt': None},
        performance={'median_output_tokens_per_second': None},
    )

    result = _convert([model], tmp_path)

    assert not result.failures
    assert [
        r.evaluation_name for r in result.records[0].eval_log.evaluation_results
    ] == ['artificial_analysis.artificial_analysis_intelligence_index']


def test_parse_leaderboard_models_reads_initial_models():
    rows = [{'id': 'm1', 'name': 'M1', 'scores': {'critpt': 0.3}}]
    page = _page(f'["$","$L4c",null,{{"initialModels":{json.dumps(rows)}}}]')

    assert adapter.parse_leaderboard_models(page) == rows


@pytest.mark.parametrize(
    'text',
    ['{"somethingElse":[]}', '{"initialModels":[]}', '{"initialModels":[{}]}'],
)
def test_leaderboard_shape_drift_fails_closed(text):
    with pytest.raises(ValueError):
        adapter.parse_leaderboard_models(_page(text))


def test_parse_critpt_v2_models_reads_model_rows():
    model_id = '593f2d23-247b-41c9-a679-cebd225f0a9a'
    row = {
        'id': model_id,
        'slug': 'm1',
        'critpt': 0.35,
        'critptAgentic': 0.86,
        'critptAgenticHard': 0.76,
    }
    page = _page(f'[{json.dumps(row, separators=(",", ":"))}]')

    assert adapter.parse_critpt_v2_models(page) == {
        model_id: {'critptAgentic': 0.86}
    }
    with pytest.raises(ValueError):
        adapter.parse_critpt_v2_models(_page('[]'))


def test_site_scores_join_on_model_id_and_report_unmatched():
    models = [_model('m1', 'Creator')]
    site = {
        'leaderboard_models': [
            {'id': 'm1', 'name': 'M1', 'scores': {'critpt': 0.3}},
            {'id': 'site-only', 'name': 'Site only', 'scores': {}},
        ],
        'critpt_v2': {'m1': {'critptAgentic': 0.8}},
    }

    merged, exclusions = merge_site_scores(models, site)

    assert merged[0]['site_scores'] == {'critpt': 0.3}
    assert merged[0]['site_critpt_v2'] == {'critptAgentic': 0.8}
    assert 'site_scores' not in models[0]
    assert [e.source_record for e in exclusions] == [
        {'id': 'site-only', 'name': 'Site only'}
    ]


def test_fetch_payload_follows_pagination(monkeypatch):
    pages = {
        1: {
            'tier': 'free',
            'intelligence_index_version': '5',
            'pagination': {'has_more': True},
            'data': [_model('m1', 'C')],
        },
        2: {'pagination': {'has_more': False}, 'data': [_model('m2', 'C')]},
    }
    urls = []

    def fake_fetch_json(url, headers=None):
        urls.append(url)
        assert headers == {'x-api-key': 'key'}
        return pages[int(url.rsplit('=', 1)[1])]

    monkeypatch.setattr(adapter, 'fetch_json', fake_fetch_json)

    payload = adapter.fetch_payload('key')

    assert urls == [
        f'{adapter.SOURCE_URL}?page=1',
        f'{adapter.SOURCE_URL}?page=2',
    ]
    assert [m['id'] for m in payload['data']] == ['m1', 'm2']
    assert payload['intelligence_index_version'] == '5'
    assert payload['pages_fetched'] == 2


def test_site_page_errors_are_returned_not_raised(monkeypatch):
    def fake_fetch_text(url):
        raise RuntimeError(f'down: {url}')

    monkeypatch.setattr(adapter, 'fetch_text', fake_fetch_text)

    site = adapter.fetch_site()

    assert [error['url'] for error in site['errors']] == [
        adapter.LEADERBOARD_URL,
        adapter.CRITPT_V2_URL,
    ]
    assert 'leaderboard_models' not in site


def test_zero_price_and_speed_are_skipped_as_unreported(tmp_path):
    model = _model(
        'model-a',
        'Creator',
        {'artificial_analysis_intelligence_index': 50},
        site_scores={'critpt': 0.0},
        pricing={'price_1m_input_tokens': 0.0, 'price_1m_output_tokens': 2.5},
        performance={
            'median_output_tokens_per_second': 0.0,
            'median_time_to_first_token_seconds': 0,
        },
    )

    result = _convert([model], tmp_path)

    assert not result.failures
    names = [
        r.evaluation_name for r in result.records[0].eval_log.evaluation_results
    ]
    assert names == [
        'artificial_analysis.artificial_analysis_intelligence_index',
        'artificial_analysis.critpt',
        'artificial_analysis.price_1m_output_tokens',
    ]
    assert sorted(
        e.source_ref.rsplit(' ', 1)[1] for e in result.exclusions
    ) == [
        'performance.median_output_tokens_per_second',
        'performance.median_time_to_first_token_seconds',
        'pricing.price_1m_input_tokens',
    ]


def test_model_with_only_unreported_zeros_is_excluded(tmp_path):
    model = _model(
        'model-a',
        'Creator',
        pricing={'price_1m_input_tokens': 0.0},
        performance={'median_output_tokens_per_second': 0.0},
    )

    result = _convert([model], tmp_path)

    assert not result.records
    assert not result.failures
    assert [e.source_record for e in result.exclusions] == [
        {'id': 'model-a', 'name': 'model-a'}
    ]


def test_indexes_are_bounded_zero_to_one_hundred(tmp_path):
    model = _model(
        'model-a', 'Creator', {'artificial_analysis_intelligence_index': 50}
    )

    (metric,) = (
        _convert([model], tmp_path).records[0].eval_log.evaluation_results
    )

    assert metric.metric_config.min_score == 0
    assert metric.metric_config.max_score == 100
    assert metric.metric_config.additional_details['bound_strategy'] == 'fixed'


@pytest.mark.parametrize(
    ('slug', 'name', 'model_id', 'settings'),
    [
        # The default tier is absent from the slug but stated in the name.
        (
            'gpt-oss-120b',
            'gpt-oss-120b (high)',
            'gpt-oss-120b',
            {'reasoning_effort': 'high'},
        ),
        (
            'gpt-oss-120b-low',
            'gpt-oss-120b (Low)',
            'gpt-oss-120b',
            {'reasoning_effort': 'low'},
        ),
        (
            'claude-sonnet-4-6-non-reasoning-low-effort',
            'Claude Sonnet 4.6 (Non-reasoning, Low Effort)',
            'claude-sonnet-4-6',
            {'reasoning': 'false', 'reasoning_effort': 'low'},
        ),
        (
            'claude-opus-5-5-low',
            'Claude Opus 5.5 (Low, Default Fallback)',
            'claude-opus-5-5',
            {'reasoning_effort': 'low'},
        ),
        (
            'nova-2-0-lite-reasoning-medium',
            'Nova 2.0 Lite (Medium)',
            'nova-2-0-lite',
            {'reasoning': 'true', 'reasoning_effort': 'medium'},
        ),
        (
            'grok-4-3-non-reasoning',
            'Grok 4.3 (Non-reasoning)',
            'grok-4-3',
            {'reasoning': 'false'},
        ),
        # Shipped product names keep their tail.
        (
            'grok-4-fast-reasoning',
            'Grok 4 Fast (Reasoning)',
            'grok-4-fast-reasoning',
            {'reasoning': 'true'},
        ),
        (
            'grok-3-mini-reasoning',
            'Grok 3 mini Reasoning (High)',
            'grok-3-mini-reasoning',
            {'reasoning_effort': 'high'},
        ),
        ('qwen3-max', 'Qwen3 Max', 'qwen3-max', {}),
        ('kimi-k2-thinking', 'Kimi K2 Thinking', 'kimi-k2-thinking', {}),
        ('magistral-medium', 'Magistral Medium 1', 'magistral-medium', {}),
        (
            'command-r-plus-04-2024',
            "Command-R+ (Apr '24)",
            'command-r-plus-04-2024',
            {},
        ),
    ],
)
def test_run_settings_move_from_the_slug_to_additional_details(
    tmp_path, slug, name, model_id, settings
):
    model = {
        **_model(slug, 'OpenAI', {'artificial_analysis_intelligence_index': 1}),
        'name': name,
    }

    output = _convert([model], tmp_path).records[0]
    info = output.eval_log.model_info

    assert info.id == f'openai/{model_id}'
    assert output.model_name == model_id
    assert {
        k: v for k, v in info.additional_details.items() if k in settings
    } == settings
    assert not set(adapter.SETTING_KEYS) - set(settings) & set(
        info.additional_details
    )
    assert info.additional_details['raw_model_slug'] == slug
    assert output.eval_log.evaluation_id.split('/')[2] == slug


@pytest.mark.parametrize(
    ('creator', 'developer'),
    [
        ({'name': 'Amazon', 'slug': 'aws'}, 'amazon'),
        ({'name': 'Amazon'}, 'amazon'),
        ({'name': 'Microsoft', 'slug': 'azure'}, 'microsoft'),
        ({'name': 'Kimi', 'slug': 'kimi'}, 'moonshotai'),
        ({'name': 'Z AI'}, 'zai'),
        ({'name': 'Mistral', 'slug': 'mistral'}, 'mistralai'),
        # Not in the registry: the slugged creator name, whatever the slug.
        (
            {'name': 'Multiverse Computing', 'slug': 'multiversecomputing'},
            'multiverse-computing',
        ),
        ({'name': 'Multiverse Computing'}, 'multiverse-computing'),
    ],
)
def test_developer_is_the_registry_org_of_the_creator(
    tmp_path, creator, developer
):
    model = _model('m-1', 'x', {'artificial_analysis_intelligence_index': 1})
    model['model_creator'] = {'id': 'c-1', **creator}

    output = _convert([model], tmp_path).records[0]
    info = output.eval_log.model_info

    assert info.developer == developer
    assert info.id == f'{developer}/m-1'
    assert output.developer == developer
