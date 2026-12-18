from importlib import import_module

convert_rows = import_module(
    'every_eval_ever.adapters.global_mmlu_lite.adapter'
).convert_rows


def _task(name, value):
    return {
        "benchmarkTaskName": name,
        "result": {
            "hasNumericResult": True,
            "numericResult": {"value": value},
        },
    }


def test_partial_task_failure_keeps_valid_model_output(tmp_path):
    row = {
        "modelVersionSlug": "openai/gpt-test",
        "modelVersionName": "GPT Test",
        "taskResults": [
            _task("valid", 0.5),
            _task("missing", None),
        ],
    }

    result = convert_rows(
        [row],
        retrieved_timestamp="1234",
        output_dir=str(tmp_path / "data" / "global-mmlu-lite"),
    )

    assert len(result.records) == 1
    assert [
        metric.evaluation_name
        for metric in result.records[0].eval_log.evaluation_results
    ] == ["valid"]
    assert len(result.failures) == 1
    assert result.failures[0].source_record == row["taskResults"][1]


def _ci_task(name, value, half_width):
    task = _task(name, value)
    task["result"]["numericResult"].update(
        {"hasConfidenceInterval": True, "confidenceInterval": half_width}
    )
    return task


def test_registry_names_absolute_intervals_and_peeled_settings(tmp_path):
    row = {
        "modelVersionSlug": "claude-opus-4-8-default",
        "modelVersionName": "Claude Opus 4.8",
        "taskResults": [
            _task("Global MMLU Lite", 0.94851),
            _ci_task("Chinese", 0.945, 0.0223),
            _task("Some New Split", 0.9),
        ],
    }

    result = convert_rows(
        [row],
        retrieved_timestamp="1234",
        output_dir=str(tmp_path / "data" / "global-mmlu-lite"),
    )

    log = result.records[0].eval_log
    assert log.model_info.id == "anthropic/claude-opus-4-8"
    assert log.model_info.developer == "anthropic"
    details = log.model_info.additional_details
    assert details["config_label"] == "default"
    assert details["raw_model_id"] == "anthropic/claude-opus-4-8-default"

    overall, chinese, other = log.evaluation_results
    assert overall.evaluation_name == "global-mmlu-lite"
    assert overall.score_details.score == 0.94851  # not rounded
    assert chinese.evaluation_name == "global-mmlu-lite-chinese"
    assert chinese.metric_config.additional_details == {
        "raw_evaluation_name": "Chinese"
    }
    interval = chinese.score_details.uncertainty.confidence_interval
    assert (interval.lower, interval.upper) == (0.9227, 0.9673)
    assert other.evaluation_name == "Some New Split"
    assert {r.metric_config.metric_id for r in log.evaluation_results} == {
        "accuracy"
    }


def test_a_model_with_no_known_developer_is_a_failure(tmp_path):
    row = {"modelVersionSlug": "mystery-model", "modelVersionName": "Mystery",
           "taskResults": [_task("Chinese", 0.5)]}

    result = convert_rows(
        [row],
        retrieved_timestamp="1234",
        output_dir=str(tmp_path / "data" / "global-mmlu-lite"),
    )

    assert result.records == []
    assert "mystery-model" in result.failures[0].reason
