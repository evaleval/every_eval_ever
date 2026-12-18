from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from every_eval_ever.adapters.last_translation_benchmark import adapter
from every_eval_ever.adapters.last_translation_benchmark.ltb_constants import (
    BENCHMARK_NAME,
    DATASET_VERSION,
    METRIC_PASS_RATE,
    METRIC_RULE_PASS_RATE,
)
from every_eval_ever.adapters.last_translation_benchmark.ltb_instance_level import (
    sample_hash,
)
from every_eval_ever.helpers import SCHEMA_VERSION
from every_eval_ever.helpers.io import SourceRecordsError
from every_eval_ever.validate import validate_file


def _fixture_examples() -> list[dict]:
    return [
        {
            "id": 1,
            "source_lang": "English",
            "target_lang": "German",
            "source_lang_iso": "eng",
            "target_lang_iso": "deu",
            "source_text": "Break a leg!",
            "source_instructions": "Keep the idiomatic meaning.",
            "verification_rules": [
                "Translates the idiom rather than literally",
                "Natural German phrasing",
            ],
            "tags": ["LTBv1", "LTBv1-eval"],
            "linguistics": ["idiom"],
            "translations": [
                {
                    "model": "Gemini 3.1 Pro",
                    "translation": "Hals- und Beinbruch!",
                    "verified": [True, True],
                },
                {
                    "model": "Command A",
                    "translation": "Viel Glück!",
                    "verified": [True, True],
                },
                {
                    "model": "Cohere Command A",
                    "translation": "Brich dir ein Bein!",
                    "verified": [False, False],
                },
                {
                    "model": "Tower+",
                    "translation": "Hals- und Beinbruch!",
                    "verified": [True, True],
                },
                {
                    "model": "HY-MT2",
                    "translation": "Viel Erfolg!",
                    "verified": [True, True],
                },
                {
                    "model": "Command A Translate",
                    "translation": "Viel Glück!",
                    "verified": [True, True],
                },
                {
                    "model": "GemmaX2-28-9B",
                    "translation": "Hals- und Beinbruch!",
                    "verified": [True, True],
                },
                {
                    "model": "Google Translate",
                    "translation": "Hals- und Beinbruch!",
                    "verified": [True, False],
                },
                {
                    "model": "Lara",
                    "translation": "Hals- und Beinbruch!",
                    "verified": [False, True],
                },
                {
                    "model": "human",
                    "translation": "Hals- und Beinbruch!",
                    "verified": [True, True],
                },
                {
                    "model": "SKIP: debug",
                    "translation": "ignored",
                    "verified": [True, True],
                },
            ],
        },
        {
            "id": 2,
            "source_lang": "English",
            "target_lang": "German",
            "source_lang_iso": "eng",
            "target_lang_iso": "deu",
            "source_text": "Cold turkey",
            "verification_rules": [
                "Conveys abrupt cessation",
                "Avoids poultry literalism",
            ],
            "tags": ["LTBv1", "LTBv1-eval"],
            "translations": [
                {
                    "model": "Gemini 3.1 Pro",
                    "translation": "Kalter Entzug",
                    "verified": [True, False],
                },
                {
                    "model": "Cohere Command A",
                    "translation": "Von heute auf morgen",
                    "verified": [True, False],
                },
                {
                    "model": "Deepseek V4 Pro",
                    "translation": "Kalter Entzug",
                    "verified": [True, True],
                },
            ],
        },
        {
            "id": 3,
            "source_lang": "English",
            "target_lang": "French",
            "source_lang_iso": "eng",
            "target_lang_iso": "fra",
            "source_text": "Once in a blue moon",
            "verification_rules": [
                "Conveys rarity",
                "Natural French",
            ],
            "tags": ["LTBv1"],
            "translations": [
                {
                    "model": "Gemini 3.1 Pro",
                    "translation": None,
                    "verified": [False, False],
                },
                {
                    "model": "Deepseek V4 Pro",
                    "translation": "Tous les trente-six du mois",
                    "verified": [False, True],
                },
            ],
        },
    ]


def _validate_with_semantics(path: Path, data_root: Path):
    from every_eval_ever import io as eee_io

    repo_root = data_root.parent
    repo_path = path.relative_to(repo_root).as_posix()
    available = frozenset(
        candidate.relative_to(repo_root).as_posix()
        for subdir in (repo_root / "data", repo_root / "flat" / "objects")
        if subdir.is_dir()
        for candidate in eee_io.iter_eee_results([subdir])
    )
    aggregates_by_run_uuid: dict[str, list[str]] = {}
    for agg in eee_io.iter_eee_results([repo_root / "data"]):
        if eee_io.is_eee_result(agg) == "aggregate":
            data = json.loads(eee_io.read_eee_text(agg))
            run_uuid = data.get("run_uuid")
            if isinstance(run_uuid, str):
                aggregates_by_run_uuid.setdefault(run_uuid, []).append(
                    agg.relative_to(repo_root).as_posix()
                )

    def reader(repo_file: str) -> str:
        return eee_io.read_eee_text(repo_root / repo_file)

    def hasher(repo_file: str) -> str:
        return hashlib.sha256((repo_root / repo_file).read_bytes()).hexdigest()

    return validate_file(
        path,
        repo_path=repo_path,
        available_files=available,
        read_repo_file=reader,
        hash_repo_file=hasher,
        aggregates_by_run_uuid=aggregates_by_run_uuid,
        run_semantic_checks=True,
    )


def test_scoring_all_rule_vs_rule_level_and_aggregation_levels():
    bundles, result, _ = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1700000000.000000",
        min_examples=1,
        min_pair_size=1,
        only_models=["Gemini 3.1 Pro"],
        registry_resolve=False,
    )

    assert not result.failures
    assert len(bundles) == 1
    log, _, instances = bundles[0]

    assert log.schema_version == SCHEMA_VERSION
    assert log.evaluation_id == f"{BENCHMARK_NAME}/{DATASET_VERSION}/gemini-3.1-pro"

    by_id = {r.evaluation_result_id: r for r in log.evaluation_results}

    # LTBv1: ex1=[T,T] (pass), ex2=[T,F] (fail), ex3=None/[F,F] (fail)
    # Example pass rate = 1/3; rule pass rate = 3/6 = 0.5
    ltb_pass = by_id[f"{BENCHMARK_NAME}/LTBv1/overall/{METRIC_PASS_RATE['metric_id']}"]
    ltb_rule = by_id[f"{BENCHMARK_NAME}/LTBv1/overall/{METRIC_RULE_PASS_RATE['metric_id']}"]
    assert ltb_pass.score_details.score == pytest.approx(1 / 3)
    assert ltb_rule.score_details.score == pytest.approx(3 / 6)
    assert ltb_pass.score_details.additional_details["aggregation_level"] == "overall"
    assert ltb_rule.score_details.additional_details["aggregation_level"] == "overall"
    llm_scoring = json.loads(ltb_pass.metric_config.additional_details["llm_scoring"])
    assert "aggregation_method" not in llm_scoring
    assert [judge["model_info"]["id"] for judge in llm_scoring["judges"]] == [
        "google/gemini-3.1-pro-preview"
    ]

    # LTBv1-eval: ex1=[T,T], ex2=[T,F] -> example 1/2, rule 3/4
    eval_pass = by_id[f"{BENCHMARK_NAME}/LTBv1-eval/overall/{METRIC_PASS_RATE['metric_id']}"]
    eval_rule = by_id[f"{BENCHMARK_NAME}/LTBv1-eval/overall/{METRIC_RULE_PASS_RATE['metric_id']}"]
    assert eval_pass.score_details.score == pytest.approx(1 / 2)
    assert eval_rule.score_details.score == pytest.approx(3 / 4)
    assert eval_pass.score_details.additional_details["aggregation_level"] == "subset"
    assert eval_rule.score_details.additional_details["aggregation_level"] == "subset"

    # Per language pair
    eng_deu = by_id[f"{BENCHMARK_NAME}/LTBv1/eng-deu/{METRIC_PASS_RATE['metric_id']}"]
    eng_fra = by_id[f"{BENCHMARK_NAME}/LTBv1/eng-fra/{METRIC_PASS_RATE['metric_id']}"]
    assert eng_deu.score_details.score == pytest.approx(1 / 2)
    assert eng_fra.score_details.score == pytest.approx(0.0)
    assert eng_deu.score_details.additional_details["aggregation_level"] == "language_pair"
    assert eng_fra.score_details.additional_details["aggregation_level"] == "language_pair"

    assert len(instances) == 3
    assert all(row.schema_version == SCHEMA_VERSION for row in instances)


def test_missing_translation_policies_fail_vs_skip():
    bundles_fail, _, stats_fail = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1700000000.000000",
        min_examples=1,
        min_pair_size=1,
        missing_translation="fail",
        only_models=["Gemini 3.1 Pro"],
        registry_resolve=False,
    )
    bundles_skip, _, stats_skip = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1700000000.000000",
        min_examples=1,
        min_pair_size=1,
        missing_translation="skip",
        only_models=["Gemini 3.1 Pro"],
        registry_resolve=False,
    )

    fail_log, _, fail_rows = bundles_fail[0]
    skip_log, _, skip_rows = bundles_skip[0]

    fail_score = next(
        r.score_details.score
        for r in fail_log.evaluation_results
        if r.evaluation_result_id == f"{BENCHMARK_NAME}/LTBv1/overall/{METRIC_PASS_RATE['metric_id']}"
    )
    skip_score = next(
        r.score_details.score
        for r in skip_log.evaluation_results
        if r.evaluation_result_id == f"{BENCHMARK_NAME}/LTBv1/overall/{METRIC_PASS_RATE['metric_id']}"
    )

    assert stats_fail.missing_translations == 1
    assert stats_fail.skipped_no_translation == 0
    assert fail_score == pytest.approx(1 / 3)
    assert len(fail_rows) == 3
    missing_row = next(r for r in fail_rows if r.sample_id == "3")
    assert missing_row.output.raw == [""]
    assert missing_row.answer_attribution[0].extracted_value == ""
    assert missing_row.evaluation.score == 0.0

    assert stats_skip.missing_translations == 1
    assert stats_skip.skipped_no_translation == 1
    assert skip_score == pytest.approx(1 / 2)
    assert len(skip_rows) == 2


def test_alias_precedence_prefers_canonical_run():
    bundles, result, stats = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1700000000.000000",
        min_examples=1,
        min_pair_size=1,
        only_models=["Command A", "Cohere Command A"],
        registry_resolve=False,
    )

    assert not result.failures
    assert len(bundles) == 1
    log, _, instances = bundles[0]

    assert log.model_info.name == "Command A"
    assert log.model_info.additional_details["ltb_merged_display_names"] == "Cohere Command A"
    assert stats.aliases_merged["Cohere Command A"] == {
        "canonical": "Command A",
        "alias_examples": 2,
        "contributed": 1,
        "overridden_by_canonical": 1,
    }

    by_sample = {row.sample_id: row for row in instances}
    assert set(by_sample) == {"1", "2"}
    # Example 1 keeps canonical Command A ("Viel Glück!", pass) over alias ("Brich dir ein Bein!", fail)
    assert by_sample["1"].output.raw == ["Viel Glück!"]
    assert by_sample["1"].evaluation.score == 1.0
    # Example 2 is contributed from Cohere Command A
    assert by_sample["2"].output.raw == ["Von heute auf morgen"]
    assert by_sample["2"].evaluation.score == 0.0


def test_model_specific_prompts_and_human_reference():
    models = [
        "Gemini 3.1 Pro",
        "Tower+",
        "HY-MT2",
        "Command A Translate",
        "GemmaX2-28-9B",
        "Google Translate",
        "Lara",
        "human",
    ]
    bundles, result, _ = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1700000000.000000",
        include_human=True,
        min_examples=1,
        min_pair_size=1,
        only_models=models,
        registry_resolve=False,
    )
    assert not result.failures
    by_name = {log.model_info.name: (log, rows) for log, _, rows in bundles}

    # OpenRouter LLM appends source_instructions
    gemini_row = next(r for r in by_name["Gemini 3.1 Pro"][1] if r.sample_id == "1")
    assert 'Additional instructions for this translation are: "Keep the idiomatic meaning."' in gemini_row.input.formatted

    # Dedicated MT systems from scripts/22 do NOT append source_instructions
    for mt_name in ("Tower+", "HY-MT2", "Command A Translate"):
        row = next(r for r in by_name[mt_name][1] if r.sample_id == "1")
        assert row.input.formatted is not None
        assert "Additional instructions" not in row.input.formatted
        assert row.input.formatted.endswith("Break a leg!")

    # GemmaX2 uses its completion prompt format
    gemmax_row = next(r for r in by_name["GemmaX2-28-9B"][1] if r.sample_id == "1")
    assert gemmax_row.input.formatted == (
        "Translate this from English to German:\nEnglish: Break a leg!\nGerman:"
    )

    # Google Translate and Lara use structured API/SDK inputs, not text prompts
    for api_name in ("Google Translate", "Lara"):
        log, rows = by_name[api_name]
        assert rows[0].input.formatted is None
        gen_cfg = log.evaluation_results[0].generation_config
        assert gen_cfg.generation_args is None
        assert "prompt_format" in gen_cfg.additional_details

    # Human reference omits both model prompt and API-decoding claim
    human_log, human_rows = by_name["human"]
    assert human_rows[0].input.formatted is None
    human_gen_cfg = human_log.evaluation_results[0].generation_config
    assert human_gen_cfg.generation_args is None
    assert "prompt_format" in human_gen_cfg.additional_details
    assert "decoding" not in human_gen_cfg.additional_details


def test_sample_hash_rule_verdicts_and_answer_attribution():
    # Canonical JSON hash prevents newline boundary collisions
    h1 = sample_hash({"source_text": "a\nb", "verification_rules": ["c"]})
    h2 = sample_hash({"source_text": "a", "verification_rules": ["b", "c"]})
    assert h1 != h2
    expected = hashlib.sha256(
        json.dumps({"raw": "a\nb", "reference": ["c"]}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert h1 == expected

    bundles, _, _ = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1700000000.000000",
        min_examples=1,
        min_pair_size=1,
        only_models=["Google Translate", "Lara"],
        registry_resolve=False,
    )
    by_name = {log.model_info.name: rows for log, _, rows in bundles}

    google_row = by_name["Google Translate"][0]
    lara_row = by_name["Lara"][0]

    # Ordered per-rule verdicts distinguish [true, false] from [false, true]
    assert google_row.metadata["rules_passed"] == "1/2"
    assert lara_row.metadata["rules_passed"] == "1/2"
    assert google_row.metadata["rule_verdicts"] == "[true, false]"
    assert lara_row.metadata["rule_verdicts"] == "[false, true]"

    # answer_attribution attributes the translation itself via identity extraction
    attr = google_row.answer_attribution[0]
    assert attr.step_id is None
    assert attr.source == "output.raw"
    assert attr.extracted_value == "Hals- und Beinbruch!"
    assert attr.extraction_method == "identity"
    assert attr.is_terminal is True


def test_idempotent_evaluation_id_and_registry_resolution(monkeypatch):
    def fake_post(url, *, json, timeout):  # noqa: A002
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        if json["raw_value"] == "deepseek/deepseek-v4-pro":
            resp.json.return_value = {
                "canonical_id": "deepseek-ai/DeepSeek-V4-Pro",
                "strategy": "exact",
                "review_status": "reviewed",
                "created_new": False,
            }
        else:
            resp.json.return_value = {
                "canonical_id": None,
                "strategy": "no_match",
                "created_new": False,
            }
        return resp

    monkeypatch.setattr(adapter.requests, "post", fake_post)

    b1, _, _ = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1700000001.000000",
        min_examples=1,
        min_pair_size=1,
        only_models=["Deepseek V4 Pro"],
        registry_resolve=True,
    )
    b2, _, _ = adapter.convert_examples(
        _fixture_examples(),
        retrieved_timestamp="1799999999.000000",
        min_examples=1,
        min_pair_size=1,
        only_models=["Deepseek V4 Pro"],
        registry_resolve=False,
    )

    log_resolved, uuid_resolved, rows_resolved = b1[0]
    log_offline, uuid_offline, rows_offline = b2[0]

    # Resolved id updates model_info.id and instance model_id
    assert log_resolved.model_info.id == "deepseek-ai/DeepSeek-V4-Pro"
    assert log_resolved.model_info.additional_details["ltb_source_model_id"] == "deepseek/deepseek-v4-pro"
    assert log_resolved.model_info.additional_details["model_id_resolution"] == "registry"
    assert all(r.model_id == "deepseek-ai/DeepSeek-V4-Pro" for r in rows_resolved)

    assert log_offline.model_info.id == "deepseek/deepseek-v4-pro"
    assert log_offline.model_info.additional_details["model_id_resolution"] == "offline"

    # Record identity and file UUID stay identical across timestamps and registry remaps
    assert log_resolved.evaluation_id == log_offline.evaluation_id
    assert uuid_resolved == uuid_offline
    assert rows_resolved[0].evaluation_id == rows_offline[0].evaluation_id


def test_registry_network_failure_is_non_fatal(monkeypatch):
    def fail_post(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(adapter.requests, "post", fail_post)

    model_id, details = adapter.resolve_canonical_model_id("deepseek/deepseek-v4-pro", enabled=True)
    assert model_id == "deepseek/deepseek-v4-pro"
    assert details["model_id_resolution"] == "unreachable"
    assert "RuntimeError" in details["model_id_resolution_error"]


def test_publish_and_semantic_validation_end_to_end(tmp_path: Path):
    input_file = tmp_path / "v1.json"
    input_file.write_text(json.dumps(_fixture_examples()), encoding="utf-8")
    data_root = tmp_path / "data"

    args = adapter.parse_args(
        [
            "--input-path",
            str(input_file),
            "--output-dir",
            str(data_root),
            "--min-examples",
            "1",
            "--min-pair-size",
            "1",
            "--only-model",
            "Gemini 3.1 Pro",
            "--only-model",
            "Command A",
            "--only-model",
            "Cohere Command A",
            "--retrieved-timestamp",
            "1700000000.000000",
            "--no-registry-resolve",
        ]
    )
    published = adapter.run(args)
    assert len(published) == 2

    # No non-record conversion_report.json inside data/
    assert not list(data_root.rglob("conversion_report.json"))

    for agg_path in published:
        payload = json.loads(agg_path.read_text(encoding="utf-8"))
        samples_path = tmp_path / payload["detailed_evaluation_results"]["file_path"]
        assert samples_path.is_file()
        assert samples_path.name == f"{agg_path.stem}_items.jsonl.zst"

        agg_report = _validate_with_semantics(agg_path, data_root)
        assert not agg_report.errors, f"aggregate errors: {agg_report.errors}"
        assert not agg_report.warnings, f"aggregate warnings: {agg_report.warnings}"

        inst_report = _validate_with_semantics(samples_path, data_root)
        assert not inst_report.errors, f"instance errors: {inst_report.errors}"
        assert not inst_report.warnings, f"instance warnings: {inst_report.warnings}"

        checksum = hashlib.sha256(samples_path.read_bytes()).hexdigest()
        assert payload["detailed_evaluation_results"]["checksum"] == checksum
        assert payload["detailed_evaluation_results"]["file_path"] == (
            samples_path.relative_to(tmp_path).as_posix()
        )

    # Re-running into the same populated output directory refuses to overwrite
    with pytest.raises(FileExistsError):
        adapter.run(args)


def test_unknown_model_records_failure_outside_data_and_exits_nonzero(tmp_path: Path):
    examples = _fixture_examples()
    examples[0]["translations"].append(
        {
            "model": "MysteryMT 9000",
            "translation": "Hallo",
            "verified": [True, True],
        }
    )
    input_file = tmp_path / "v1.json"
    input_file.write_text(json.dumps(examples), encoding="utf-8")
    data_root = tmp_path / "data"

    argv = [
        "--input-path",
        str(input_file),
        "--output-dir",
        str(data_root),
        "--min-examples",
        "1",
        "--min-pair-size",
        "1",
        "--only-model",
        "Gemini 3.1 Pro",
        "--only-model",
        "MysteryMT 9000",
        "--retrieved-timestamp",
        "1700000000.000000",
        "--no-registry-resolve",
    ]
    with pytest.raises(SourceRecordsError):
        adapter.run(adapter.parse_args(argv))

    # Valid model was still published; unknown model was NOT emitted under unknown/
    assert (data_root / BENCHMARK_NAME / "google" / "gemini-3.1-pro-preview").is_dir()
    assert not (data_root / BENCHMARK_NAME / "unknown").exists()

    # Failure report was written outside data/
    report_path = tmp_path / "adapter_reports" / f"{BENCHMARK_NAME}_failures.json"
    assert report_path.is_file()
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["failed_record_count"] == 1
    assert report["failed_records"][0]["source_ref"] == "MysteryMT 9000"

    # CLI exits non-zero on unknown model
    data_root_2 = tmp_path / "run2" / "data"
    argv_2 = [arg if arg != str(data_root) else str(data_root_2) for arg in argv]
    assert adapter.main(argv_2) == 1
