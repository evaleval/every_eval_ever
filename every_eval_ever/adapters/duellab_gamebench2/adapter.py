"""Convert a DuelLab GameBench 2 public release to the EvalEval schema format.

Data source: DuelLab's public results dataset on Hugging Face,
https://huggingface.co/datasets/DuelLab/gamebench-2-results, which mirrors each
immutable release published at https://benchmarks.duellab.org/. DuelLab
contributes the converted records under the MIT licence.

GameBench 2 asks a model to write a complete game-playing program for each of
eight board games (Go, Chess, Shogi, Xiangqi, Hex, International Draughts,
Game of the Amazons, Tumbleweed). The programs play rated matches against a
large field of other models' programs. A program's per-game score is
100 x its expected points (win 1, draw 1/2) against a fixed reference field of
player programs; a model setting's overall score is the mean across the eight
games, a failed program for a model-caused reason counting 0. See
https://benchmarks.duellab.org/methodology.

One EvaluationLog per ranked (model, reasoning setting) row of the release's
Reasoning Variants leaderboard (``leaderboard/reasoning-variants.json``): one
overall result and one result per game. Provisional rows (not officially ranked
in that release) are reported as exclusions. The release's "Overall Models"
view, an average over each model's settings, is not converted: it repeats
these rows at a coarser grain.

Usage:
    uv run python -m every_eval_ever.adapters.duellab_gamebench2.adapter
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    GenerationConfig,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    ScoreType,
    SourceDataUrl,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    EvaluationLogOutput,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    save_evaluation_logs,
    save_failure_report,
)
from every_eval_ever.helpers.eval_card_registry import REGISTRY_BASE_URL
from every_eval_ever.helpers.fetch import FetchError
from every_eval_ever.helpers.fetch import fetch_json as _fetch_json
from every_eval_ever.helpers.io import datastore_path_components

COLLECTION = 'duellab-gamebench-2'
OUTPUT_DIR = f'data/{COLLECTION}'
HF_REPO = 'DuelLab/gamebench-2-results'
SITE_URL = 'https://benchmarks.duellab.org'
#: The benchmark's tasks: the eight games' public rules and per-game pages.
DATASET_URL = f'{SITE_URL}/games'
METHODOLOGY_URL = f'{SITE_URL}/methodology'
LICENSE = 'MIT'
LICENSE_URL = 'https://opensource.org/license/mit'
CITATION_URL = 'https://duellab.org/citation'

#: Public game aliases in the release files and the games they name
#: (https://benchmarks.duellab.org/game-01 ... game-08).
GAMES = {
    'GB2-01': ('go', 'Go'),
    'GB2-02': ('chess', 'Chess'),
    'GB2-03': ('shogi', 'Shogi'),
    'GB2-04': ('xiangqi', 'Xiangqi'),
    'GB2-05': ('hex', 'Hex'),
    'GB2-06': ('international_draughts', 'International Draughts'),
    'GB2-07': ('amazons', 'Game of the Amazons'),
    'GB2-08': ('tumbleweed', 'Tumbleweed'),
}

#: Routes that name the API the programs were generated through.
PLATFORMS = {'openrouter', 'openai', 'anthropic', 'google'}

#: Registry resolutions of the release's model identities, pinned so a
#: record's model id does not depend on the registry being reachable at
#: convert time. Refresh with ``--refresh-registry-map``.
REGISTRY_MAP = Path(__file__).with_name('registry_snapshot.json')
REGISTRY_TIMEOUT = 120


# -- source files ---------------------------------------------------------------


def source_url(revision: str, path: str) -> str:
    return (
        f'https://huggingface.co/datasets/{HF_REPO}/resolve/'
        f'{quote(revision, safe="")}/{path}'
    )


def resolve_revision(revision: str) -> str:
    """The commit sha a revision of the results dataset names."""
    info = fetch_json(
        f'https://huggingface.co/api/datasets/{HF_REPO}/revision/'
        f'{quote(revision, safe="")}'
    )
    return info['sha']


def fetch_json(url: str, attempts: int = 6) -> Any:
    """Fetch JSON through the shared helper, retrying dropped connections."""
    last: FetchError | None = None
    for attempt in range(attempts):
        try:
            return _fetch_json(url, timeout=120)
        except FetchError as exc:
            last = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'could not fetch {url}: {last}')


# -- model identity ---------------------------------------------------------------


def _setting(row: dict[str, Any]) -> dict[str, Any]:
    return row.get('evaluated_setting_identity') or {}


def raw_model_candidates(row: dict[str, Any]) -> list[str]:
    """Raw identities to try against the registry, most specific first.

    ``provider_model`` is the model id the programs were requested with: an
    OpenRouter id (``z-ai/glm-5.3``) or the provider's own API id
    (``gpt-6.3-astra``), qualified here with the provider key.
    """
    setting = _setting(row)
    provider_model = (setting.get('provider_model') or '').strip()
    provider_key = (row.get('provider_key') or '').strip()
    candidates = []
    if provider_model:
        if '/' in provider_model:
            candidates.append(provider_model)
        elif provider_key and provider_key != 'other':
            candidates.append(f'{provider_key}/{provider_model}')
        candidates.append(provider_model)
    if row.get('model_slug'):
        candidates.append(row['model_slug'])
    if row.get('model_display_name'):
        candidates.append(row['model_display_name'])
    return list(dict.fromkeys(c for c in candidates if c))


def fallback_model_id(row: dict[str, Any]) -> str | None:
    """``<namespace>/<name>`` from the source alone, or None when it has none."""
    setting = _setting(row)
    provider_model = (setting.get('provider_model') or '').strip()
    provider_key = (row.get('provider_key') or '').strip()
    # an OpenRouter route suffix (':free') names a price tier, not a model
    provider_model = provider_model.split(':', 1)[0]
    if '/' in provider_model:
        return provider_model
    if provider_model and provider_key and provider_key != 'other':
        return f'{provider_key}/{provider_model}'
    return None


def refresh_registry_map(
    rows: list[dict[str, Any]], base_url: str = REGISTRY_BASE_URL
) -> dict[str, Any]:
    """Resolve the release's model identities with the side-effect-free
    ``exact`` mode and return a map to pin. A resolution is kept only when it
    names an existing ``<namespace>/<name>`` canonical."""
    base_url = base_url.rstrip('/')
    names = sorted({c for row in rows for c in raw_model_candidates(row)})
    response = requests.post(
        f'{base_url}/api/v1/resolve/batch',
        json=[
            {'raw_value': name, 'entity_type': 'model', 'mode': 'exact'}
            for name in names
        ],
        timeout=REGISTRY_TIMEOUT,
    )
    response.raise_for_status()
    models: dict[str, dict[str, Any]] = {}
    records: dict[str, dict[str, Any]] = {}
    for resolution in response.json():
        canonical_id = resolution.get('canonical_id')
        if (
            not canonical_id
            or resolution.get('created_new')
            or '/' not in canonical_id
        ):
            continue
        if canonical_id not in records:
            record = requests.get(
                f'{base_url}/api/v1/models/{quote(canonical_id, safe="")}',
                timeout=REGISTRY_TIMEOUT,
            )
            # a resolution whose model record is missing names no existing
            # canonical, so it is not kept
            if record.status_code == 404:
                records[canonical_id] = None
            else:
                record.raise_for_status()
                records[canonical_id] = record.json()
        record = records[canonical_id]
        if record is None:
            continue
        models[resolution['raw_value']] = {
            'canonical_id': canonical_id,
            'strategy': resolution.get('strategy'),
            'confidence': resolution.get('confidence'),
            'review_status': resolution.get('review_status'),
            'developer': record.get('developer'),
            'org_id': record.get('org_id'),
            'open_weights': record.get('open_weights'),
        }
    return {
        '_meta': {
            'endpoint': f'{base_url}/api/v1/resolve/batch',
            'mode': 'exact',
            'refreshed': time.strftime('%Y-%m-%d', time.gmtime()),
            'n_queried': len(names),
            'n_resolved': len(models),
        },
        'models': dict(sorted(models.items())),
    }


def load_registry_map() -> dict[str, dict[str, Any]]:
    if not REGISTRY_MAP.exists():
        return {}
    return json.loads(REGISTRY_MAP.read_text(encoding='utf-8'))['models']


def resolve_model(
    row: dict[str, Any], registry_models: dict[str, dict[str, Any]]
) -> tuple[str, dict[str, Any] | None, str | None]:
    """The model's id, its registry entry (if any) and the raw value matched."""
    for candidate in raw_model_candidates(row):
        entry = registry_models.get(candidate)
        if entry:
            return entry['canonical_id'], entry, candidate
    model_id = fallback_model_id(row)
    if not model_id:
        raise ValueError(
            f'{row.get("model_display_name")!r}: no registry match and no '
            'namespaced model id in the source'
        )
    return model_id, None, None


def namespace_casing(model_ids: list[str]) -> dict[str, str]:
    """One spelling per namespace, so a publisher is filed under one directory.

    The registry spells some namespaces two ways (``Qwen/Qwen3.8-27B`` beside
    ``qwen/qwen3.8-max``). The spelling most ids use wins; a tie goes to the
    lowercase one (as the LiveBench adapter settles it).
    """
    counts: dict[str, dict[str, int]] = {}
    for model_id in model_ids:
        namespace = model_id.split('/', 1)[0]
        spellings = counts.setdefault(namespace.lower(), {})
        spellings[namespace] = spellings.get(namespace, 0) + 1
    return {
        key: min(spellings, key=lambda s: (-spellings[s], s != s.lower(), s))
        for key, spellings in counts.items()
    }


def with_namespace_casing(model_id: str, casing: dict[str, str]) -> str:
    namespace, sep, rest = model_id.partition('/')
    return casing.get(namespace.lower(), namespace) + sep + rest


# -- conversion ---------------------------------------------------------------------


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _metric(description: str) -> MetricConfig:
    return MetricConfig(
        evaluation_description=description,
        metric_id='duellab-gamebench-2.score',
        metric_name='GameBench 2 score',
        metric_kind='expected_points_share',
        metric_unit='percent',
        lower_is_better=False,
        score_type=ScoreType.continuous,
        min_score=0,
        max_score=100,
        additional_details={'methodology': METHODOLOGY_URL},
    )


def _source_data(release_id: str) -> SourceDataUrl:
    return SourceDataUrl(
        dataset_name=COLLECTION,
        source_type='url',
        url=[DATASET_URL],
        additional_details={'release': release_id},
    )


def _str_details(values: dict[str, Any]) -> dict[str, str]:
    out = {}
    for key, value in values.items():
        if value is None:
            continue
        out[key] = value if isinstance(value, str) else json.dumps(value)
    return out


def convert_row(
    row: dict[str, Any],
    release: dict[str, Any],
    registry_models: dict[str, dict[str, Any]],
    retrieved_timestamp: str,
    casing: dict[str, str] | None = None,
) -> tuple[EvaluationLog, str, str]:
    release_id = release['public_release_id']
    score = _finite(row.get('score'))
    if score is None:
        raise ValueError('row has no finite overall score')
    row_identity = row.get('canonical_public_row_identity')
    if not row_identity:
        raise ValueError('row has no public row identity')
    model_id, entry, matched = resolve_model(row, registry_models)
    model_id = with_namespace_casing(model_id, casing or {})
    setting = _setting(row)
    reasoning_label = row.get('reasoning_level')
    measured_at = row.get('last_measured_at')

    # the reasoning setting the programs were requested with; same for every result
    generation = GenerationConfig(
        additional_details=_str_details(
            {
                'reasoning_setting': reasoning_label,
                'reasoning_bracket': row.get('reasoning_bracket'),
                'reasoning_request_mode': setting.get('request_mode'),
                'reasoning_request_value': setting.get(
                    'effective_request_value'
                ),
            }
        )
    )
    cost = row.get('codegen_cost_usd') or {}
    overall_details = _str_details(
        {
            'aggregation_level': 'overall',
            'rank': row.get('rank'),
            'rated_matches': row.get('rated_matches'),
            'wins': row.get('wins'),
            'draws': row.get('draws'),
            'losses': row.get('losses'),
            'program_success_rate': row.get('plugin_success_rate'),
            'mean_generation_cost_usd_per_program': cost.get('mean'),
            'generation_cost_basis': cost.get('evidence_basis'),
            'generation_cost_complete': cost.get('cost_is_complete'),
            'score_basis': row.get('score_basis'),
        }
    )
    results = [
        EvaluationResult(
            evaluation_result_id=f'{COLLECTION}/{release_id}/{row_identity}/overall',
            evaluation_name=f'{COLLECTION}/overall',
            source_data=_source_data(release_id),
            evaluation_timestamp=measured_at,
            metric_config=_metric(
                'GameBench 2 overall score: mean of the eight per-game '
                'scores, a program that failed for a model-caused reason '
                'counting 0.'
            ),
            score_details=ScoreDetails(score=score, details=overall_details),
            generation_config=generation,
        )
    ]
    for alias, game in sorted((row.get('headline_games') or {}).items()):
        if alias not in GAMES:
            raise ValueError(f'unknown game alias {alias!r}')
        game_score = _finite((game or {}).get('score'))
        if game_score is None:
            continue
        slug, name = GAMES[alias]
        results.append(
            EvaluationResult(
                evaluation_result_id=f'{COLLECTION}/{release_id}/{row_identity}/{slug}',
                evaluation_name=f'{COLLECTION}/{slug}',
                source_data=_source_data(release_id),
                evaluation_timestamp=measured_at,
                metric_config=_metric(
                    f'GameBench 2 {name} score: 100 x the expected points '
                    "(win 1, draw 1/2) of the model's program against the "
                    'reference field.'
                ),
                score_details=ScoreDetails(
                    score=game_score,
                    details=_str_details(
                        {
                            'aggregation_level': 'game',
                            'game': name,
                            'game_alias': alias,
                            'generation_attempts': game.get('attempts'),
                        }
                    ),
                ),
                generation_config=generation,
            )
        )

    developer = row.get('provider')
    if developer in (None, '', 'Other') and entry:
        developer = entry.get('developer')
    model_details: dict[str, Any] = {
        # every program was generated through a hosted API
        'deployment_type': 'externally_managed',
        # an open-weight mark is a claim; its absence is not the opposite claim
        'model_availability': (
            'open_weights'
            if entry and entry.get('open_weights') is True
            else 'unknown'
        ),
        'duellab_model_slug': row.get('model_slug'),
        'duellab_provider_model': setting.get('provider_model'),
    }
    if entry:
        model_details.update(
            {
                'model_registry_id': entry['canonical_id'],
                'model_registry_raw_value': matched,
                'model_registry_strategy': entry.get('strategy'),
                'model_registry_confidence': entry.get('confidence'),
                'model_registry_review_status': entry.get('review_status'),
            }
        )
    else:
        model_details['model_registry_id'] = 'unverified'

    route = setting.get('canonical_provider_route')
    log = EvaluationLog(
        schema_version=SCHEMA_VERSION,
        # raw source identity: the release and DuelLab's own row identity,
        # which already distinguishes a model's reasoning settings
        evaluation_id=f'{COLLECTION}/{release_id}/{row_identity}',
        evaluation_timestamp=measured_at,
        retrieved_timestamp=retrieved_timestamp,
        source_metadata=SourceMetadata(
            source_name='DuelLab GameBench 2',
            source_type='documentation',
            source_organization_name='DuelLab',
            source_organization_url='https://duellab.org',
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details=_str_details(
                {
                    'release': release_id,
                    'release_url': f'{SITE_URL}/releases/{release_id}/',
                    'source_repository': f'https://huggingface.co/datasets/{HF_REPO}',
                    'source_revision': release.get('revision'),
                    'source_file': release.get('source_file'),
                    'license': LICENSE,
                    'license_url': LICENSE_URL,
                    'attribution': (
                        'DuelLab GameBench 2, '
                        f'{SITE_URL}/releases/{release_id}/'
                    ),
                    'citation_url': CITATION_URL,
                }
            ),
        ),
        eval_library=EvalLibrary(
            name='duellab-gamebench',
            version=str(row.get('suite_version') or 'unknown'),
            additional_details=_str_details(
                {
                    'scoring_policy': row.get('scoring_policy_version'),
                    'rating_method': row.get('rating_method'),
                    'methodology': METHODOLOGY_URL,
                }
            ),
        ),
        model_info=ModelInfo(
            name=row.get('model_display_name') or model_id,
            id=model_id,
            developer=developer,
            inference_platform=route if route in PLATFORMS else None,
            additional_details=_str_details(model_details),
        ),
        evaluation_results=results,
    )
    _, developer_dir, model_dir = datastore_path_components(
        COLLECTION, model_id
    )
    return log, developer_dir, model_dir


def convert_release(
    payload: dict[str, Any],
    release: dict[str, Any],
    registry_models: dict[str, dict[str, Any]],
    retrieved_timestamp: str,
) -> SourceConversionResult[tuple[EvaluationLog, str, str]]:
    rows = payload['rows']
    bundles = []
    failures: list[SourceRecordFailure] = []
    exclusions: list[SourceRecordExclusion] = []
    resolved_ids = []
    for row in rows:
        try:
            resolved_ids.append(resolve_model(row, registry_models)[0])
        except ValueError:
            pass
    casing = namespace_casing(resolved_ids)
    for index, row in enumerate(rows):
        ref = f'{release.get("source_file")} row {index + 1}'
        if row.get('ranking_status') != 'ranked':
            exclusions.append(
                SourceRecordExclusion(
                    source_ref=ref,
                    reason=(
                        f'{row.get("ranking_status")}: not officially ranked '
                        'in this release'
                    ),
                    source_record={
                        'model': row.get('model_display_name'),
                        'reasoning_setting': row.get('reasoning_level'),
                        'ranking_status': row.get('ranking_status'),
                    },
                )
            )
            continue
        try:
            bundles.append(
                convert_row(
                    row, release, registry_models, retrieved_timestamp, casing
                )
            )
        except Exception as exc:
            failures.append(
                SourceRecordFailure(
                    source_ref=ref,
                    reason=str(exc),
                    source_record={
                        'model': row.get('model_display_name'),
                        'reasoning_setting': row.get('reasoning_level'),
                        'row_identity': row.get(
                            'canonical_public_row_identity'
                        ),
                    },
                )
            )
    return SourceConversionResult(
        source_name=f'DuelLab GameBench 2 {release["public_release_id"]}',
        total_records=len(rows),
        records=bundles,
        failures=failures,
        exclusions=exclusions,
    )


def export(
    bundles: list[tuple[EvaluationLog, str, str]], output_dir: Path
) -> list[Path]:
    return save_evaluation_logs(
        EvaluationLogOutput(
            eval_log=log,
            base_dir=output_dir,
            developer=developer,
            model_name=model_name,
        )
        for log, developer, model_name in bundles
    )


# -- CLI -------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Fetch and convert a DuelLab GameBench 2 public release.'
    )
    parser.add_argument(
        '--revision',
        default='main',
        help=f'Revision of {HF_REPO} to read (default: main, the latest release).',
    )
    parser.add_argument(
        '--input-json',
        type=Path,
        help='Read leaderboard/reasoning-variants.json from this file instead.',
    )
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path(OUTPUT_DIR),
        help=f'Collection directory (default: {OUTPUT_DIR}).',
    )
    parser.add_argument(
        '--no-registry-resolve',
        action='store_true',
        help='Do not use the pinned registry map; ids fall back to the source.',
    )
    parser.add_argument(
        '--refresh-registry-map',
        action='store_true',
        help="Resolve the release's models in the registry and rewrite the pinned map.",
    )
    parser.add_argument(
        '--emit-source-version',
        action='store_true',
        help='Print the commit sha --revision names and exit.',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.emit_source_version:
        print(resolve_revision(args.revision))
        return 0
    path = 'leaderboard/reasoning-variants.json'
    if args.input_json:
        payload = json.loads(args.input_json.read_text(encoding='utf-8'))
        revision = args.revision
        source_file = str(args.input_json)
    else:
        revision = resolve_revision(args.revision)
        source_file = source_url(revision, path)
        payload = fetch_json(source_file)
    release = {
        'public_release_id': payload['public_release_id'],
        'revision': revision,
        'source_file': source_file,
    }
    if args.refresh_registry_map:
        pinned = refresh_registry_map(payload['rows'])
        REGISTRY_MAP.write_text(
            json.dumps(pinned, indent=2, ensure_ascii=False) + '\n',
            encoding='utf-8',
        )
        print(
            f'{pinned["_meta"]["n_resolved"]} of {pinned["_meta"]["n_queried"]} '
            f'raw identities resolved; wrote {REGISTRY_MAP}'
        )
        return 0
    registry_models = {} if args.no_registry_resolve else load_registry_map()
    result = convert_release(
        payload, release, registry_models, str(time.time())
    )
    paths = export(result.records, args.output_dir)
    print(
        f'{result.total_records} source rows -> {len(paths)} logs in '
        f'{args.output_dir}; {len(result.exclusions)} excluded, '
        f'{len(result.failures)} failed'
    )
    if result.failures or result.exclusions:
        report = save_failure_report(
            result, default_failure_report_path(args.output_dir)
        )
        print(f'report: {report}')
    result.raise_if_incomplete()
    return 0


if __name__ == '__main__':
    sys.exit(main())
