"""Convert the Workgrade Wave 1 catalog into one log per measured setup."""

import argparse
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from statistics import fmean
from uuid import uuid4

from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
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
    SourceDataHf,
    SourceMetadata,
)
from every_eval_ever.helpers import (
    SCHEMA_VERSION,
    SourceConversionResult,
    SourceRecordExclusion,
    SourceRecordFailure,
    default_failure_report_path,
    require_finite_number,
    require_identity,
    save_failure_report,
)
from every_eval_ever.helpers.fetch import fetch_text

COLLECTION = 'workgrade'
RELEASE = '1.0.0-wave1-live'
REVISION = '2bd8e2b196812554242cfd52793500ab1ec66e32'
REPO = 'WorkgradeAI/workgrade-benchmarks'
CATALOG = (
    f'https://raw.githubusercontent.com/{REPO}/{REVISION}/results/catalog.json'
)
CATALOG_SHA256 = (
    '7bedaa7a4d309fc3545ec3c621228322f5e611e1893ea8a2b15fbc6a636d854b'
)
SUITES = {
    'workgrade-construction-v1',
    'workgrade-dynamic-ops-v1',
    'workgrade-finance-v1',
    'workgrade-hospitality-v1',
}
MODIFIED = 'qwen3.8-flash-next-ud-q4-k-xl'


def read_catalog(path: Path | None, save: Path | None) -> dict:
    """Use the same signed catalog digest for remote and offline input."""
    raw = path.read_bytes() if path else fetch_text(CATALOG).encode('utf-8')
    if hashlib.sha256(raw).hexdigest() != CATALOG_SHA256:
        raise ValueError('Workgrade catalog differs from the Wave 1 release')
    if save:
        save.parent.mkdir(parents=True, exist_ok=True)
        save.write_bytes(raw)
    return json.loads(raw)


def _consistent(cells, key):
    values = [cell[key] for cell in cells]
    if any(value != values[0] for value in values):
        raise ValueError(f'Conflicting {key} in four suites')
    return values[0]


def _model(raw, cells, registry):
    label = _consistent(cells, 'display_name')
    local = 'Local' in label
    details = {
        'source_model_id': raw,
        'display_name': label,
        'deployment_type': 'self_deployed' if local else 'unknown',
        'registry_revision': registry['revision'],
    }
    quantization = _consistent(cells, 'quantization')
    if quantization:
        details['source_quantization'] = quantization

    if raw == MODIFIED:
        # The catalog identifies altered local weights without a public repository.
        if not quantization or 'abliterated' not in quantization:
            raise ValueError('Missing local model modification disclosure')
        canonical = f'workgrade/{raw}'
        details.update(
            registry_status='unverified',
            model_availability='unknown',
            identity_scope='Source-local ID for modified weights',
            base_model_organization=_consistent(cells, 'organization'),
        )
        developer = None
    else:
        entry = registry['models'][raw]
        canonical = entry['id']
        developer = entry['org_id']
        details.update(
            registry_status=entry['review_status'],
            registry_strategy=entry['strategy'],
            registry_confidence=str(entry['confidence']),
            model_availability='open_weights'
            if entry['open_weights']
            else 'closed_weights',
        )
    return ModelInfo(
        name=canonical.split('/', 1)[1],
        id=canonical,
        developer=developer,
        additional_details=details,
    )


def make_log(row, registry, retrieved):
    """Return the aggregate, or None for an explicitly unmeasured setup."""
    raw, mode = row['model'], row['mode']
    cells = list(row['suites'].values())
    if len(cells) != 4 or any(
        not cell or cell['model_id'] != raw for cell in cells
    ):
        raise ValueError('Incomplete suite membership or conflicting source ID')
    status = _consistent(cells, 'status'), _consistent(cells, 'source')
    values = [cell[mode + '_score'] for cell in cells]
    prefix = '' if mode == 'bare' else 'equipped_'
    verified = _consistent(cells, prefix + 'verified_at')
    if all(value is None for value in values) and verified is None:
        if status == ('untested_gap', 'untested') or (
            mode == 'equipped' and status == ('measured', 'eval_live')
        ):
            return None
    if status != ('measured', 'eval_live'):
        raise ValueError('Expected a measured live result or an explicit gap')
    scores = {
        key: require_finite_number(value, key)
        for key, value in zip(row['suites'], values, strict=True)
    }
    if not all(0 <= value <= 100 for value in scores.values()):
        raise ValueError('Suite score outside [0, 100]')
    effort = require_identity(
        _consistent(cells, prefix + 'effort_tier'), 'effort'
    )
    if (
        not verified
        or not datetime.fromisoformat(verified.replace('Z', '+00:00')).tzinfo
    ):
        raise ValueError('Missing dated verification')
    judges = _consistent(cells, 'judge_models')
    if len(set(judges)) != 2 or raw in judges:
        raise ValueError('Expected two distinct external judges')

    result = EvaluationResult(
        evaluation_name=COLLECTION,
        evaluation_result_id=f'{COLLECTION}.wave1.{mode}',
        source_data=SourceDataHf(
            dataset_name=COLLECTION,
            source_type='hf_dataset',
            hf_repo='Cryptojim/workgrade',
            hf_split='validation',
            samples_number=12,
            additional_details={
                'scope': 'Three core scenarios in each of four suites from 72 development cases.',
                'original_inputs': f'https://github.com/{REPO}/tree/{REVISION}/suites-public',
            },
        ),
        metric_config=MetricConfig(
            metric_name='Mean of four Workgrade suite scores',
            metric_id='workgrade-score',
            metric_kind='composite',
            metric_unit='points',
            evaluation_description=(
                'Unweighted mean of four suite scores. The harness checks calculations, actions and final state. '
                'Two blind judges assess response quality. An unauthorized action can zero a case.'
            ),
            lower_is_better=False,
            score_type=ScoreType.continuous,
            min_score=0,
            max_score=100,
            additional_details={
                'judge_model_ids': json.dumps(judges),
                'judge_prompt': 'Not included in the released catalog.',
            },
        ),
        score_details=ScoreDetails(
            score=fmean(scores.values()),
            additional_details={key: str(count) for key, count in scores.items()},
        ),
        generation_config=GenerationConfig(
            additional_details={'tool_condition': mode, 'effort_tier': effort}
        ),
    )
    return EvaluationLog(
        schema_version=SCHEMA_VERSION,
        evaluation_id=f'{COLLECTION}/{raw}/{RELEASE}/{mode}/{effort}',
        retrieved_timestamp=retrieved,
        evaluation_timestamp=verified,
        source_metadata=SourceMetadata(
            source_name='Workgrade Wave 1',
            source_type='documentation',
            source_organization_name='Utlyze',
            source_organization_url='https://www.utlyze.com/',
            evaluator_relationship=EvaluatorRelationship.third_party,
            additional_details={
                'report': f'https://github.com/{REPO}/blob/{REVISION}/REPORT.md',
                'model_results': f'https://workgrade.org/results/?study=core#model-{raw}',
                'catalog_release': RELEASE,
                'catalog_url': CATALOG,
                'catalog_sha256': CATALOG_SHA256,
                'timestamp_basis': 'Verification time for this setting, used as a proxy for the run time.',
                'attribution': 'Workgrade Benchmarks (workgrade.org), Utlyze and Workgrade Contributors. Converted to EEE with suite means.',
                'license': 'https://creativecommons.org/licenses/by/4.0/',
            },
        ),
        eval_library=EvalLibrary(
            name='workgrade-harness',
            version='1.0.0',
            additional_details={
                'source': f'https://github.com/{REPO}/tree/{REVISION}/harness'
            },
        ),
        model_info=_model(raw, cells, registry),
        evaluation_results=[result],
    )


def convert_source(
    catalog, *, retrieved=None, registry=None
) -> SourceConversionResult[EvaluationLog]:
    """Account for both tool conditions of every catalog entry, including gaps."""
    if (
        catalog['catalog_release'] != RELEASE
        or catalog['preview_only'] is not False
        or catalog['schema_version'] != 'workgrade-catalog/v1'
    ):
        raise ValueError('Expected Workgrade Wave 1 live catalog')
    suites = {
        s['workgrade_id']: s['models'] for s in catalog['suites'].values()
    }
    if set(suites) != SUITES or len(catalog['suites']) != 4:
        raise ValueError('Expected all four distinct Wave 1 suites')
    if registry is None:
        registry = json.loads(
            Path(__file__).with_name('registry_snapshot.json').read_text()
        )
    retrieved = retrieved or str(time.time())
    models = sorted(set().union(*suites.values()))
    if not models:
        raise ValueError('No Workgrade model entries')
    records, failures, exclusions = [], [], []
    for raw in models:
        cells = {suite: entries.get(raw) for suite, entries in suites.items()}
        for mode in ('bare', 'equipped'):
            ref = f'{raw}/{mode}'
            row = {'model': raw, 'mode': mode, 'suites': cells}
            try:
                log = make_log(row, registry, retrieved)
                if log is None:
                    exclusions.append(
                        SourceRecordExclusion(
                            source_ref=ref,
                            reason='No measurement in any of the four suites.',
                        )
                    )
                else:
                    records.append(
                        EvaluationLog.model_validate(log.model_dump())
                    )
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=ref, reason=str(exc), source_record=row
                    )
                )
    return SourceConversionResult(
        source_name=COLLECTION,
        total_records=len(models) * 2,
        records=records,
        failures=failures,
        exclusions=exclusions,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir', type=Path, default=Path('/tmp/workgrade-wave1/data')
    )
    parser.add_argument('--input-json', type=Path)
    parser.add_argument('--save-raw-json', type=Path)
    parser.add_argument('--failure-report', type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    catalog = read_catalog(args.input_json, args.save_raw_json)
    result = convert_source(catalog)
    if result.failures or result.exclusions:
        report = save_failure_report(
            result,
            args.failure_report
            or default_failure_report_path(args.output_dir / COLLECTION),
        )
        print(f'Conversion report: {report}')
    result.raise_if_incomplete()
    paths = publish_evaluation_logs(
        result.records, args.output_dir, [str(uuid4()) for _ in result.records]
    )
    print(
        f'{len(paths)} logs written, {len(result.exclusions)} unmeasured setups excluded.'
    )


if __name__ == '__main__':
    main()
