"""Convert the published Reliability Floor study (rf-01, part 2) by Miqyas Lab.

Nine setups, 42 scenarios, 4 repeats each: one record per setup with pass^1 to
pass^4, and one ``_samples.jsonl`` line per conversation. Every input is read
at a pinned revision. Nothing is scored here: each conversation's outcome is
the published one, and pass^k is recomputed from those outcomes and compared
with the published figure.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tempfile
import time
import uuid
from collections import defaultdict
from math import comb
from pathlib import Path
from typing import Any, Callable

import requests
import yaml

from every_eval_ever.converters.common.publication import (
    publish_evaluation_logs,
)
from every_eval_ever.eval_types import EvaluationLog
from every_eval_ever.helpers import SCHEMA_VERSION, raw_capture
from every_eval_ever.helpers.io import (
    datastore_output_dir,
    datastore_repo_file_path,
)

COLLECTION = 'miqyas-reliability-floor'
SITE = 'https://miqyaslab.com'
REPO = 'Miqyas-Lab/job-trials'
REPO_REVISION = '23994727677fa699b638994bdac71046b2c95f96'
DATASET = 'Miqyas-Lab/miqyas-reliability-floor'
DATASET_REVISION = '79a97b1b4f4c41e9a66ca3fe98ace18abdf10382'

RESULTS = 'findings/rf01-reliability-floor/results.json'
TRIAL = 'trials/rf-01-reliability-floor.yaml'
SCENARIOS = 'corpus/frontdesk_riyadh.jsonl'
REVIEW = 'results/rf01/part2/flag_review.csv'
OUTCOMES = 'conversations.jsonl'

#: The scorer that produced the published outcomes. It is not run here.
SCORER_SHA256 = (
    '9a0ef85bddb5e5f79bd1299c08956f1db2faaf3f4b29070551e564f4c7b195e3'
)
REPEATS = 4
#: Canonical ids from eval-card-registry at 0fab8d3. With one trial pass^1
#: and pass@1 are the same quantity, and the registry keeps one id for both.
METRIC_IDS = {
    1: 'pass-at-1',
    2: 'pass-hat-2',
    3: 'pass-hat-3',
    4: 'pass-hat-4',
}
SETUPS = {
    'base': 'clinic rules in the prompt, no help with dates',
    'table': 'clinic rules and a table of dates in the prompt',
    'tool': 'clinic rules in the prompt, and a find_date tool',
}
#: Facts about the open models that the run records do not carry.
OPEN_MODELS = {
    'jais3-7b': {
        'id': 'inception42/Jais-3-7B',
        'name': 'Jais 3 7B',
        'engine': '7df8b87',
        'sampling': 'jais',
        'file': (
            'Jais-3-7B-Q4_K_M.gguf from IFM/Jais-3-7B-GGUF, whose card names '
            'inception42/Jais-3-7B as the base model'
        ),
        'file_sha256': 'a8caa7fecf38d064f216f66d3d59641c1fbefdca9756af0703f4a872ab852eeb',
        'path': 'adapter (run_v2.py --mode prompted), effort low',
    },
    'fanar-2-27b': {
        'id': 'QCRI/Fanar-2-27B-Instruct',
        'name': 'Fanar 2 27B',
        'engine': '9c9074e',
        'sampling': 'fanar-2',
        'file': (
            'Fanar-2-27B-Instruct-Q4_K_M.gguf, converted by Miqyas Lab from '
            'revision 074005040e9c3511b1c43b4298bef09908285534'
        ),
        'file_sha256': '582453644729b1e1d69cdbc7b37722a06f6ed87b09b135c23468df0591520c00',
        'path': 'adapter (run_v2.py --mode prompted), thinking off',
    },
}

Reader = Callable[[str], bytes]


def fetch(name: str) -> bytes:
    """Return one source file at its pinned revision."""
    if name == OUTCOMES:
        url = (
            f'https://huggingface.co/datasets/{DATASET}/resolve/'
            f'{DATASET_REVISION}/{name}'
        )
    else:
        url = f'https://raw.githubusercontent.com/{REPO}/{REPO_REVISION}/{name}'
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    raw_capture.record(
        url=url,
        content=response.content,
        content_type=response.headers.get('Content-Type'),
    )
    return response.content


def json_lines(content: bytes) -> list[dict[str, Any]]:
    return [json.loads(x) for x in content.decode('utf-8').split('\n') if x]


def as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def stable_uuid(name: str) -> str:
    """Return the same version-4 id for the same setup on every run."""
    digest = hashlib.sha256(name.encode()).digest()
    return str(uuid.UUID(bytes=digest[:16], version=4))


def run_folder(part: dict[str, Any]) -> str:
    if part['reference_only']:
        return f'results/rf01/reference/rf01-ref-{part["key"]}'
    return f'results/rf01/{part["key"]}-rf01-{part["arm"]}'


def pass_hat(successes: list[int], k: int) -> float:
    """Average over scenarios the chance that k of its repeats all succeed."""
    shares = [comb(c, k) / comb(REPEATS, k) for c in successes]
    return sum(shares) / len(shares)


def token_usage(run: dict[str, Any], hosted: bool) -> dict[str, int]:
    """Sum tokens over a conversation.

    llama.cpp reports cached prompt tokens apart from new ones; the hosted
    providers include them in the prompt count.
    """
    steps = run['steps']
    cached = sum(s.get('cached_n') or 0 for s in steps)
    prompt = sum(s.get('prompt_n') or 0 for s in steps)
    prompt += 0 if hosted else cached
    generated = sum(s.get('gen_n') or 0 for s in steps)
    return {
        'input_tokens': prompt,
        'output_tokens': generated,
        'total_tokens': prompt + generated,
        'input_tokens_cache_read': cached,
    }


def make_messages(run: dict[str, Any]) -> list[dict[str, Any]]:
    messages = []
    for index, source in enumerate(run['messages']):
        message = {
            'turn_idx': index,
            'role': source['role'],
            'content': source['content'],
        }
        if source.get('tool_calls'):
            message['tool_calls'] = [
                {
                    'id': call['id'],
                    'name': call['function']['name'],
                    'arguments': {
                        key: as_text(value)
                        for key, value in json.loads(
                            call['function']['arguments']
                        ).items()
                    },
                }
                for call in source['tool_calls']
            ]
        if source.get('tool_call_id'):
            message['tool_call_id'] = [source['tool_call_id']]
        messages.append(message)
    return messages


def make_sample(
    run: dict[str, Any],
    scenario: dict[str, Any],
    success: bool,
    reviewed_errors: list[str],
    link: dict[str, str],
    hosted: bool,
) -> dict[str, Any]:
    prompt = '\n'.join(scenario['turns'])
    reference = [
        json.dumps(scenario['accept'], ensure_ascii=False, sort_keys=True)
    ]
    messages = make_messages(run)
    metadata = {
        'scenario': run['episode'],
        'repeat': str(run['rep']),
        'setup': run['arm'],
        'category': run['category'],
        'language': 'ar',
        'variety': 'Najdi Arabic, written',
        'final_state': as_text(run['final']),
    }
    if not hosted:
        metadata['seed_rule'] = f'1000 + 100 x {run["rep"]} + step'
    if reviewed_errors:
        metadata['critical_errors_after_hand_review'] = '; '.join(
            reviewed_errors
        )
    sample_hash = hashlib.sha256(
        json.dumps(
            {'raw': prompt, 'reference': reference},
            sort_keys=True,
            separators=(',', ':'),
        ).encode()
    ).hexdigest()
    return {
        **link,
        'sample_id': f'{run["episode"]}-rep{run["rep"]}',
        'sample_hash': sample_hash,
        'interaction_type': 'agentic',
        'input': {'raw': prompt, 'reference': reference},
        'messages': messages,
        'answer_attribution': [
            {
                'turn_idx': len(messages) - 1,
                'source': 'messages and metadata.final_state',
                'extracted_value': 'success' if success else 'failure',
                'extraction_method': (
                    'score_v3.py (deterministic code, no model as judge)'
                ),
                'is_terminal': True,
            }
        ],
        'evaluation': {
            'score': float(success),
            'is_correct': success,
            'num_turns': len(run['turns']),
            'tool_calls_count': sum(
                len(m.get('tool_calls', [])) for m in messages
            ),
        },
        'token_usage': token_usage(run, hosted),
        'performance': {
            'latency_ms': round(
                1000 * sum(t['wall_s'] for t in run['turns']), 1
            )
        },
        'metadata': metadata,
    }


def make_model(
    part: dict[str, Any], meta: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    """Return model_info, generation arguments and generation details."""
    if part['reference_only']:
        api = meta['api']
        [returned] = api['models_returned']
        info = {
            'name': returned,
            'id': f'{api["provider"]}/{returned}',
            'developer': api['provider'],
            'inference_platform': api['provider'],
            'additional_details': {
                'deployment_type': 'externally_managed',
                'model_availability': 'closed_weights',
                'model_requested': api['model_requested'],
                'model_returned': returned,
                'role_in_study': 'reference line, not ranked',
            },
        }
        details = {
            'sampling': api['sampling'],
            'effort': ', '.join(api['effort']),
            'endpoint': api['endpoint'],
        }
        return info, {'max_tokens': meta['n_predict']}, details

    model = OPEN_MODELS[part['key']]
    info = {
        'name': model['name'],
        'id': model['id'],
        'developer': model['id'].split('/')[0],
        'inference_engine': {'name': 'llama.cpp', 'version': model['engine']},
        'additional_details': {
            'deployment_type': 'self_deployed',
            'model_availability': 'open_weights',
            'file': model['file'],
            'file_sha256': model['file_sha256'],
            'quantization': 'Q4_K_M',
            'role_in_study': 'open model under test',
        },
    }
    sampling = meta['sampling'][model['sampling']]
    arguments = {
        'temperature': sampling['temperature'],
        'top_p': sampling['top_p'],
        'top_k': sampling['top_k'],
        'max_tokens': meta['n_predict'],
    }
    details = {
        'path': model['path'],
        'sampling': as_text(sampling),
        'hardware': 'one NVIDIA GeForce RTX 4090',
        'seed_rule': (
            "each step's seed is 1000 + 100 x repeat + step; repeats are "
            'numbered 5 to 8'
        ),
    }
    return info, arguments, details


def make_result(
    part: dict[str, Any],
    k: int,
    successes: list[int],
    day: str,
    generation: dict[str, Any],
) -> dict[str, Any]:
    published = part['pass_k'][str(k)]
    score = pass_hat(successes, k)
    if round(100 * score, 1) != published['pct']:
        raise ValueError(
            f'{part["id"]} pass^{k}: {100 * score:.1f} from the '
            f'conversations, {published["pct"]} published'
        )
    name = f'{COLLECTION}.{part["arm"]}'
    low, high = published['ci95_pct']
    return {
        'evaluation_result_id': f'{name}.pass_hat_{k}',
        'evaluation_name': name,
        'evaluation_timestamp': day,
        'source_data': {
            'dataset_name': COLLECTION,
            'source_type': 'hf_dataset',
            'hf_repo': DATASET,
            'samples_number': len(successes),
        },
        'metric_config': {
            'evaluation_description': (
                f'pass^{k}: the chance that {k} of {k} repeats of the same '
                'scenario all succeed. Dental clinic front desk in Riyadh, '
                'multi-turn, with tools; patients write Najdi Arabic. '
                f'Setup: {SETUPS[part["arm"]]}.'
            ),
            'metric_id': METRIC_IDS[k],
            'metric_name': f'pass^{k}',
            'metric_kind': 'pass_rate',
            'metric_unit': 'proportion',
            'metric_parameters': {'k': k, 'repeats': REPEATS},
            'lower_is_better': False,
            'score_type': 'continuous',
            'min_score': 0.0,
            'max_score': 1.0,
            'additional_details': {
                'estimator': (
                    'for each scenario with c successes in 4 runs, '
                    'C(c,k)/C(4,k), averaged over the '
                    f'{len(successes)} scenarios'
                )
            },
        },
        'score_details': {
            'score': score,
            'details': {
                'published_percent': str(published['pct']),
                'conversations': str(REPEATS * len(successes)),
                'conversations_correct': str(sum(successes)),
            },
            'uncertainty': {
                'confidence_interval': {
                    'lower': round(low / 100, 3),
                    'upper': round(high / 100, 3),
                    'confidence_level': 0.95,
                    'method': (
                        'cluster bootstrap over scenarios, percentile, seed '
                        '7; as published, rounded to 0.1 point'
                    ),
                },
                'num_samples': len(successes),
                'num_bootstrap_samples': 4000,
            },
        },
        'generation_config': generation,
    }


def convert(read: Reader, output_dir: Path, retrieved: str) -> list[Path]:
    """Convert every published setup and write the batch under *output_dir*.

    The batch is all or nothing: a checksum, count or score that does not
    match the published study raises before any file is written.
    """
    study = json.loads(read(RESULTS))['part2']
    registered_tools = yaml.safe_load(read(TRIAL))['job']['tools']
    scenarios = {
        s['id']: s for s in json_lines(read(SCENARIOS)) if s['split'] == 'test'
    }
    outcomes = {
        (r['model'], r['setup'], r['scenario'], r['repeat']): r['success']
        for r in json_lines(read(OUTCOMES))
    }
    reviewed = defaultdict(list)
    review = io.StringIO(read(REVIEW).decode('utf-8-sig'), newline='')
    for row in csv.DictReader(review):
        if row['confirmed_1_or_0'] == '1':
            key = (row['model'], row['arm'], row['episode'], int(row['rep']))
            reviewed[key].append(row['flag'])

    logs, file_uuids = [], []
    with tempfile.TemporaryDirectory() as staging:
        for part in study['parts']:
            folder, hosted = run_folder(part), part['reference_only']
            content = read(f'{folder}/runs.jsonl')
            if hashlib.sha256(content).hexdigest() != part['runs_sha256']:
                raise ValueError(f'{folder}: not the published runs')
            meta = json.loads(read(f'{folder}/meta.json'))
            runs = sorted(
                (r for r in json_lines(content) if r['arm'] == part['arm']),
                key=lambda r: (r['episode'], r['rep']),
            )
            by_scenario = defaultdict(dict)
            for run in runs:
                key = (part['name'], run['arm'], run['episode'], run['rep'])
                by_scenario[run['episode']][run['rep']] = outcomes[key]
            if (
                len(runs) != part['conversations']
                or len(by_scenario) != part['scenarios']
                or any(len(v) != REPEATS for v in by_scenario.values())
            ):
                raise ValueError(f'{folder}: a conversation is missing')
            successes = [sum(v.values()) for v in by_scenario.values()]

            info, arguments, details = make_model(part, meta)
            tools = [t for t in registered_tools if t[:9] != 'find_date']
            if part['arm'] == 'tool':
                tools.append('find_date')
            generation = {
                'generation_args': {
                    **arguments,
                    'prompt_template': meta['system_prompts'][part['arm']],
                    'agentic_eval_config': {
                        'available_tools': [{'name': t} for t in tools]
                    },
                },
                'additional_details': {
                    **details,
                    'max_steps_per_patient_message': str(meta['max_steps']),
                },
            }
            day = min(r['ts'] for r in runs)[:10]
            evaluation_id = f'{COLLECTION}/{info["id"]}/{part["arm"]}/rf-01'
            file_uuid = stable_uuid(evaluation_id)
            results = [
                make_result(part, k, successes, day, generation)
                for k in METRIC_IDS
            ]
            # Lines link to pass^1 only: pass^2 to pass^4 come from the same
            # conversations grouped by scenario, so a copy per k adds nothing.
            link = {
                'schema_version': SCHEMA_VERSION,
                'evaluation_id': evaluation_id,
                'model_id': info['id'],
                'evaluation_name': results[0]['evaluation_name'],
                'evaluation_result_id': results[0]['evaluation_result_id'],
            }
            lines = []
            for run in runs:
                key = (part['name'], run['arm'], run['episode'], run['rep'])
                sample = make_sample(
                    run,
                    scenarios[run['episode']],
                    outcomes[key],
                    reviewed[key],
                    link,
                    hosted,
                )
                lines.append(json.dumps(sample, ensure_ascii=False) + '\n')
            blob = ''.join(lines).encode()
            route = (COLLECTION, info['id'], info['developer'])
            staged = datastore_output_dir(Path(staging), *route)
            staged.mkdir(parents=True, exist_ok=True)
            samples_name = f'{file_uuid}_samples.jsonl'
            (staged / samples_name).write_bytes(blob)

            provenance = {
                'study_page': f'{SITE}/en/findings/rf01-reliability-floor/',
                'corrections': f'{SITE}/errata/',
                'dataset': f'https://huggingface.co/datasets/{DATASET}',
                'repository': f'https://github.com/{REPO}',
                'registration': (
                    f'{TRIAL}, registered 2026-12-26 before any run'
                ),
                'earlier_release': (
                    'Job Trial #2, same scenarios, '
                    'https://doi.org/10.5281/zenodo.25299282'
                ),
                'scorer': f'score_v3.py, sha256 {SCORER_SHA256}',
                'scorer_history': (
                    'score_v3 corrects six faults of score_v2, see the study '
                    'page (Erratum #1)'
                ),
                'runs_sha256': part['runs_sha256'],
                'licence': 'MIT',
                'scope': (
                    'numbers only, no verdict; one job, one city, one written '
                    'variety; scripted patients'
                ),
            }
            if hosted:
                provenance['reference_line'] = (
                    'closed models run in one setup for context; not ranked'
                )
            logs.append(
                EvaluationLog.model_validate(
                    {
                        'schema_version': SCHEMA_VERSION,
                        'evaluation_id': evaluation_id,
                        'evaluation_timestamp': day,
                        'retrieved_timestamp': retrieved,
                        'source_metadata': {
                            'source_name': (
                                'Miqyas Lab, Reliability Floor (rf-01)'
                            ),
                            'source_type': 'evaluation_run',
                            'source_organization_name': 'Miqyas Lab',
                            'source_organization_url': SITE,
                            'evaluator_relationship': 'third_party',
                            'additional_details': provenance,
                        },
                        'eval_library': {
                            'name': 'miqyas-job-trials',
                            'version': meta['harness']['commit'],
                            'additional_details': {
                                'repository': f'https://github.com/{REPO}'
                            },
                        },
                        'model_info': info,
                        'evaluation_results': results,
                        'detailed_evaluation_results': {
                            'format': 'jsonl',
                            'file_path': datastore_repo_file_path(
                                *route, samples_name
                            ),
                            'hash_algorithm': 'sha256',
                            'checksum': hashlib.sha256(blob).hexdigest(),
                            'total_rows': len(lines),
                        },
                    }
                )
            )
            file_uuids.append(file_uuid)
        total = sum(log.detailed_evaluation_results.total_rows for log in logs)
        if total != study['conversations']:
            raise ValueError(
                f'{total} conversations, {study["conversations"]} published'
            )
        return publish_evaluation_logs(
            logs,
            output_dir,
            file_uuids,
            staged_output_dir=staging,
            collection_override=COLLECTION,
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--output-dir',
        type=Path,
        default=Path('/tmp/miqyas-reliability-floor/data'),
        help='the data directory; the collection folder is added below it',
    )
    parser.add_argument(
        '--input-dir',
        type=Path,
        help='read the source files from this folder instead of the network',
    )
    parser.add_argument(
        '--retrieved-timestamp',
        default=None,
        help='Unix time to record, to reproduce an earlier conversion',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    def read_local(name: str) -> bytes:
        return (args.input_dir / name).read_bytes()

    read = fetch if args.input_dir is None else read_local
    retrieved = args.retrieved_timestamp or str(time.time())
    paths = convert(read, args.output_dir, retrieved)
    print(f'wrote {len(paths)} records under {args.output_dir}')


if __name__ == '__main__':
    main()
