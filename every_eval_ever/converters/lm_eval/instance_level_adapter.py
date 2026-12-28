"""Instance-level adapter for converting lm-eval per-sample logs."""

import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    Format,
    HashAlgorithm,
)
from every_eval_ever.helpers.io import datastore_repo_file_path
from every_eval_ever.instance_level_types import (
    AnswerAttributionItem,
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    InteractionType,
    Output,
)

from .utils import evaluation_result_id

# Binary correctness metric names in lm-evaluation-harness whose per-sample
# score in {0.0, 1.0} represents a true correctness verdict under v0.3.0.
_BINARY_CORRECTNESS_METRIC_NAMES: frozenset[str] = frozenset(
    {
        'acc',
        'acc_all',
        'acc_norm',
        'accuracy',
        'contains',
        'correct',
        'em',
        'exact_match',
        'flexible_match',
        'ifeval_strict_accuracy',
        'inst_level_loose_acc',
        'inst_level_strict_acc',
        'is_correct',
        'math_verify',
        'mc1',
        'mc2',
        'pass',
        'passed',
        'prefix_exact_match',
        'prompt_level_loose_acc',
        'prompt_level_strict_acc',
        'quasi_exact_match',
        'strict_match',
    }
)
_BINARY_CORRECTNESS_METRIC_PREFIXES: tuple[str, ...] = ('pass@', 'pass_at_')

# Continuous, graded, or error metrics where even a 1.0 sample value is never
# a binary correctness claim.
_NON_BINARY_METRIC_NAMES: frozenset[str] = frozenset(
    {
        'bertscore',
        'bits_per_byte',
        'bleu',
        'brier_score',
        'byte_perplexity',
        'cer',
        'chrf',
        'chrf++',
        'cider',
        'edit_distance',
        'error',
        'errored',
        'f1',
        'f1_score',
        'fail',
        'failed',
        'kendall',
        'loglikelihood',
        'mae',
        'matthews_corrcoef',
        'meteor',
        'mse',
        'pearson',
        'perplexity',
        'rmse',
        'rouge',
        'rouge1',
        'rouge2',
        'rouge_l',
        'rougel',
        'rougelsum',
        'sacrebleu',
        'spearman',
        'std',
        'stderr',
        'ter',
        'wer',
        'word_perplexity',
    }
)
_NON_BINARY_METRIC_PREFIXES: tuple[str, ...] = (
    'bertscore_',
    'bleu_',
    'chrf_',
    'rouge',
)


def _is_correct_for_metric(
    metric_name: str | None,
    score: float,
    raw_value: Any = None,
) -> bool:
    """Decide ``is_correct`` for an lm-eval sample metric under v0.3.0.

    Graded, continuous, error/failure, and non-binary metrics always emit
    ``False``; only known binary correctness metrics with ``score == 1.0``
    (or boolean ``True``) emit ``True``.
    """
    if metric_name is None or score not in (0.0, 1.0):
        return False
    base = metric_name.split(',', 1)[0].strip().lower()
    if (
        base in _NON_BINARY_METRIC_NAMES
        or base.startswith(_NON_BINARY_METRIC_PREFIXES)
        or base.endswith('_stderr')
    ):
        return False
    if base in _BINARY_CORRECTNESS_METRIC_NAMES or base.startswith(
        _BINARY_CORRECTNESS_METRIC_PREFIXES
    ):
        if isinstance(raw_value, bool):
            return bool(raw_value)
        if isinstance(raw_value, list):
            # A mean of 1.0 is not enough: [2, 0] averages 1.0 but no
            # part is a correct binary verdict. Every part must be 1.
            return bool(raw_value) and all(
                (part is True)
                or (
                    isinstance(part, (int, float))
                    and not isinstance(part, bool)
                    and part == 1
                )
                for part in raw_value
            )
        return score == 1.0
    return False


def _metric_score(value: Any) -> float | None:
    """Return a sample metric's score, or ``None`` when it has none.

    Some lm-eval tasks report a list of per-part scores for one sample
    (LingOly ``exact_match``); the row score is their mean, and the raw
    list stays in metadata.
    Boolean parts score as 1.0/0.0, the same canonicalization a scalar
    boolean gets. Non-finite values, scalar or in a list, have no score.
    """

    def finite_number(part: Any) -> float | None:
        if isinstance(part, bool):
            return float(part)
        if not isinstance(part, (int, float)):
            return None
        try:
            number = float(part)
        except OverflowError:
            return None
        return number if math.isfinite(number) else None

    scalar = finite_number(value)
    if scalar is not None:
        return scalar
    if isinstance(value, list) and value:
        parts = [finite_number(part) for part in value]
        if all(part is not None for part in parts):
            try:
                mean = math.fsum(parts) / len(parts)
            except OverflowError:
                # Finite parts can sum past float range while their mean
                # is finite, e.g. [1e308, 1e308]; scale before summing.
                mean = math.fsum(part / len(parts) for part in parts)
            return mean if math.isfinite(mean) else None
    return None


class LMEvalInstanceLevelAdapter:
    """Converts lm-eval per-sample JSONL to instance-level every_eval_ever format."""

    def transform_samples(
        self,
        samples_path: Union[str, Path],
        evaluation_id: str,
        model_id: str,
        task_name: str,
    ) -> List[InstanceLevelEvaluationLog]:
        """Transform a samples JSONL file into instance-level logs."""
        samples_path = Path(samples_path)
        results = []

        with open(samples_path) as f:
            for line in f:
                if not line.strip():
                    continue
                sample = json.loads(line)
                results.extend(
                    self._transform_sample(
                        sample, evaluation_id, model_id, task_name
                    )
                )

        return results

    def transform_and_save(
        self,
        samples_path: Union[str, Path],
        evaluation_id: str,
        model_id: str,
        task_name: str,
        output_dir: Optional[Union[str, Path]] = None,
        file_uuid: Optional[str] = None,
        collection: Optional[str] = None,
        developer: Optional[str] = None,
    ) -> Optional[DetailedEvaluationResults]:
        """Transform samples and save to JSONL, returning a DetailedEvaluationResults pointer.

        If output_dir is None, returns None (skips instance-level output).
        Otherwise file_uuid and collection are required so the samples file
        shares the aggregate UUID and declares its canonical location under
        data/.
        """
        if output_dir is None:
            return None
        if file_uuid is None:
            raise ValueError(
                'file_uuid is required when writing lm-eval samples'
            )
        try:
            parsed_uuid = uuid.UUID(file_uuid)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f'invalid file_uuid: {file_uuid!r}') from exc
        if parsed_uuid.version != 4:
            raise ValueError(f'file_uuid must be UUIDv4: {file_uuid!r}')
        file_uuid = str(parsed_uuid)
        expected_name = f'{file_uuid}_samples.jsonl'
        repository_file_path = datastore_repo_file_path(
            collection,
            model_id,
            developer,
            expected_name,
        )

        logs = self.transform_samples(
            samples_path, evaluation_id, model_id, task_name
        )
        if not logs:
            return None

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / expected_name
        serialized = '\n'.join(
            json.dumps(
                log.model_dump(mode='json'),
                ensure_ascii=False,
                allow_nan=False,
            )
            for log in logs
        )
        out_file.write_text(serialized + '\n', encoding='utf-8')

        file_hash = hashlib.sha256(out_file.read_bytes()).hexdigest()

        return DetailedEvaluationResults(
            format=Format.jsonl,
            file_path=repository_file_path,
            hash_algorithm=HashAlgorithm.sha256,
            checksum=file_hash,
            total_rows=len(logs),
        )

    def _transform_sample(
        self,
        sample: Dict[str, Any],
        evaluation_id: str,
        model_id: str,
        task_name: str,
    ) -> List[InstanceLevelEvaluationLog]:
        """Transform one lm-eval sample into a row per metric it reports.

        The schema asks for one instance record per aggregate result the sample
        contributed to. lm-eval stores each metric's own value on the sample,
        so every row carries the score its own result aggregates.
        """
        # Extract prompt from arguments
        arguments = sample.get('arguments', {})
        prompt = ''
        if arguments:
            first_arg = arguments.get('gen_args_0', {})
            prompt = first_arg.get('arg_0', '')

        target = str(sample.get('target', ''))

        metrics = sample.get('metrics', [])
        scored = []
        for metric_name in metrics:
            score = _metric_score(sample.get(metric_name))
            if score is not None:
                scored.append((metric_name, score, sample[metric_name]))

        # Build sample hash from input + reference for cross-model comparison
        hash_input = json.dumps(
            {'raw': prompt, 'reference': target}, sort_keys=True
        )
        sample_hash = hashlib.sha256(hash_input.encode()).hexdigest()

        # Build evaluation_name: include filter if not "none"
        filter_name = sample.get('filter', 'none')
        eval_name = task_name
        if filter_name != 'none':
            eval_name = f'{task_name}/{filter_name}'

        # Build answer attribution
        # For lm-eval, the answer is always extracted from the model's single-turn output.
        # The extraction_method depends on the filter applied.
        extraction_method = 'none'
        if filter_name != 'none':
            extraction_method = filter_name

        # A sample whose metrics are all non-numeric still belongs in the
        # sidecar, with no aggregate result to point at.
        emissions = [
            (*row, self._extract_output(sample, row[0]))
            for row in scored or [(None, 0.0, None)]
        ]

        return [
            InstanceLevelEvaluationLog(
                schema_version=SCHEMA_VERSION,
                evaluation_id=evaluation_id,
                model_id=model_id,
                evaluation_name=eval_name,
                evaluation_result_id=(
                    evaluation_result_id(metric_name, filter_name)
                    if metric_name is not None
                    else None
                ),
                sample_id=str(sample.get('doc_id', 0)),
                sample_hash=sample_hash,
                interaction_type=InteractionType.single_turn,
                input=Input(
                    raw=prompt,
                    reference=[target],
                    choices=self._extract_choices(sample),
                ),
                output=Output(raw=[raw_output]),
                answer_attribution=[
                    AnswerAttributionItem(
                        turn_idx=0,
                        source='output.raw',
                        extracted_value=raw_output,
                        extraction_method=extraction_method,
                        is_terminal=True,
                    )
                ],
                evaluation=Evaluation(
                    score=score,
                    is_correct=_is_correct_for_metric(
                        metric_name, score, raw_value
                    ),
                ),
                metadata={
                    'doc_hash': str(sample.get('doc_hash', '')),
                    'prompt_hash': str(sample.get('prompt_hash', '')),
                    'target_hash': str(sample.get('target_hash', '')),
                    'filter': str(filter_name),
                    'lm_eval_metrics': json.dumps(
                        {m: sample.get(m) for m in metrics if m in sample}
                    ),
                    # The synthetic unscored row carries score 0.0 only
                    # because the schema requires a float; flag it so
                    # readers do not treat that 0.0 as measured.
                    **(
                        {'lm_eval_unscored': True}
                        if metric_name is None
                        else {}
                    ),
                },
            )
            for metric_name, score, raw_value, raw_output in emissions
        ]

    def _is_multiple_choice(self, sample: dict[str, Any]) -> bool:
        """Check if a sample is multiple-choice by inspecting the arguments structure."""
        arguments = sample.get('arguments', {})
        return len(arguments) > 1 and 'gen_args_1' in arguments

    def _extract_output(
        self, sample: dict[str, Any], metric_name: str | None = None
    ) -> str:
        """Extract the model's output from a sample, as the metric scored it."""
        filtered_resps = sample.get('filtered_resps', [])
        resps = sample.get('resps', [])

        if self._is_multiple_choice(sample):
            # For multiple-choice, find the selected choice index from filtered_resps.
            # Each entry is [log_prob, is_greedy]; the model picks the highest log_prob.
            source = filtered_resps if filtered_resps else resps
            if not source:
                return ''
            try:
                log_probs = []
                for resp in source:
                    if isinstance(resp, list) and resp:
                        val = resp[0] if isinstance(resp[0], list) else resp
                        log_probs.append(float(val[0]))
                    else:
                        log_probs.append(float('-inf'))
                choices = self._extract_choices(sample)
                # acc_norm picks the highest log_prob per character of choice
                if metric_name == 'acc_norm' and choices:
                    log_probs = [
                        lp / len(choice) if choice else float('-inf')
                        for lp, choice in zip(log_probs, choices)
                    ]
                selected_idx = log_probs.index(max(log_probs))
                # Return the choice text from arguments if available
                if choices and selected_idx < len(choices):
                    return choices[selected_idx]
                return str(selected_idx)
            except (ValueError, TypeError, IndexError):
                return str(filtered_resps)

        # For generation tasks, use the first response
        source = filtered_resps if filtered_resps else resps
        if not source:
            return ''

        first = source[0]
        if isinstance(first, list):
            return str(first[0]) if first else ''
        return str(first)

    def _extract_choices(self, sample: dict[str, Any]) -> list[str] | None:
        """Extract multiple choice options from arguments structure."""
        arguments = sample.get('arguments', {})
        if not self._is_multiple_choice(sample):
            return None
        # Collect arg_1 (continuation text) from each gen_args_N in order
        choices = []
        idx = 0
        while f'gen_args_{idx}' in arguments:
            arg = arguments[f'gen_args_{idx}']
            if 'arg_1' in arg:
                choices.append(str(arg['arg_1']).strip())
            idx += 1
        return choices if choices else None
