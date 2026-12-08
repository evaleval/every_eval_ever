"""Instance-level adapter for converting lm-eval per-sample logs."""

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from every_eval_ever import io as eee_io
from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.metrics import infer_item_score_type
from every_eval_ever.eval_types import (
    DetailedEvaluationResults,
    Format,
    HashAlgorithm,
)
from every_eval_ever.helpers.io import flat_object_path
from every_eval_ever.instance_level_types import (
    AnswerAttributionItem,
    Evaluation,
    Input,
    InstanceLevelEvaluationLog,
    InteractionType,
    Output,
)

from .utils import evaluation_result_id


class LMEvalInstanceLevelAdapter:
    """Converts lm-eval per-sample JSONL to instance-level every_eval_ever format."""

    def transform_samples(
        self,
        samples_path: Union[str, Path],
        evaluation_id: str,
        model_id: str,
        task_name: str,
        run_uuid: Optional[str] = None,
    ) -> List[InstanceLevelEvaluationLog]:
        """Transform a samples JSONL file into instance-level logs."""
        samples_path = Path(samples_path)
        resolved_run_uuid = run_uuid or str(uuid.uuid4())
        results = []

        with open(samples_path) as f:
            for line in f:
                if not line.strip():
                    continue
                sample = json.loads(line)
                results.extend(
                    self._transform_sample(
                        sample,
                        evaluation_id,
                        model_id,
                        task_name,
                        resolved_run_uuid,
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
        Otherwise file_uuid is required so the items file shares the
        aggregate run_uuid and declares its canonical location under
        flat/objects/.
        """
        del collection, developer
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
        repository_file_path = flat_object_path(
            file_uuid, suffix=eee_io.ITEMS_SUFFIX
        )

        logs = self.transform_samples(
            samples_path,
            evaluation_id,
            model_id,
            task_name,
            run_uuid=file_uuid,
        )
        if not logs:
            return None

        out_file = Path(output_dir) / repository_file_path
        out_file.parent.mkdir(parents=True, exist_ok=True)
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

        item_score_type = infer_item_score_type(
            (log.evaluation.score for log in logs),
            (log.evaluation_result_id for log in logs),
        )
        return DetailedEvaluationResults(
            format=Format.jsonl,
            file_path=repository_file_path,
            item_score_type=item_score_type,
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
        run_uuid: str,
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

        # Extract model output
        raw_output = self._extract_output(sample)

        metrics = sample.get('metrics', [])
        scored = [
            (metric_name, float(sample[metric_name]))
            for metric_name in metrics
            if isinstance(sample.get(metric_name), (int, float))
        ]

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

        answer_attribution = [
            AnswerAttributionItem(
                source='output.raw',
                extracted_value=raw_output,
                extraction_method=extraction_method,
                is_terminal=True,
            )
        ]

        # A sample whose metrics are all non-numeric still belongs in the
        # sidecar, with no aggregate result to point at.
        emissions = scored or [(None, 0.0)]

        return [
            InstanceLevelEvaluationLog(
                schema_version=SCHEMA_VERSION,
                run_uuid=run_uuid,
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
                answer_attribution=answer_attribution,
                evaluation=Evaluation(score=score),
                metadata={
                    'doc_hash': str(sample.get('doc_hash', '')),
                    'prompt_hash': str(sample.get('prompt_hash', '')),
                    'target_hash': str(sample.get('target_hash', '')),
                    'filter': str(filter_name),
                    'lm_eval_metrics': json.dumps(
                        {m: sample.get(m) for m in metrics if m in sample}
                    ),
                },
            )
            for metric_name, score in emissions
        ]

    def _is_multiple_choice(self, sample: dict[str, Any]) -> bool:
        """Check if a sample is multiple-choice by inspecting the arguments structure."""
        arguments = sample.get('arguments', {})
        return len(arguments) > 1 and 'gen_args_1' in arguments

    def _extract_output(self, sample: dict[str, Any]) -> str:
        """Extract the model's output from a sample."""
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
                selected_idx = log_probs.index(max(log_probs))
                # Return the choice text from arguments if available
                choices = self._extract_choices(sample)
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
