"""RAGAS adapter: converts RAGAS evaluation exports to every_eval_ever."""

import csv
import hashlib
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Union

from every_eval_ever.converters import SCHEMA_VERSION
from every_eval_ever.converters.common.adapter import (
    AdapterMetadata,
    BaseEvaluationAdapter,
    SupportedLibrary,
)
from every_eval_ever.converters.common.metrics import (
    CANONICAL_METRIC_IDS,
    DISPERSION_METRICS,
    LOWER_IS_BETTER,
    METRIC_KINDS,
    METRIC_UNITS,
    SHARED_METRIC_BOUNDS,
    count_unknown_bounds,
    metric_config_fields,
)
from every_eval_ever.eval_types import (
    EvalLibrary,
    EvaluationLog,
    EvaluationResult,
    EvaluatorRelationship,
    MetricConfig,
    ModelInfo,
    ScoreDetails,
    SourceDataPrivate,
    SourceMetadata,
    SourceType,
    StandardError,
    Uncertainty,
)
from every_eval_ever.helpers.io import (
    SourceConversionResult,
    SourceRecordFailure,
)

from .utils import parse_score

RAGAS_HARNESS_ID = 'ragas'

# Columns of a RAGAS export that carry the evaluation dataset rather than a
# metric score: the fields of ragas' SingleTurnSample and MultiTurnSample,
# which is what EvaluationResult.to_pandas() writes next to one score
# column per metric.
DATASET_COLUMNS = frozenset(
    {
        'user_input',
        'retrieved_contexts',
        'reference_contexts',
        'retrieved_context_ids',
        'reference_context_ids',
        'response',
        'multi_responses',
        'reference',
        'reference_tool_calls',
        'reference_topics',
        # The schema documents the field for single turn samples as
        # `rubric`; the model field is `rubrics`. Both spellings are
        # dataset fields.
        'rubric',
        'rubrics',
        'persona_name',
        'query_style',
        'query_length',
    }
)

# Bounds are asserted only where RAGAS' own implementation fixes the scale:
# each metric below is a ratio of counts, an F beta over statement
# verdicts, or a mean of a boolean mask, verified in RAGAS' source.
# Metrics whose scores are embedding
# similarities (answer_relevancy, answer_similarity) are left out
# deliberately, because RAGAS does not clip them to
# [0, 1]. answer_correctness
# is left out for the same reason: it is a weighted average of an F beta
# with that same unclipped similarity, so the average is not confined to
# [0, 1] either. Anything unlisted keeps unknown bounds (counted in
# source_metadata) rather than inheriting a range it may not have.
RAGAS_METRIC_BOUNDS: dict[str, tuple[float, float]] = {
    'faithfulness': (0.0, 1.0),
    'context_precision': (0.0, 1.0),
    'context_recall': (0.0, 1.0),
    'factual_correctness': (0.0, 1.0),
    # A mean of a boolean mask (statements both faithful to a noisy
    # context and incorrect), so also confined to [0, 1]; it is the one
    # RAGAS metric here that is better at lower values, which the
    # shared polarity table records.
    'noise_sensitivity': (0.0, 1.0),
}

# The bounds a published record asserts for a metric: the shared
# table layered under this converter's own, the same merge
# metric_config_fields performs. Enforcement reads this table, so
# a score is checked against the range its record will carry.
EFFECTIVE_METRIC_BOUNDS: dict[str, tuple[float, float]] = {
    **SHARED_METRIC_BOUNDS,
    **RAGAS_METRIC_BOUNDS,
}

# The metric names ragas 0.4.4 ships, declared anywhere in its
# metrics tree (the modules and the collections subtree, including
# the predefined aspect critics and the default rubric names): the
# names a column can carry because ragas defines the metric. The
# set is deliberately overinclusive (``prompt-helper`` and base names
# declared in the tree are in it), so the source_metadata entry
# built from it errs toward not flagging a column. Enumerated from
# the v0.4.4 tag; the harvest and the list are recorded in the
# converter's gate record.
RAGAS_METRIC_CATALOGUE: frozenset[str] = frozenset(
    {
        'agent_goal_accuracy',
        'answer_accuracy',
        'answer_correctness',
        'answer_relevancy',
        'answer_similarity',
        'base_metric',
        'bleu_score',
        'chrf_score',
        'coherence',
        'conciseness',
        'context_entity_recall',
        'context_precision',
        'context_precision_with_reference',
        'context_precision_without_reference',
        'context_recall',
        'context_recall_classification',
        'context_relevance',
        'context_utilization',
        'correctness',
        'data_compare_score',
        'domain_specific_rubrics',
        'exact_match',
        'example_metric',
        'extract_keyphrases',
        'factual_correctness',
        'faithful_rate',
        'faithfulness',
        'faithfulness_with_hhem',
        'generate_answers',
        'generate_questions',
        'harmfulness',
        'id_based_context_precision',
        'id_based_context_recall',
        'instance_rubrics',
        'instance_specific_rubrics',
        'llm_context_precision_with_reference',
        'llm_context_precision_without_reference',
        'llm_sql_equivalence_with_reference',
        'maliciousness',
        'multi_modal_faithfulness',
        'multi_modal_relevance',
        'noise_sensitivity',
        'non_llm_context_precision_with_reference',
        'non_llm_context_recall',
        'non_llm_string_similarity',
        'nv_accuracy',
        'nv_context_relevance',
        'nv_response_groundedness',
        'quoted_spans_alignment',
        'relevance_rate',
        'response_groundedness',
        'rouge_score',
        'rubrics_score_with_reference',
        'rubrics_score_without_reference',
        'semantic_similarity',
        'sql_semantic_equivalence',
        'string_present',
        'summary_score',
        'text_entity_extraction',
        'tool_call_accuracy',
        'tool_call_f1',
        'topic_adherence',
    }
)

# The mode decorated spellings RAGAS 0.4.4's evaluate() emits for
# its shipped mode metrics: the score key is "name(mode=value)"
# (evaluation.py at the v0.4.4 tag). The converter parses the
# decoration generically (see _split_mode_decoration); these
# spellings are listed so that a case variant of a shipped form is
# rejected by name like any other recognized column.
_MODE_DECORATED_NAMES: frozenset[str] = frozenset({
    'data_compare_score(mode=columns)',
    'data_compare_score(mode=rows)',
    'factual_correctness(mode=f1)',
    'factual_correctness(mode=precision)',
    'factual_correctness(mode=recall)',
    'noise_sensitivity(mode=irrelevant)',
    'noise_sensitivity(mode=relevant)',
    'rouge_score(mode=fmeasure)',
    'rouge_score(mode=precision)',
    'rouge_score(mode=recall)',
    'topic_adherence(mode=f1)',
    'topic_adherence(mode=precision)',
    'topic_adherence(mode=recall)',
})

_MODE_DECORATION = re.compile(r'^(?P<base>.+)\(mode=(?P<mode>[^()]*)\)$')


def _split_mode_decoration(name: str) -> tuple[str, str | None]:
    """Split a RAGAS mode decorated score column name.

    RAGAS' evaluate() keys a mode metric's scores as
    "name(mode=value)"; every other column name is returned
    unchanged, with None for the mode.
    """
    match = _MODE_DECORATION.match(name)
    if match is None:
        return name, None
    return match.group('base'), match.group('mode')

# Column names of the RAGAS dataset format from before 0.2
# (question / contexts /
# answer / ground_truths). An export carrying them is a different format
# from the one this converter reads; it is rejected by name rather than
# silently misread, since none of those columns is a dataset field here
# and they would otherwise be mistaken for metric columns.
LEGACY_DATASET_COLUMNS = frozenset(
    {'question', 'contexts', 'answer', 'ground_truths'}
)

# Every column name this converter or the shared tables recognize,
# keyed by casefolded spelling: the dataset fields, the names from
# before 0.2, this converter's bounded and mode decorated metrics, the
# ragas 0.4.4 catalogue, and the shared tables' keys (bounds,
# polarity, canonical ids, kinds, dispersion, units). A header
# that differs from one of these only by letter case is a mangled
# export, not a new metric; _load_file rejects it by name.
_RECOGNIZED_COLUMN_NAMES: dict[str, str] = {
    name.casefold(): name
    for name in (
        DATASET_COLUMNS
        | LEGACY_DATASET_COLUMNS
        | RAGAS_METRIC_BOUNDS.keys()
        | _MODE_DECORATED_NAMES
        | RAGAS_METRIC_CATALOGUE
        | SHARED_METRIC_BOUNDS.keys()
        | LOWER_IS_BETTER
        | CANONICAL_METRIC_IDS.keys()
        | METRIC_KINDS.keys()
        | DISPERSION_METRICS
        | METRIC_UNITS.keys()
    )
}


class RagasAdapter(BaseEvaluationAdapter):
    """Converts RAGAS evaluation exports to every_eval_ever format.

    The input is the CSV a user writes from ``EvaluationResult.to_pandas()``
    (the documented way to take a RAGAS run's results out of the library):
    one row per evaluated sample, the dataset fields as columns, and one
    score column per metric. One CSV becomes one EvaluationLog with one
    EvaluationResult per metric column; the score is the mean of the
    scores recorded for each sample, skipping samples the metric
    did not score, which is the same mean RAGAS itself reports for
    the run, computed while skipping NaN values.

    The export does not record the model under test, so the operator
    supplies it as ``model_id`` in the converter metadata; nothing about
    the model is inferred from the file.
    """

    def __init__(self) -> None:
        """Create an adapter with no export loaded yet."""
        super().__init__()
        self._source_name: str | None = None
        self._source_hash: str | None = None

    @property
    def metadata(self) -> AdapterMetadata:
        """Return metadata about this adapter."""
        return AdapterMetadata(
            name='RAGAS to every_eval_ever Adapter',
            version='1.0.0',
            supported_library_versions=['0.4.4'],
            description=(
                'Converts RAGAS evaluation exports (the CSV written from '
                'EvaluationResult.to_pandas()) to the every_eval_ever schema'
            ),
        )

    @property
    def supported_library(self) -> SupportedLibrary:
        """Return the library this adapter supports."""
        return SupportedLibrary.RAGAS

    def _load_file(self, file_path: Path) -> list[dict[str, Any]]:
        """Load a RAGAS export CSV as a list of row dicts.

        The header is validated on the way in: duplicate column names
        (which csv would silently collapse, dropping a metric), surplus
        fields in a row, a missing ``user_input`` column, and the dataset
        column names from before 0.2 are all rejected by name rather
        than misread.
        """
        with open(file_path, 'r', encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            header = reader.fieldnames or []
            duplicates = sorted(
                {name for name in header if header.count(name) > 1}
            )
            if duplicates:
                raise ValueError(
                    'RAGAS export has duplicate column name(s): '
                    + ', '.join(duplicates)
                )
            for name in header:
                self._validate_header_name(name)
            legacy = sorted(LEGACY_DATASET_COLUMNS.intersection(header))
            if legacy:
                raise ValueError(
                    'Unsupported RAGAS export format: column(s) '
                    + ', '.join(legacy)
                    + ' belong to the pre-0.2 dataset format; this '
                    'converter reads EvaluationResult.to_pandas() exports '
                    'with user_input/response columns'
                )
            if 'user_input' not in header:
                raise ValueError(
                    'RAGAS export has no user_input column; not an '
                    'EvaluationResult.to_pandas() export'
                )
            rows = []
            for row in reader:
                if None in row:
                    raise ValueError(
                        'RAGAS export has a row with more fields than '
                        'the header'
                    )
                if any(value is None for value in row.values()):
                    raise ValueError(
                        'RAGAS export has a row with fewer fields than '
                        'the header'
                    )
                rows.append(dict(row))
            return self._drop_index_column(rows, header)

    @staticmethod
    def _validate_header_name(name: str) -> None:
        """Reject a column name in a mangled form, by name.

        Three forms are rejected: a name carrying surrounding
        whitespace; an index column name in any but the exact byte
        form pandas writes (the empty name and ``Unnamed: N``, which
        _drop_index_column governs and which are exempt here); and
        a name that differs from a recognized column name only by
        letter case. Read byte for byte, any of the three would
        publish under a mangled metric identity without the bounds
        or polarity the recognized name carries.
        """
        if name == '' or name.startswith('Unnamed: '):
            return
        if name != name.strip():
            raise ValueError(
                f'RAGAS export column name {name!r} carries '
                'surrounding whitespace; not a RAGAS score export'
            )
        if name.casefold().startswith('unnamed:'):
            raise ValueError(
                f'RAGAS export column name {name!r} is an '
                'index-column name in a non-standard form; not a '
                'RAGAS score export'
            )
        recognized = _RECOGNIZED_COLUMN_NAMES.get(name.casefold())
        if recognized is not None and recognized != name:
            raise ValueError(
                f'RAGAS export column name {name!r} differs from '
                f'the recognized name {recognized!r} only by '
                'letter case; not a RAGAS score export'
            )

    @staticmethod
    def _drop_index_column(
        rows: list[dict[str, Any]], header: list[str]
    ) -> list[dict[str, Any]]:
        """Remove a pandas index column written by ``to_csv``.

        An export written without ``index=False`` carries a leading
        column with an empty (or ``Unnamed: N``) header holding the row
        numbers. It is a serialization artifact, not data: publishing
        its mean as a metric would fabricate a result. Only that
        leading column is dropped, and only when its values are
        exactly the row sequence; an unnamed column anywhere else, or
        holding anything else, is rejected by name.
        """
        for position, name in enumerate(header):
            if name != '' and not name.startswith('Unnamed: '):
                continue
            if position == 0 and all(
                row[name] == str(i) for i, row in enumerate(rows)
            ):
                for row in rows:
                    del row[name]
            else:
                raise ValueError(
                    f'Unnamed column {name!r} is not a pandas index '
                    'column (only a leading column whose values are '
                    'the row sequence is dropped); not a RAGAS score '
                    'export'
                )
        return rows

    def transform_from_file(
        self, file_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> List[EvaluationLog]:
        """Transform one RAGAS export CSV into one EvaluationLog."""
        file_path = Path(file_path)
        self._source_name = file_path.name
        self._source_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()[
            :16
        ]
        rows = self._load_file(file_path)
        return [self._transform_single(rows, metadata_args)]

    def transform_from_directory(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> List[EvaluationLog]:
        """Convert every export in a directory, raising on any failure.

        A directory in which any candidate export fails raises
        instead of returning the records that did convert, so a
        caller of this entry point never receives a partial
        conversion as if it were complete.
        """
        result = self.transform_from_directory_result(dir_path, metadata_args)
        result.raise_if_incomplete()
        return result.records

    def transform_from_directory_result(
        self, dir_path: Union[str, Path], metadata_args: Dict[str, Any]
    ) -> SourceConversionResult[EvaluationLog]:
        """Transform all RAGAS export CSVs under a directory.

        Files that are not valid RAGAS exports are reported as failures,
        never skipped silently.
        """
        dir_path = Path(dir_path)
        candidates = sorted(
            path
            for path in dir_path.rglob('*')
            if (
                path.is_file()
                or path.is_symlink()
                or path.is_socket()
            )
            and path.name.lower().endswith('.csv')
        )
        if not candidates:
            raise ValueError(f'No .csv files found under {dir_path}')

        all_logs: list[EvaluationLog] = []
        failures: list[SourceRecordFailure] = []
        seen_runs: dict[tuple[Any, str], str] = {}
        for candidate in candidates:
            try:
                converted = self.transform_from_file(candidate, metadata_args)
            except Exception as exc:
                failures.append(
                    SourceRecordFailure(
                        source_ref=str(candidate),
                        reason=str(exc),
                        source_record={'path': str(candidate)},
                    )
                )
                continue
            for log in converted:
                # The same export converted twice is one run, not two
                # records; report the copy rather than publishing the
                # run twice. The dedup keys on the run identity (the
                # model and the run segment, the content hash), not on
                # the full evaluation_id: the id's name segment comes
                # from the file name by default, so keying on the id
                # would let a renamed copy of the same export through.
                run_identity = (
                    metadata_args.get('model_id'),
                    log.evaluation_id.rsplit('/', 1)[1],
                )
                first_path = seen_runs.get(run_identity)
                if first_path is not None:
                    failures.append(
                        SourceRecordFailure(
                            source_ref=str(candidate),
                            reason=(
                                'duplicate of '
                                f'{first_path}: identical export '
                                'already converted'
                            ),
                            source_record={'path': str(candidate)},
                        )
                    )
                else:
                    seen_runs[run_identity] = str(candidate)
                    all_logs.append(log)

        return SourceConversionResult(
            source_name=f'RAGAS evaluations under {dir_path}',
            total_records=len(all_logs) + len(failures),
            records=all_logs,
            failures=failures,
        )

    def _transform_single(
        self, raw_data: Any, metadata_args: Dict[str, Any]
    ) -> EvaluationLog:
        """Build the single EvaluationLog for one loaded export.

        Raises ValueError on an export with no sample rows, and on
        metadata without a model_id, since the export itself does
        not record the model under test.
        """
        rows: list[dict[str, Any]] = raw_data
        if not rows:
            raise ValueError('RAGAS export contains no sample rows')

        model_id = metadata_args.get('model_id')
        if not model_id:
            raise ValueError(
                'model_id is required: RAGAS exports do not record the '
                'model under test, so the operator must supply it '
                '(convert ragas --model_id <developer/model>)'
            )
        model_name = metadata_args.get('model_name') or model_id
        developer = model_id.split('/')[0] if '/' in model_id else None
        model_info = ModelInfo(
            name=model_name,
            id=model_id,
            developer=developer,
        )

        retrieved_timestamp = str(int(time.time()))
        evaluation_name = (
            metadata_args.get('dataset_name') or self._file_stem() or 'ragas'
        )
        # Key the record's run segment on a short hash of the export's
        # bytes. The hash is the part of the id that identifies the
        # run: the identical file produces it on any machine and under
        # any file name, and different bytes produce a different
        # segment (up to hash collision), so distinct exports under
        # one name do not silently merge into one record.
        # Exports with identical bytes are the same run by this
        # keying, by design. A new export that changes the bytes is a different
        # export and keys differently. The export records no run
        # timestamp of its own.
        run_key = self._source_hash or retrieved_timestamp
        evaluation_id = f'{evaluation_name}/{model_id}/{run_key}'

        metric_columns = self._metric_columns(rows)
        source_data = self._source_data(evaluation_name)
        (
            evaluation_results,
            without_scores,
            non_catalogue_columns,
            categorical_columns,
        ) = self._build_results(
            rows, metric_columns, evaluation_name, source_data
        )
        if not evaluation_results:
            if categorical_columns:
                raise ValueError(
                    'RAGAS export contains no metric column with a '
                    'numeric score; its only score columns are '
                    f'categorical ({", ".join(categorical_columns)}), '
                    'which this converter does not convert to numeric '
                    'results'
                )
            raise ValueError(
                'RAGAS export contains no metric column with a score; '
                'nothing convertible to an evaluation result'
            )

        evaluator_relationship = EvaluatorRelationship(
            metadata_args.get('evaluator_relationship', 'third_party')
        )
        eval_library = EvalLibrary(
            name=metadata_args.get('eval_library_name', 'ragas'),
            version=metadata_args.get('eval_library_version', 'unknown'),
        )

        unknown_bounds_count = count_unknown_bounds(
            result.metric_config for result in evaluation_results
        )
        additional_details: dict[str, str] = {}
        if unknown_bounds_count:
            additional_details['metrics_with_unknown_bounds'] = str(
                unknown_bounds_count
            )
        if without_scores:
            additional_details['metrics_without_scores'] = str(without_scores)
        if non_catalogue_columns:
            additional_details['non_catalogue_metric_columns'] = (
                ','.join(non_catalogue_columns)
            )
        if categorical_columns:
            additional_details['categorical_metric_columns'] = (
                ','.join(categorical_columns)
            )
        source_metadata = SourceMetadata(
            source_name='ragas',
            source_type=SourceType.evaluation_run,
            source_organization_name=metadata_args.get(
                'source_organization_name', ''
            ),
            source_organization_url=metadata_args.get(
                'source_organization_url'
            ),
            source_organization_logo_url=metadata_args.get(
                'source_organization_logo_url'
            ),
            evaluator_relationship=evaluator_relationship,
            additional_details=additional_details or None,
        )

        log = EvaluationLog(
            schema_version=SCHEMA_VERSION,
            evaluation_id=evaluation_id,
            retrieved_timestamp=retrieved_timestamp,
            evaluation_timestamp=None,
            source_metadata=source_metadata,
            eval_library=eval_library,
            model_info=model_info,
            evaluation_results=evaluation_results,
        )
        return log

    def _file_stem(self) -> str | None:
        """Return the stem of the loaded export's file name, if any."""
        if not self._source_name:
            return None
        return Path(self._source_name).stem or None

    def _source_data(self, evaluation_name: str) -> SourceDataPrivate:
        """Build the record's source block for one export.

        Names the evaluation and, when an export is loaded, the
        file it came from.
        """
        details: dict[str, str] = {}
        if self._source_name:
            details['source_file'] = self._source_name
        return SourceDataPrivate(
            dataset_name=evaluation_name,
            source_type='other',
            additional_details=details or None,
        )

    @staticmethod
    def _metric_columns(rows: list[dict[str, Any]]) -> list[str]:
        """Score columns of the export, in header order.

        Every column that is not a dataset field is a metric candidate;
        _build_results publishes the ones with numeric scores, counts
        the ones that scored nothing, and names the ones holding
        categorical values in the record.
        """
        columns: list[str] = []
        for row in rows:
            for column in row:
                if column not in DATASET_COLUMNS and column not in columns:
                    columns.append(column)
        return columns

    def _build_results(
        self,
        rows: list[dict[str, Any]],
        metric_columns: list[str],
        evaluation_name: str,
        source_data: SourceDataPrivate,
    ) -> tuple[list[EvaluationResult], int, list[str], list[str]]:
        """Build one result per metric column of the export.

        Returns the results, the count of metrics that scored no
        sample, and the names of the columns set aside as outside
        the catalogue and as categorical, each for source_metadata.
        A second column resolving to a metric_id already published
        is rejected by name.
        """
        results: list[EvaluationResult] = []
        without_scores = 0
        non_catalogue_columns: list[str] = []
        categorical_columns: list[str] = []
        seen_metric_ids: dict[str, str] = {}
        for column in metric_columns:
            scores, categorical_cells = self._column_scores(rows, column)
            if not scores:
                if categorical_cells:
                    # A column of categorical values (a discrete
                    # metric's 'pass'/'fail', say) publishes no numeric
                    # result; it is named in source_metadata instead.
                    categorical_columns.append(column)
                else:
                    # A metric that scored no sample has nothing to
                    # publish; it is counted in source_metadata instead.
                    without_scores += 1
                continue
            result = self._build_result(
                column, scores, evaluation_name, source_data
            )
            metric_id = result.metric_config.metric_id
            if metric_id in seen_metric_ids:
                raise ValueError(
                    f'Columns {seen_metric_ids[metric_id]!r} and '
                    f'{column!r} both resolve to metric_id '
                    f'{metric_id!r}; one record cannot carry two '
                    'results under a single metric_id'
                )
            seen_metric_ids[metric_id] = column
            results.append(result)
            lookup_name, _mode = _split_mode_decoration(column)
            if lookup_name not in RAGAS_METRIC_CATALOGUE:
                non_catalogue_columns.append(column)
        return (
            results,
            without_scores,
            non_catalogue_columns,
            categorical_columns,
        )

    @staticmethod
    def _column_scores(
        rows: list[dict[str, Any]], column: str
    ) -> tuple[list[float], list[str]]:
        """The scores of one metric column, classified cell by cell.

        Returns the numeric scores and the categorical values, each
        in row order. A cell is a score (a strict decimal), no
        content (empty, or a NaN spelling: the sample went
        unscored), a categorical value (any other text, such as a
        discrete metric's 'pass'), or grounds for rejecting the
        export by name: a cell that float() parses but the strict
        parse rejects (underscores, digits outside ASCII, the inf
        spellings) is a malformed numeral, and a column holding both
        scores and categorical values mixes two kinds of score in
        one metric, which RAGAS does not write.
        """
        scores: list[float] = []
        categorical: list[str] = []
        for row in rows:
            raw = row.get(column)
            score = parse_score(raw)
            if score is not None:
                scores.append(score)
                continue
            text = '' if raw is None else str(raw).strip()
            if not text or text.lower() in {'nan', '+nan', '-nan'}:
                continue
            try:
                float(text)
            except ValueError:
                categorical.append(text)
                continue
            raise ValueError(
                f'Column {column!r} holds a non-numeric score cell '
                f'{text!r}; not a RAGAS score export'
            )
        if scores and categorical:
            raise ValueError(
                f'Column {column!r} holds a non-numeric score cell '
                f'{categorical[0]!r}; not a RAGAS score export'
            )
        return scores, categorical

    @staticmethod
    def _build_result(
        metric_name: str,
        scores: list[float],
        evaluation_name: str,
        source_data: SourceDataPrivate,
    ) -> EvaluationResult:
        """Build one metric's EvaluationResult from its scores.

        The base name keys the bounds and polarity tables and the
        registry lookup; a mode decoration is recorded in the
        result's metric parameters.
        """
        base_name, mode = _split_mode_decoration(metric_name)
        fields = metric_config_fields(
            metric_name,
            harness=RAGAS_HARNESS_ID,
            bounds_table=RAGAS_METRIC_BOUNDS,
            lookup_name=base_name if base_name != metric_name else None,
            metric_parameters={'mode': mode} if mode is not None else None,
        )
        bounds = EFFECTIVE_METRIC_BOUNDS.get(base_name)
        if bounds is not None:
            low, high = bounds
            for score in scores:
                if score < low or score > high:
                    raise ValueError(
                        f'Score {score} for metric {metric_name!r} is '
                        f'outside its range [{low}, {high}]; not a '
                        'RAGAS score export'
                    )
        num_samples = len(scores)
        mean = statistics.fmean(scores)
        std = statistics.stdev(scores) if num_samples > 1 else 0.0
        uncertainty = Uncertainty(
            standard_error=(
                StandardError(
                    value=std / math.sqrt(num_samples),
                    method='analytic',
                )
                if num_samples > 1
                else None
            ),
            standard_deviation=std,
            num_samples=num_samples,
        )
        metric_config = MetricConfig(
            metric_name=metric_name,
            llm_scoring=None,
            **fields,
        )
        return EvaluationResult(
            evaluation_name=evaluation_name,
            evaluation_result_id=metric_name,
            source_data=source_data,
            metric_config=metric_config,
            score_details=ScoreDetails(
                score=mean,
                uncertainty=uncertainty,
            ),
        )
