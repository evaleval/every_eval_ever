"""The set of adapters automation may run, and how to invoke each one.

Automation needs three things an adapter module cannot state about itself:
which datastore collections it is allowed to write, the exact argv that makes
it write somewhere other than the checkout, and how long it may take. Parsing
that back out of each adapter's ``argparse`` block is what an earlier
scheduled-ingestion attempt did, and it silently mis-read adapters whose CLI
conventions differed. This module is the declaration instead, and
``tests/test_adapter_catalog.py`` checks every entry against the adapter's own
parser, so an entry cannot drift from the code it describes.

Every adapter package under ``every_eval_ever/adapters/`` must appear here or
in :data:`LEGACY_ADAPTERS`. An adapter that cannot be scheduled is listed with
``runnable=False`` and a reason, so it stays visible.

Named catalog rather than registry because "the registry" already means
``eval-card-registry`` throughout this project's docs and contribution flow.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

OutputScope = Literal['collection', 'data_root']
Cadence = Literal['daily', 'weekly']

_SAFE_COMPONENT = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_MODULE_PATH = re.compile(r'^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$')
#: Every registered module must live here. Enforced over ``ADAPTERS`` by the
#: catalog test rather than by ``AdapterSpec``, so a test double can exist.
ADAPTER_MODULE_PREFIX = 'every_eval_ever.adapters.'

#: Adapter packages deliberately excluded from automation. Their upstream
#: sources are no longer usable for an active refresh; see the "Legacy
#: integrations" section of ``every_eval_ever/adapters/README.md``.
LEGACY_ADAPTERS = frozenset({'livecodebenchpro'})

#: Minutes a scheduled job gets on top of its adapter's own budget.
#: ``timeout_minutes`` bounds the adapter subprocess, and the job around it
#: also checks out the repository, installs the environment, uploads the raw
#: snapshot and commits records. Giving the job the adapter's figure meant an
#: adapter that used its full budget left nothing for the publishing, and a
#: job cancelled there loses the ledger entry for what it had already
#: uploaded. Sized for the slow case of the surrounding steps rather than the
#: usual one, since the cost of it being too large is a late cancellation and
#: the cost of it being too small is a torn publication.
JOB_TIMEOUT_BUFFER_MINUTES = 15


@dataclass(frozen=True)
class AdapterSpec:
    """One schedulable unit of adapter work.

    ``key`` is the unit's stable identity: it names the scheduled job, the
    per-adapter datastore pull request, and the raw-snapshot and state paths.
    One adapter module may contribute several units when it takes a
    source-selecting argument (``helm`` has one per leaderboard).
    """

    key: str
    module: str
    collections: tuple[str, ...]
    output_arg: str = '--output-dir'
    output_scope: OutputScope = 'collection'
    extra_args: tuple[str, ...] = ()
    cadence: Cadence = 'daily'
    weekday: int | None = None
    timeout_minutes: int = 20
    runnable: bool = True
    unrunnable_reason: str | None = None
    required_env: tuple[str, ...] = ()
    with_packages: tuple[str, ...] = ()
    allow_partial: bool = True
    #: Whether a scheduled run must leave a raw-capture manifest behind.
    #: Every adapter that fetches live sources does, through the shared fetch
    #: helpers or its own ``raw_capture`` calls, so for them a missing
    #: manifest means the evidence trail is broken, not that there was
    #: nothing to keep. Set ``False`` only for adapters that convert local
    #: files and have nothing to snapshot, so the exemption is a reviewed
    #: catalog fact rather than whatever the run happened to write.
    captures_raw: bool = True
    #: Whether an adapter exit of 75 (``EX_TEMPFAIL``) is reported as the
    #: source being unavailable rather than as a failed job. For sources
    #: known to go down for stretches, a nightly red job says nothing new;
    #: the run stays green and the report says the source was down. The
    #: adapter must exit 75 deliberately and stage nothing for it to apply,
    #: so a crash cannot dress itself up as an outage. Grant it only while
    #: an outage is expected, and take it back once the source is stable,
    #: so a real regression goes red again.
    allow_source_outage: bool = False
    #: Whether a run may be skipped when the adapter reports its upstream
    #: source, the schema, and its own code are all unchanged since the last
    #: completed run. On by default: an adapter opts in by answering
    #: ``--emit-source-version`` with its current source version, and one that
    #: does not implement the flag simply runs every time as before. Set
    #: ``False`` to force an adapter to always run, e.g. when its source
    #: version cannot be reported cheaply or reliably.
    skip_if_unchanged: bool = True
    notes: str = ''

    def __post_init__(self) -> None:
        if not _SAFE_COMPONENT.fullmatch(self.key):
            raise ValueError(f'adapter key is not a safe slug: {self.key!r}')
        # That a registered module is an in-tree adapter is checked over
        # ADAPTERS in tests/test_adapter_catalog.py, not here: this type is
        # also how a test stands one in.
        if not _MODULE_PATH.fullmatch(self.module):
            raise ValueError(
                f'{self.key}: module must be a dotted module path, got '
                f'{self.module!r}'
            )
        if not self.collections:
            raise ValueError(f'{self.key}: at least one collection is required')
        for collection in self.collections:
            if not _SAFE_COMPONENT.fullmatch(collection):
                raise ValueError(
                    f'{self.key}: collection is not a safe datastore path '
                    f'component: {collection!r}'
                )
        if len(set(self.collections)) != len(self.collections):
            raise ValueError(f'{self.key}: duplicate collection names')
        if self.output_scope == 'collection' and len(self.collections) != 1:
            raise ValueError(
                f'{self.key}: output_scope "collection" needs exactly one '
                'collection; use "data_root" for a multi-collection adapter'
            )
        if self.runnable == (self.unrunnable_reason is not None):
            raise ValueError(
                f'{self.key}: set unrunnable_reason if and only if '
                'runnable is False'
            )
        if self.cadence == 'weekly' and self.weekday is None:
            raise ValueError(f'{self.key}: weekly cadence requires a weekday')
        if self.cadence == 'daily' and self.weekday is not None:
            raise ValueError(f'{self.key}: daily cadence must not set weekday')
        if self.weekday is not None and not 0 <= self.weekday <= 6:
            raise ValueError(
                f'{self.key}: weekday must be 0 (Monday) to 6 (Sunday), got '
                f'{self.weekday}'
            )
        if self.timeout_minutes <= 0:
            raise ValueError(f'{self.key}: timeout_minutes must be positive')

    @property
    def package(self) -> str:
        """Return the adapter package directory name under ``adapters/``."""
        return self.module.split('.')[-2]

    @property
    def job_timeout_minutes(self) -> int:
        """Return the wall clock the whole scheduled job may take.

        The adapter's own budget plus :data:`JOB_TIMEOUT_BUFFER_MINUTES` for
        the work either side of it. Kept here rather than as arithmetic in the
        workflow so that one place decides how long a unit may take and a test
        can hold it to being longer than the subprocess it contains.
        """
        return self.timeout_minutes + JOB_TIMEOUT_BUFFER_MINUTES

    def output_dir(self, data_root: Path | str) -> Path:
        """Return the value to pass to ``output_arg`` for a staging root.

        ``data_root`` is the staging tree's ``data`` directory. Adapters
        disagree about which level their ``--output-dir`` means, so the
        catalog records it rather than the caller guessing.
        """
        data_root = Path(data_root)
        if self.output_scope == 'data_root':
            return data_root
        return data_root / self.collections[0]

    def argv(self, data_root: Path | str) -> list[str]:
        """Return the adapter arguments that stage output under ``data_root``."""
        return [
            self.output_arg,
            str(self.output_dir(data_root)),
            *self.extra_args,
        ]

    def runs_on(self, run_date: date) -> bool:
        """Return whether this unit is scheduled on ``run_date``."""
        if not self.runnable:
            return False
        if self.cadence == 'daily':
            return True
        return run_date.weekday() == self.weekday


def _helm(key: str, leaderboard: str, weekday: int) -> AdapterSpec:
    """Build one HELM leaderboard unit.

    The adapter lowercases ``--leaderboard_name`` and uses the result as the
    collection directory, so the collection is derived from the same string
    rather than repeated by hand.
    """
    return AdapterSpec(
        key=key,
        module='every_eval_ever.adapters.helm.adapter',
        collections=(leaderboard.lower(),),
        output_scope='data_root',
        extra_args=('--leaderboard_name', leaderboard),
        cadence='weekly',
        weekday=weekday,
        timeout_minutes=30,
        runnable=False,
        unrunnable_reason=(
            'the HELM leaderboards are effectively static (paused '
            '2026-08-12); a weekly refresh refetches unchanged data'
        ),
        notes=(
            'The HELM API still serves, so a manual run works; flip '
            'runnable back on if Stanford resumes publishing new results.'
        ),
    )


ADAPTERS: tuple[AdapterSpec, ...] = (
    AdapterSpec(
        key='aixamine',
        module='every_eval_ever.adapters.aixamine.adapter',
        collections=(
            'aixamine_adversarial_robustness',
            'aixamine_code_security',
            'aixamine_cybersecurity_knowledge',
            'aixamine_fairness_bias',
            'aixamine_hallucination',
            'aixamine_jailbreak',
            'aixamine_model_data_privacy',
            'aixamine_ood_robustness',
            'aixamine_over_refusal',
            'aixamine_safety_alignment',
        ),
        output_scope='data_root',
        extra_args=('--all',),
        cadence='weekly',
        weekday=0,
        timeout_minutes=45,
        notes=(
            'Enumerates public reports via the aiXamine public API '
            '(/reports/search) and emits one aggregate log per (model, service). '
        ),
    ),
    AdapterSpec(
        key='arc_agi',
        module='every_eval_ever.adapters.arc_agi.adapter',
        collections=('arc-agi',),
        notes=(
            'Repointed 2026-08-12 to the JSON files behind '
            'arcprize.org/leaderboard; the old '
            '/media/data/leaderboard/evaluations.json endpoint is gone.'
        ),
    ),
    AdapterSpec(
        key='aider_polyglot',
        module='every_eval_ever.adapters.aider_polyglot.adapter',
        collections=('aider-polyglot',),
        runnable=False,
        unrunnable_reason=(
            'model canonicalization and developer attribution need review '
            'before automatic publication'
        ),
    ),
    AdapterSpec(
        key='artificial_analysis',
        module='every_eval_ever.adapters.artificial_analysis.adapter',
        collections=('artificial-analysis-llms',),
        required_env=('ARTIFICIAL_ANALYSIS_API_KEY',),
        notes=(
            'Free-tier API key plus the public leaderboard and CritPt v2 '
            'pages, scraped with Artificial Analysis permission.'
        ),
    ),
    AdapterSpec(
        key='clawbench',
        module='every_eval_ever.adapters.clawbench.adapter',
        collections=('clawbench',),
        notes=(
            'Reads the JSON behind claw-bench.com/leaderboard. It names its '
            'generation day but no revision, so --emit-source-version also '
            'digests the rows.'
        ),
    ),
    AdapterSpec(
        key='critpt_v1',
        module='every_eval_ever.adapters.critpt.adapter',
        collections=('critpt-v1',),
        extra_args=('--version', 'v1'),
        runnable=False,
        unrunnable_reason='the v1 leaderboard is pinned to an immutable commit',
    ),
    AdapterSpec(
        key='critpt_v2',
        module='every_eval_ever.adapters.critpt.adapter',
        collections=('critpt-v2',),
        extra_args=('--version', 'v2'),
        runnable=False,
        unrunnable_reason=(
            'benchmark and model canonicalization and the leaderboard score '
            'scale need review before automatic publication'
        ),
    ),
    AdapterSpec(
        key='epoch_ai',
        module='every_eval_ever.adapters.epoch_ai.adapter',
        collections=('epoch-ai-benchmarking',),
        # A 15 GB log may take a run alone: the first log is always admitted.
        timeout_minutes=120,
        extra_args=(
            '--url',
            'https://epoch.ai/data/benchmark_data.zip',
            '--instance-level',
            '--max-log-mb',
            '0',
            '--max-download-gb',
            '10',
            '--skip-published',
            'evaleval/EEE_datastore',
        ),
        with_packages=('inspect_ai',),
        skip_if_unchanged=False,
        notes=(
            'Downloads https://epoch.ai/data/benchmark_data.zip (CC BY 4.0). '
            'Rows Epoch has not attached to a model or organization land in '
            'the failure report, which the runner reads as partial coverage. '
            'Attaches the Inspect logs Epoch links that are publicly '
            'downloadable, up to 10 GB of logs per daily run; logs already '
            'published are skipped and the rest wait for a later run.'
        ),
    ),
    AdapterSpec(
        key='exgentic',
        module='every_eval_ever.adapters.exgentic.adapter',
        collections=('exgentic',),
        extra_args=('--from-hf',),
        with_packages=('datasets',),
        notes=(
            'Reads Exgentic/results, the successor to the retired '
            'open-agent-leaderboard-results dataset (repointed 2026-08-12).'
        ),
    ),
    AdapterSpec(
        key='global_mmlu_lite',
        module='every_eval_ever.adapters.global_mmlu_lite.adapter',
        collections=('global-mmlu-lite',),
    ),
    AdapterSpec(
        key='geneturing_revisited',
        module='every_eval_ever.adapters.geneturing_revisited.adapter',
        collections=('geneturing-revisited',),
        runnable=False,
        unrunnable_reason=(
            'reads the result tables of a published study pinned to commit '
            '2c57d58 of rustlab1/genomic-hallucinations-revisited; no live '
            'leaderboard'
        ),
        notes=(
            'GeneTuring score, accuracy and confident-wrong rate for 24 models '
            'on the 450 GeneTuring questions, 9 tasks, 150 NCBI questions and '
            'a 255-question extended set.'
        ),
    ),
    AdapterSpec(
        key='hal',
        module='every_eval_ever.adapters.hal.adapter',
        collections=(
            'hal-assistantbench',
            'hal-corebench-hard',
            'hal-gaia',
            'hal-online-mind2web',
            'hal-scicode',
            'hal-scienceagentbench',
            'hal-swebench-verified-mini',
            'hal-taubench-airline',
            'hal-usaco',
        ),
        output_scope='data_root',
        extra_args=('--benchmark', 'all'),
        timeout_minutes=30,
    ),
    _helm('helm_capabilities', 'HELM_Capabilities', weekday=0),
    _helm('helm_lite', 'HELM_Lite', weekday=1),
    _helm('helm_classic', 'HELM_Classic', weekday=2),
    _helm('helm_instruct', 'HELM_Instruct', weekday=3),
    _helm('helm_mmlu', 'HELM_MMLU', weekday=4),
    AdapterSpec(
        key='hfopenllm_v2',
        module='every_eval_ever.adapters.hfopenllm_v2.adapter',
        collections=('hfopenllm_v2',),
        cadence='weekly',
        weekday=4,
        timeout_minutes=45,
        runnable=False,
        unrunnable_reason=(
            'the Open LLM Leaderboard is no longer maintained upstream '
            '(space discussion 1135); the archive is frozen, so a scheduled '
            'refresh has nothing new to fetch'
        ),
        notes=(
            'The adapter still works for a one-off manual conversion of the '
            'frozen archive (around 4,576 models).'
        ),
    ),
    AdapterSpec(
        key='hle',
        module='every_eval_ever.adapters.hle.adapter',
        collections=('hle',),
    ),
    AdapterSpec(
        key='kaggle',
        module='every_eval_ever.adapters.kaggle.adapter',
        collections=('kaggle',),
        # `--all` means every published benchmark; what a scheduled sweep leaves
        # out is declared here rather than hidden in the adapter.
        # cohere-labs/global-mmlu-lite and its per-language boards are excluded
        # because the global_mmlu_lite adapter publishes those numbers, and one
        # leaderboard under two collections is the same numbers twice.
        extra_args=(
            '--all',
            '--exclude',
            'cohere-labs/global-mmlu-lite',
            *(
                arg
                for language in (
                    'arabic',
                    'bengali',
                    'burmese',
                    'ca',
                    'chinese',
                    'cs',
                    'english',
                    'french',
                    'german',
                    'hindi',
                    'indonesian',
                    'italian',
                    'japanese',
                    'korean',
                    'portuguese',
                    'spanish',
                    'swahili',
                    'yoruba',
                )
                for arg in (
                    '--exclude',
                    f'cohere-labs/global-mmlu-lite-{language}',
                )
            ),
        ),
        # One GET per leaderboard over every published benchmark: a serial
        # sweep of the ~1,400 that exist took 6-14 minutes in November 2026,
        # and Kaggle answers a faster one with 429s, so the budget is the
        # sweep plus room for the retries.
        cadence='weekly',
        weekday=4,
        timeout_minutes=30,
        # ListBenchmarks reports a benchmark's definition, not its
        # submissions, so nothing cheap here changes when a new result lands —
        # a source version would skip runs that had new data to convert.
        skip_if_unchanged=False,
        notes=(
            'Community benchmarks, so a run publishes whatever their authors '
            'submitted. Kaggle publishes no unit or bounds for a numeric '
            'metric, and its rendering hints do not imply one, so numeric '
            'scores carry no metric_unit, no score_type and no bounds; boolean '
            'task results are binary. Model ids are resolved against the '
            'eval-card-registry, which is what keeps Kaggle effort tiers such '
            'as claude-opus-4-6-default out of model_info.id.'
        ),
    ),
    AdapterSpec(
        key='lexam',
        module='every_eval_ever.adapters.lexam.adapter',
        collections=('lexam',),
        output_scope='data_root',
    ),
    AdapterSpec(
        key='llm_stats',
        module='every_eval_ever.adapters.llm_stats.adapter',
        collections=('llm-stats',),
        required_env=('LLM_STATS_API_KEY',),
        timeout_minutes=30,
    ),
    AdapterSpec(
        key='lm_harmony',
        module='every_eval_ever.adapters.lm_harmony.adapter',
        collections=('lm-harmony',),
        notes=(
            'Reads one file, notebooks/all_results.json, from '
            'socialfoundations/lm-harmony at a resolved commit; '
            '--emit-source-version reports that commit so an unchanged '
            'repository is skipped. Publishes both the zero-shot and the '
            'train-before-test protocol, kept apart by metric_id.'
        ),
    ),
    AdapterSpec(
        key='mercor_eval',
        module='every_eval_ever.adapters.mercor_eval.adapter',
        # One collection per Mercor benchmark slug. A new benchmark on their
        # API shows up as a StagingError naming the undeclared collection,
        # which makes adding it here a decision rather than a surprise.
        collections=('apex-agents',),
        output_scope='data_root',
        required_env=('MERCOR_EVAL_API_EVALEVAL_KEY',),
        runnable=False,
        unrunnable_reason=(
            'the Mercor Exports API is broken upstream as of 2026-08-12; '
            'paused until it serves data again'
        ),
        notes=(
            'Flip runnable back on once Mercor is stable. The adapter itself '
            'is healthy: it exits 75 on an unreachable API and 1 on a '
            'rejected key, so a smoke run distinguishes the two.'
        ),
    ),
    AdapterSpec(
        key='livebench',
        module='every_eval_ever.adapters.livebench.adapter',
        collections=('livebench',),
        notes=(
            'Every release the livebench.ai release picker lists, from the '
            'site repository; rows whose model has no modelLinks.js entry '
            'name no organization and land in the failure report.'
        ),
    ),
    AdapterSpec(
        key='matharena',
        module='every_eval_ever.adapters.matharena.adapter',
        collections=('matharena',),
        notes=(
            'Aggregates every MathArena/<competition>_outputs dataset on the '
            'Hub, reading only the score columns, and model configs from '
            'eth-sri/matharena. --emit-source-version digests the dataset '
            'revisions and the repository commit.'
        ),
    ),
    AdapterSpec(
        key='mle_bench',
        module='every_eval_ever.adapters.mle_bench.adapter',
        collections=('mle-bench',),
        notes=(
            'Reads the leaderboard tables in openai/mle-bench README.md at the '
            'commit that last changed it. --emit-source-version digests the '
            'table rows.'
        ),
    ),
    AdapterSpec(
        key='mteb',
        module='every_eval_ever.adapters.mteb.adapter',
        collections=('mteb',),
        # Weekly because each run fetches a ~470MB tarball of several hundred
        # thousand small JSON files.
        cadence='weekly',
        weekday=6,
        timeout_minutes=45,
        runnable=False,
        unrunnable_reason=(
            'eight metric ids it publishes are pending in eval-card-registry '
            '(evaleval/eval-entity-registry#111); scheduling it before that '
            'merges would commit records whose metric_id would be rewritten'
        ),
        notes=(
            'Converts embeddings-benchmark/results at --ref (default main, '
            'resolved to a commit each record names). Scoped to the '
            'MTEB(eng, v2) and MTEB(Multilingual, v2) suites; tasks over '
            '--max-subsets-per-task are reported as exclusions. Flip runnable '
            'once the registry ids land; see '
            'every_eval_ever/adapters/mteb/README.md.'
        ),
    ),
    AdapterSpec(
        key='mmlu_pro',
        module='every_eval_ever.adapters.mmlu_pro.adapter',
        collections=('mmlu-pro',),
    ),
    AdapterSpec(
        key='mt_bench',
        module='every_eval_ever.adapters.mt_bench.adapter',
        collections=('mt-bench',),
    ),
    AdapterSpec(
        key='multi_swe_bench',
        module='every_eval_ever.adapters.multi_swe_bench.adapter',
        collections=('multi-swe-bench-leaderboard',),
        cadence='weekly',
        weekday=2,
        timeout_minutes=45,
        notes='Clones the upstream submission repository.',
    ),
    AdapterSpec(
        key='open_medical_llm',
        module='every_eval_ever.adapters.open_medical_llm.adapter',
        collections=('open-medical-llm',),
        timeout_minutes=30,
        notes=(
            'Reads openlifescienceai/results, pinned to the resolved commit; '
            'resolves model ids through the eval-card-registry space.'
        ),
    ),
    AdapterSpec(
        key='genesym_trap',
        module='every_eval_ever.adapters.genesym_trap.adapter',
        collections=('genesym-trap',),
        runnable=False,
        unrunnable_reason=(
            'reads the score files of one published run set (2026-12-10) '
            'pinned to revision 628f7b7 of sham1011/genesym-trap'
        ),
        notes=(
            'Accuracy and silent-wrong, wrong-flag and invalid rates for 9 '
            'models on the items and lists test splits, plus 12 categories.'
        ),
    ),
    AdapterSpec(
        key='openeval',
        module='every_eval_ever.adapters.openeval.adapter',
        collections=('openeval',),
        timeout_minutes=45,
        # The dataset is gated; the runner strips HF_TOKEN from adapters.
        required_env=('OPENEVAL_HF_TOKEN',),
        notes=(
            'Open-Eval-Commons/OpenEval is gated on the Hub; it is read with '
            'OPENEVAL_HF_TOKEN, a read token whose account has accepted the '
            "dataset's access conditions."
        ),
    ),
    AdapterSpec(
        key='paperswithcode',
        module='every_eval_ever.adapters.paperswithcode.adapter',
        collections=('paperswithcode',),
        extra_args=('--all', '--best-effort'),
        cadence='weekly',
        weekday=6,
        timeout_minutes=45,
        with_packages=('pgdumplib',),
        # The bucket is private; the runner strips HF_TOKEN from adapters.
        required_env=('PAPERSWITHCODE_HF_TOKEN',),
        notes=(
            'Converts the whole Papers with Code postgres dump from the '
            'private huggingface/paperswithcode-backups bucket, read with '
            'PAPERSWITHCODE_HF_TOKEN, which needs '
            'huggingface_hub>=1.0 for the bucket API. --best-effort keeps '
            'imperfect rows flagged instead of aborting the run; the dropped '
            'rows land in the failure report, which the runner reads as '
            'partial coverage rather than a failure.'
        ),
    ),
    AdapterSpec(
        key='rewardbench',
        module='every_eval_ever.adapters.rewardbench.adapter',
        collections=('reward-bench',),
        cadence='weekly',
        weekday=3,
        timeout_minutes=30,
        runnable=False,
        unrunnable_reason=(
            'the RewardBench leaderboard has not been updated in a while '
            '(paused 2026-08-12); a weekly refresh refetches unchanged data'
        ),
        notes=(
            'The source still serves, so a manual run works; flip runnable '
            'back on if upstream resumes publishing new results.'
        ),
    ),
    AdapterSpec(
        key='skillsbench',
        module='every_eval_ever.adapters.skillsbench.adapter',
        collections=('skillsbench',),
        notes=(
            'Reads website/src/data/leaderboard-data.ts from '
            'benchflow-ai/skillsbench at the commit that last changed it, '
            'parsing the data literal without evaluating any code.'
        ),
    ),
    AdapterSpec(
        key='swe_bench_verified',
        module='every_eval_ever.adapters.swe_bench_verified.adapter',
        collections=('swe-bench-verified-leaderboard',),
        cadence='weekly',
        weekday=0,
        timeout_minutes=30,
        with_packages=('datasets',),
    ),
    AdapterSpec(
        key='swe_polybench',
        module='every_eval_ever.adapters.swe_polybench.adapter',
        collections=('swe-polybench-leaderboard',),
        cadence='weekly',
        weekday=1,
        timeout_minutes=30,
        with_packages=('datasets',),
        notes='Clones the upstream submission repository.',
    ),
    AdapterSpec(
        key='swe_rebench',
        module='every_eval_ever.adapters.swe_rebench.adapter',
        collections=('swe-rebench',),
        notes=(
            'Reads the structured Next.js RSC leaderboard payload on '
            'swe-rebench.com for the active published window. '
            '--emit-source-version hashes the active window and its rows.'
        ),
    ),
    AdapterSpec(
        key='tau_bench',
        module='every_eval_ever.adapters.tau_bench.adapter',
        collections=('tau-bench',),
        notes=(
            'Reads the tau2-bench leaderboard submissions from GitHub, '
            'pinning the raw base URL to the commit it resolves at the start '
            'of the run so every record cites immutable bytes.'
        ),
    ),
    AdapterSpec(
        key='terminal_bench',
        module='every_eval_ever.adapters.terminal_bench.adapter',
        # Every version on tbench.ai's picker; one collection each.
        collections=(
            'terminal-bench-2.0',
            'terminal-bench-2.1',
            'terminal-bench-3.0',
            'terminal-bench-4.0',
        ),
        output_scope='data_root',
    ),
    AdapterSpec(
        key='autorlbench',
        module='every_eval_ever.adapters.autorlbench.adapter',
        collections=('autorlbench',),
        notes=(
            'Reads page/latest-results.json from Thinking-Space/AutoRLBench '
            'at the commit that last changed it. --emit-source-version '
            "reuses the file's own protocol, date and source_sha256."
        ),
    ),
    AdapterSpec(
        key='terminal_bench_science',
        module='every_eval_ever.adapters.terminal_bench_science.adapter',
        collections=('terminal-bench-science',),
        notes=(
            'Reads the JSON the terminal-bench-science.ai leaderboard page '
            'itself reads. The leaderboard carries no revision, so '
            '--emit-source-version digests the published row ids, statuses '
            'and metrics instead.'
        ),
    ),
    AdapterSpec(
        key='vals_ai',
        module='every_eval_ever.adapters.vals_ai.adapter',
        collections=('vals-ai',),
        timeout_minutes=30,
    ),
    AdapterSpec(
        key='vectara_hallucination_leaderboard',
        module=(
            'every_eval_ever.adapters.vectara_hallucination_leaderboard.adapter'
        ),
        collections=('vectara-hallucination-leaderboard',),
        cadence='weekly',
        weekday=5,
        timeout_minutes=30,
        notes='Pinned to SOURCE_COMMIT; only changes when the pin is bumped.',
    ),
    AdapterSpec(
        key='wild',
        module='every_eval_ever.adapters.wild.adapter',
        collections=('wild',),
        timeout_minutes=30,
        with_packages=('pyarrow',),
        notes=(
            'Reads the 15 kensho/WILD-raw parquet shards, pinned to the '
            'resolved commit; a rerun on an unchanged commit republishes '
            'nothing.'
        ),
    ),
    # Registered but not schedulable. Each needs a local input file because it
    # has no live fetch path; automation would have nothing to hand it.
    AdapterSpec(
        key='paperswithcode_drugbank',
        module='every_eval_ever.adapters.paperswithcode_drugbank.adapter',
        collections=('paperswithcode-drugbank',),
        runnable=False,
        unrunnable_reason=(
            'requires local --dump and --overlay inputs. '
            'No reviewed production manifest is checked in'
        ),
        with_packages=('pgdumplib',),
        captures_raw=False,
    ),
    AdapterSpec(
        key='bfcl',
        module='every_eval_ever.adapters.bfcl.adapter',
        collections=('bfcl',),
        output_scope='data_root',
        runnable=False,
        unrunnable_reason='requires --input-csv; no live fetch path',
        captures_raw=False,
    ),
    AdapterSpec(
        key='bountybench',
        module='every_eval_ever.adapters.bountybench.adapter',
        collections=('bountybench',),
        runnable=False,
        unrunnable_reason=(
            'requires a local --logs-dir and --source-org; the run logs are '
            'not published, so there is no live fetch path'
        ),
        captures_raw=False,
    ),
    AdapterSpec(
        key='cellgemma_model_card',
        module='every_eval_ever.adapters.cellgemma_model_card.adapter',
        collections=('cellgemma-model-card',),
        runnable=False,
        unrunnable_reason=(
            'parses the static Benchmark Results table of the google/'
            'cellgemma-e4b model card pinned to revision 6212145'
        ),
        notes=(
            'Pearson delta for CellGemma on 32 held-out splits of 10 '
            'perturbation datasets, as reported by Google DeepMind.'
        ),
    ),
    AdapterSpec(
        key='typed_decisions',
        module='every_eval_ever.adapters.typed_decisions.adapter',
        collections=('typed-decisions',),
        runnable=False,
        unrunnable_reason=(
            'requires local --rows and --preds inputs; the run files are '
            'not published, so there is no live fetch path'
        ),
        captures_raw=False,
    ),
    AdapterSpec(
        key='judgesense',
        module='every_eval_ever.adapters.judgesense.adapter',
        collections=('judgesense',),
        runnable=False,
        unrunnable_reason='requires a local --raw-dir of JudgeSense results; no live fetch path',
        captures_raw=False,
    ),
    AdapterSpec(
        key='cocoabench',
        module='every_eval_ever.adapters.cocoabench.adapter',
        collections=('cocoabench',),
        runnable=False,
        unrunnable_reason='requires --csv; no live fetch path',
        captures_raw=False,
    ),
    AdapterSpec(
        key='last_translation_benchmark',
        module=('every_eval_ever.adapters.last_translation_benchmark.adapter'),
        collections=('last-translation-benchmark',),
        runnable=False,
        unrunnable_reason=(
            'requires --input-path to the LTB release v1.json; the release is '
            'a periodic snapshot, not a live endpoint'
        ),
        captures_raw=False,
    ),
    AdapterSpec(
        key='sciarena',
        module='every_eval_ever.adapters.sciarena.adapter',
        collections=('sciarena',),
        output_scope='data_root',
        runnable=False,
        unrunnable_reason='requires --input-json; no live fetch path',
        captures_raw=False,
    ),
    AdapterSpec(
        key='self_recognition_bench',
        module='every_eval_ever.adapters.self_recognition_bench.adapter',
        collections=('self-recognition-bench',),
        runnable=False,
        unrunnable_reason=(
            'converts the v1.1.0 release at pinned dataset and code '
            'revisions (HF_REV, CODE_REV); a scheduled run would publish '
            'the same records a second time'
        ),
        notes=(
            'A manual run needs no credentials and no extras. A new release '
            'is a bump of HF_REV and CODE_REV.'
        ),
    ),
    AdapterSpec(
        key='healthbench',
        module='every_eval_ever.adapters.healthbench.adapter',
        collections=('healthbench',),
        runnable=False,
        unrunnable_reason=(
            'parses static paper Tables 6, 7, and 8 from arXiv:2505.08775v1; '
            'no live leaderboard'
        ),
        notes=(
            'Fetches pinned arXiv HTML (2505.08775v1) and simple-evals '
            'GRADER_TEMPLATE; emits Overall, Consensus (overall + 34 criteria), '
            'and Meta-Eval MF1 across 12 models.'
        ),
    ),
    AdapterSpec(
        key='smb_bench',
        module='every_eval_ever.adapters.smb_bench.adapter',
        collections=('smb-bench',),
        runnable=False,
        unrunnable_reason=(
            'converts one pinned revision of a frozen dataset release whose '
            'records were submitted by hand; a scheduled run would publish '
            'the same records a second time'
        ),
        notes=(
            'A manual run needs no credentials and no extras. A dataset '
            'revision that adds models is a bump of DEFAULT_REVISION and a '
            'refresh of registry_snapshot.json.'
        ),
    ),
    AdapterSpec(
        key='suicide_memory_bench',
        module='every_eval_ever.adapters.suicide_memory_bench.adapter',
        collections=('suicide-memory-bench',),
        runnable=False,
        unrunnable_reason=(
            'results are released a few times a year and submitted by hand; '
            'a new model needs a reviewed registry id before it is published'
        ),
        notes=(
            'Reads the results object embedded in the public results page. '
            'A manual run needs no credentials and no extras.'
        ),
    ),
    AdapterSpec(
        key='cwe_bench',
        module='every_eval_ever.adapters.cwe_bench.adapter',
        collections=('cwe-bench',),
        runnable=False,
        unrunnable_reason=(
            'reads the leaderboard results.json at one pinned Space revision '
            '(SPACE_REVISION), and some display names still have no registry '
            'canonical or alias, so a scheduled run would publish records '
            'whose model_info.id is rewritten once they resolve'
        ),
        notes=(
            'A manual run needs no credentials and no extras. A leaderboard '
            'update is a bump of SPACE_REVISION and a refresh of '
            'registry_snapshot.json (refresh_registry_snapshot.py). The '
            'adapter does not call raw_capture yet; add it before '
            'flipping runnable on.'
        ),
    ),
    AdapterSpec(
        key='workgrade',
        module='every_eval_ever.adapters.workgrade.adapter',
        collections=('workgrade',),
        output_scope='data_root',
        runnable=False,
        unrunnable_reason='single pinned Wave 1 release for one-time submission',
    ),
    AdapterSpec(
        key='toolsandbox',
        module='every_eval_ever.adapters.toolsandbox.adapter',
        collections=('toolsandbox',),
        runnable=False,
        unrunnable_reason=(
            'parses static paper Tables 5, 9, and 11 from arXiv:2408.04682v2; '
            'no live leaderboard'
        ),
        notes=(
            'Fetches pinned arXiv HTML (2408.04682v2) and emits Average Milestone '
            'Similarity Score and Average Turn Count across 13 models (plus 4 '
            'ReAct prompting runs).'
        ),
    ),
    AdapterSpec(
        key='agentboard',
        module='every_eval_ever.adapters.agentboard.adapter',
        collections=('agentboard',),
        runnable=False,
        unrunnable_reason=(
            'parses static benchmark tables from arXiv:2401.13178v2; '
            'no live leaderboard updates'
        ),
        notes=(
            'Fetches pinned arXiv HTML (2401.13178v2) and emits Progress Rate, '
            'Success Rate, and Grounding Accuracy across 19 models and 9 '
            'environments plus overall average.'
        ),
    ),
    AdapterSpec(
        key='api_bank',
        module='every_eval_ever.adapters.api_bank.adapter',
        collections=('api-bank',),
        runnable=False,
        unrunnable_reason=(
            'parses static EMNLP 2023 paper Table 3 from arXiv:2304.08244v2; '
            'no live leaderboard'
        ),
        notes=(
            'Fetches pinned arXiv HTML (2304.08244v2) and emits Correctness (%) '
            'and ROUGE-L across 6 models and 3 API-Bank levels plus total.'
        ),
    ),
    AdapterSpec(
        key='wildbench',
        module='every_eval_ever.adapters.wildbench.adapter',
        collections=('wildbench',),
        cadence='weekly',
        weekday=2,
        timeout_minutes=15,
        notes=(
            'Fetches AllenAI WildBench v2 primary JSON files '
            '(all_stat_wildbench.-1.json, model_info.json, score.json) from '
            'the official Hugging Face Space and emits WB-Score, 5 task '
            'categories, pairwise reward, WB-Elo, and WB-Elo-LC.'
        ),
    ),
)

BY_KEY: dict[str, AdapterSpec] = {spec.key: spec for spec in ADAPTERS}

if len(BY_KEY) != len(ADAPTERS):
    raise RuntimeError('duplicate adapter key in ADAPTERS')


class UnknownAdapterError(KeyError):
    """Raised when a requested adapter key is not registered."""


def get(key: str) -> AdapterSpec:
    """Return one registered adapter, or raise with the available keys."""
    try:
        return BY_KEY[key]
    except KeyError:
        raise UnknownAdapterError(
            f'unknown adapter {key!r}; registered adapters: '
            f'{", ".join(sorted(BY_KEY))}'
        ) from None


def runnable_adapters() -> tuple[AdapterSpec, ...]:
    """Return every adapter automation is allowed to run."""
    return tuple(spec for spec in ADAPTERS if spec.runnable)


def scheduled_for(
    run_date: date,
    *,
    available_env: set[str] | None = None,
) -> tuple[AdapterSpec, ...]:
    """Return the adapters due on ``run_date``.

    ``available_env`` names the credentials the caller actually holds. Passing
    it filters out adapters whose credentials are absent; leaving it ``None``
    keeps them, so a caller that wants to report a missing credential as its
    own outcome can still see the adapter.
    """
    due = tuple(spec for spec in ADAPTERS if spec.runs_on(run_date))
    if available_env is None:
        return due
    return tuple(
        spec
        for spec in due
        if all(name in available_env for name in spec.required_env)
    )


def registered_packages() -> frozenset[str]:
    """Return every adapter package directory the catalog accounts for."""
    return frozenset(spec.package for spec in ADAPTERS) | LEGACY_ADAPTERS


__all__ = [
    'ADAPTERS',
    'ADAPTER_MODULE_PREFIX',
    'BY_KEY',
    'JOB_TIMEOUT_BUFFER_MINUTES',
    'LEGACY_ADAPTERS',
    'AdapterSpec',
    'Cadence',
    'OutputScope',
    'UnknownAdapterError',
    'get',
    'registered_packages',
    'runnable_adapters',
    'scheduled_for',
]
