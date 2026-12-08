"""Shared cited-URL provenance inference for aggregator adapters.

Mega-aggregators (Papers with Code, LLM Stats, etc.) collect scores from a mix
of model-developer release blogs/system cards and independent third-party
leaderboards. Rather than labelling every row of an aggregator uniformly
``first_party`` or ``third_party``, this module derives the per-row
``evaluator_relationship`` from the original cited publisher URL relative to
the model developer, falling back to ``other`` whenever no original publisher
URL is available or resolvable.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from urllib.parse import urlparse

from every_eval_ever.eval_types import EvaluatorRelationship

# Hosts that index, mirror, or aggregate papers/scores without identifying who
# originally published or ran the evaluation.
AGGREGATOR_AND_INDEX_HOSTS: frozenset[str] = frozenset(
    {
        'paperswithcode.com',
        'paperswithcode.co',
        'llm-stats.com',
        'api.llm-stats.com',
        'arxiv.org',
        'export.arxiv.org',
        'openreview.net',
        'aclanthology.org',
        'proceedings.mlr.press',
        'proceedings.neurips.cc',
        'semanticscholar.org',
        'scholar.google.com',
        'doi.org',
        'dx.doi.org',
        'web.archive.org',
    }
)

# Multi-tenant hosting platforms where the first path segment (or second for
# HF datasets/spaces) names the publishing organization.
_ORG_PATH_HOSTS: frozenset[str] = frozenset(
    {
        'github.com',
        'gist.github.com',
        'raw.githubusercontent.com',
        'x.com',
        'twitter.com',
    }
)

_HF_NON_ORG_PREFIXES: frozenset[str] = frozenset(
    {'blog', 'papers', 'posts', 'collections', 'docs'}
)

# Canonical organization slug mapping across developer namespaces, legal names,
# and hosting org handles so `meta-llama` matches `ai.meta.com`, `Qwen` matches
# `qwen.ai`/`alibabacloud.com`, `zai-org` matches `z.ai`, etc.
ORG_ALIASES: dict[str, str] = {
    '01-ai': '01-ai',
    '01ai': '01-ai',
    'ai21': 'ai21',
    'ai21-labs': 'ai21',
    'ai21labs': 'ai21',
    'alibaba': 'alibaba',
    'alibaba-cloud': 'alibaba',
    'alibabacloud': 'alibaba',
    'qwen': 'alibaba',
    'qwenlm': 'alibaba',
    'allen-ai': 'allen-ai',
    'allenai': 'allen-ai',
    'amazon': 'amazon',
    'amazon-agi': 'amazon',
    'aws': 'amazon',
    'anthropic': 'anthropic',
    'apple': 'apple',
    'baidu': 'baidu',
    'ernie': 'baidu',
    'bytedance': 'bytedance',
    'bytedance-seed': 'bytedance',
    'bytednsdoc': 'bytedance',
    'cohere': 'cohere',
    'cohereforai': 'cohere',
    'coherelabs': 'cohere',
    'deepseek': 'deepseek',
    'deepseek-ai': 'deepseek',
    'google': 'google',
    'google-deepmind': 'google',
    'deepmind': 'google',
    'hugging-face': 'hugging-face',
    'huggingface': 'hugging-face',
    'ibm': 'ibm',
    'ibm-granite': 'ibm',
    'inception': 'inception-labs',
    'inception-labs': 'inception-labs',
    'inceptionlabs': 'inception-labs',
    'inclusionai': 'inclusionai',
    'alipay': 'inclusionai',
    'alipayobjects': 'inclusionai',
    'lg-ai-research': 'lg-ai-research',
    'lgai-exaone': 'lg-ai-research',
    'lgresearch': 'lg-ai-research',
    'liquid': 'liquid-ai',
    'liquid-ai': 'liquid-ai',
    'liquidai': 'liquid-ai',
    'meituan': 'meituan',
    'meituan-longcat': 'meituan',
    'longcat': 'meituan',
    'meta': 'meta',
    'meta-llama': 'meta',
    'meta-models': 'meta',
    'facebook': 'meta',
    'llama': 'meta',
    'microsoft': 'microsoft',
    'microsoft-ai': 'microsoft',
    'minimax': 'minimax',
    'minimaxai': 'minimax',
    'minimaxi': 'minimax',
    'mistral': 'mistral',
    'mistral-ai': 'mistral',
    'mistralai': 'mistral',
    'moonshot': 'moonshot-ai',
    'moonshot-ai': 'moonshot-ai',
    'moonshotai': 'moonshot-ai',
    'nvidia': 'nvidia',
    'openai': 'openai',
    'openbmb': 'openbmb',
    'perplexity': 'perplexity',
    'reka': 'reka',
    'reka-ai': 'reka',
    'shanghai-ai-lab': 'shanghai-ai-lab',
    'shanghai-ai-laboratory': 'shanghai-ai-lab',
    'internlm': 'shanghai-ai-lab',
    'stepfun': 'stepfun',
    'stepfun-ai': 'stepfun',
    'swiss-ai': 'swiss-ai',
    'swissai': 'swiss-ai',
    'tencent': 'tencent',
    'hunyuan': 'tencent',
    'thinking-machines': 'thinking-machines',
    'thinkingmachines': 'thinking-machines',
    'tii': 'tii',
    'tiiuae': 'tii',
    'writer': 'writer',
    'x-ai': 'xai',
    'xai': 'xai',
    'xiaomi': 'xiaomi',
    'xiaomimimo': 'xiaomi',
    'z-ai': 'zhipu',
    'zai': 'zhipu',
    'zai-org': 'zhipu',
    'zhipu': 'zhipu',
    'zhipu-ai': 'zhipu',
    'zhipuai': 'zhipu',
    'bigmodel': 'zhipu',
    'thudm': 'zhipu',
}

# Explicit host -> canonical organization overrides (handles subdomains,
# CDN/storage buckets, and known third-party benchmark hosts).
DOMAIN_ORG_OVERRIDES: dict[str, str] = {
    'openai.com': 'openai',
    'anthropic.com': 'anthropic',
    'assets.anthropic.com': 'anthropic',
    'google.com': 'google',
    'blog.google': 'google',
    'deepmind.google': 'google',
    'ai.google.dev': 'google',
    'storage.googleapis.com': 'google',
    'ai.meta.com': 'meta',
    'research.meta.ai': 'meta',
    'llama.com': 'meta',
    'meta.com': 'meta',
    'mistral.ai': 'mistral',
    'x.ai': 'xai',
    'media.x.ai': 'xai',
    'z.ai': 'zhipu',
    'cdn.bigmodel.cn': 'zhipu',
    'qwen.ai': 'alibaba',
    'qwenlm.github.io': 'alibaba',
    'alibabacloud.com': 'alibaba',
    'deepseek.com': 'deepseek',
    'moonshot.ai': 'moonshot-ai',
    'moonshot.cn': 'moonshot-ai',
    'cohere.com': 'cohere',
    'amazon.com': 'amazon',
    'aws.amazon.com': 'amazon',
    'research.nvidia.com': 'nvidia',
    'nvidia.com': 'nvidia',
    'microsoft.com': 'microsoft',
    'microsoft.ai': 'microsoft',
    'seed.bytedance.com': 'bytedance',
    'lf3-static.bytednsdoc.com': 'bytedance',
    'minimax.io': 'minimax',
    'minimaxi.com': 'minimax',
    'static.stepfun.com': 'stepfun',
    'stepfun.com': 'stepfun',
    'liquid.ai': 'liquid-ai',
    'allenai.org': 'allen-ai',
    'ernie.baidu.com': 'baidu',
    'mimo.xiaomi.com': 'xiaomi',
    'longcat.chat': 'meituan',
    'intranetproxy.alipay.com': 'inclusionai',
    'mdn.alipayobjects.com': 'inclusionai',
    'inceptionlabs.ai': 'inception-labs',
    'ai21.com': 'ai21',
    'reka.ai': 'reka',
    'ibm.com': 'ibm',
    'apple.com': 'apple',
    'perplexity.ai': 'perplexity',
    'writer.com': 'writer',
    # Known independent third-party benchmarks / leaderboards
    'artificialanalysis.ai': 'artificial-analysis',
    'vals.ai': 'vals-ai',
    'tbench.ai': 'terminal-bench',
    'epoch.ai': 'epoch-ai',
    'swebench.com': 'swebench',
    'scale.com': 'scale-ai',
    'seal.scale.com': 'scale-ai',
    'lmarena.ai': 'lmarena',
    'arena.ai': 'lmarena',
    'livebench.ai': 'livebench',
    'helm.stanford.edu': 'stanford-crfm',
    'crfm.stanford.edu': 'stanford-crfm',
    'matharena.ai': 'matharena',
    'cognition.com': 'cognition',
    'vellum.ai': 'vellum',
    'opencompass.org.cn': 'opencompass',
    'arcprize.org': 'arc-prize',
    'simple-bench.com': 'simple-bench',
    'harborframework.com': 'harbor',
}


def canonical_org(raw: str | None) -> str | None:
    """Normalize an organization name, namespace, or handle to a canonical slug."""
    if not raw or not isinstance(raw, str):
        return None
    slug = re.sub(r'[^a-z0-9]+', '-', raw.strip().lower()).strip('-')
    if not slug or slug in {'unknown', 'none', 'null', 'na', 'n-a'}:
        return None
    return ORG_ALIASES.get(slug, slug)


def publisher_org_from_url(url: str | None) -> str | None:
    """Return the canonical publishing organization for an original source URL.

    Returns ``None`` for empty/non-HTTP values, aggregator/index domains
    (Papers with Code, LLM Stats, arXiv, OpenReview, etc.), or multi-tenant
    editorial pages that carry no organization handle.
    """
    if not url or not isinstance(url, str):
        return None
    text = url.strip()
    if not text.startswith(('http://', 'https://')):
        return None

    parsed = urlparse(text)
    host = (parsed.hostname or '').lower().removeprefix('www.')
    if not host or host in AGGREGATOR_AND_INDEX_HOSTS:
        return None
    if any(host.endswith(f'.{agg}') for agg in AGGREGATOR_AND_INDEX_HOSTS):
        return None

    path_parts = [part for part in parsed.path.split('/') if part]

    if host in _ORG_PATH_HOSTS:
        return canonical_org(path_parts[0]) if path_parts else None

    if host == 'huggingface.co':
        if not path_parts or path_parts[0].lower() in _HF_NON_ORG_PREFIXES:
            return None
        if path_parts[0].lower() in {'datasets', 'spaces'}:
            return canonical_org(path_parts[1]) if len(path_parts) > 1 else None
        return canonical_org(path_parts[0])

    if host in DOMAIN_ORG_OVERRIDES:
        return DOMAIN_ORG_OVERRIDES[host]

    if host.endswith('.github.io'):
        owner = host.removesuffix('.github.io')
        return canonical_org(owner) if owner else None

    # Fall back to registrable domain stem (e.g. `blog.example.org` -> `example`).
    parts = host.split('.')
    if len(parts) >= 2:
        # Handle 2-part ccTLDs like `.co.uk`, `.org.cn`, `.com.cn`
        if len(parts) >= 3 and parts[-2] in {'co', 'com', 'org', 'ac', 'edu', 'gov', 'ne'}:
            return canonical_org(parts[-3])
        return canonical_org(parts[-2])
    return canonical_org(host)


def relationship_from_cited_urls(
    developer_candidates: Iterable[str | None],
    cited_urls: Iterable[str | None],
) -> tuple[str, str]:
    """Derive ``evaluator_relationship`` from original cited source URLs.

    Returns ``(relationship, reason)`` where ``relationship`` is one of
    ``first_party``, ``third_party``, or ``other``:
      - ``first_party`` when the first resolvable original publisher URL
        belongs to the model's developer organization;
      - ``third_party`` when it belongs to a different organization;
      - ``other`` when no original publisher URL exists (or only aggregator /
        paper-index URLs are present) or the model developer is unknown.
    """
    dev_orgs = {
        org
        for candidate in developer_candidates
        if (org := canonical_org(candidate)) is not None
    }
    for url in cited_urls:
        pub_org = publisher_org_from_url(url)
        if pub_org is None:
            continue
        if not dev_orgs:
            return (
                EvaluatorRelationship.other.value,
                'unknown_model_developer',
            )
        if pub_org in dev_orgs:
            return (
                EvaluatorRelationship.first_party.value,
                'source_matches_model_developer',
            )
        return (
            EvaluatorRelationship.third_party.value,
            'source_differs_from_model_developer',
        )

    return EvaluatorRelationship.other.value, 'no_original_publisher_url'
