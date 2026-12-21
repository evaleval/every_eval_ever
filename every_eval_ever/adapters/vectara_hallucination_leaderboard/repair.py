"""Correct published Vectara leaderboard records to what the fixed adapter emits.

A reasoning-effort tier in the id (``openai/gpt-5-high-2025-08-07``) moves to
``model_info.additional_details`` and the snapshot date stays; the ``qwen/``
folder name takes the HF namespace's casing (``Qwen/``); and
``model_info.developer`` is the registry org. The source path stays readable
in ``source_metadata.additional_details.source_file``.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

from every_eval_ever.adapters.vectara_hallucination_leaderboard.adapter import (
    HF_NAMESPACE_CASING,
    split_reasoning_effort,
)
from every_eval_ever.helpers.developer import developer_for
from every_eval_ever.tools.repair_normalization import fixes


def fix_record(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the corrected record, or None when it must be removed."""
    if fixes.is_unattributed(record):
        return None
    fixed = fixes.replace_id_prefix(record, HF_NAMESPACE_CASING)
    fixed = fixes.peel_run_settings(fixed, split=split_reasoning_effort)
    out = copy.deepcopy(fixed)
    info = out.setdefault('model_info', {})
    developer = developer_for(info.get('developer'))
    if developer:
        info['developer'] = developer
    return out
