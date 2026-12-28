"""EEE-only peer conventions and compact cross-file facts. ATIF is not changed."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any


def _obj(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _objects(value: Any):
    return (
        (v for v in value if isinstance(v, dict))
        if isinstance(value, list)
        else iter(())
    )


def _label(v: Any) -> bool:
    return isinstance(v, str) and bool(v.strip())


def _integer(v: Any) -> bool:
    return type(v) is int and v >= 1


def _labels(value: Any, label: str) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or not all(_label(x) for x in value)
    ):
        raise ValueError(f'{label} must be a nonempty array of names')
    if len(set(value)) != len(value):
        raise ValueError(f'duplicate {label}')
    return value


def _siblings(root: dict):
    return _objects(root.get('subagent_trajectories'))


def _peer_events(root: dict, topology: Any) -> set[str]:
    """Check each canonical send once, then resolve receipts without traversal-order dependence."""
    if not isinstance(topology, dict) or topology.get('kind') != 'peer':
        raise ValueError("eee_topology.kind must be 'peer'")
    channels = set(
        _labels(_obj(root.get('extra')).get('eee_channels'), 'channel')
    )
    peers = {}
    for child in _siblings(root):
        key = child.get('trajectory_id')
        if not _label(key) or key in peers:
            raise ValueError('missing or duplicate peer trajectory_id')
        peers[key] = child
    if len(peers) < 2:
        raise ValueError(
            'a peer harness needs at least two embedded participants'
        )
    if _obj(root.get('agent')).get('model_name') is not None:
        raise ValueError('a peer harness has no model')
    dispatched = set()
    for step in _objects(root.get('steps')):
        extra = _obj(step.get('extra'))
        if (
            step.get('model_name') is not None
            or (
                step.get('source') == 'agent'
                and (
                    type(step.get('llm_call_count')) is not int
                    or step['llm_call_count'] != 0
                )
            )
            or 'eee_message' in extra
            or 'eee_message_refs' in extra
        ):
            raise ValueError(
                'peer harness must not model, speak, or make inference calls'
            )
        for result in _objects(_obj(step.get('observation')).get('results')):
            for ref in _objects(result.get('subagent_trajectory_ref')):
                peer = ref.get('trajectory_id')
                if (
                    not _label(peer)
                    or peer not in peers
                    or step.get('source') != 'agent'
                    or peer in dispatched
                ):
                    raise ValueError(
                        'invalid or duplicate harness participant registration'
                    )
                dispatched.add(peer)
    if dispatched != peers.keys():
        raise ValueError(
            'harness registration must reference every immediate peer exactly once'
        )
    if not _label(topology.get('protocol')) or not _integer(
        topology.get('rounds')
    ):
        raise ValueError(
            'peer topology requires a protocol and positive rounds'
        )
    edges = topology.get('edges')
    if not isinstance(edges, list):
        raise ValueError('peer topology edges must be directed [from,to] pairs')
    allowed = set()
    for edge in edges:
        if (
            not isinstance(edge, list)
            or len(edge) != 2
            or not all(_label(v) and v in peers for v in edge)
            or tuple(edge) in allowed
        ):
            raise ValueError('invalid or duplicate topology edge')
        allowed.add(tuple(edge))
    messages: dict[str, tuple[int, set[str]]] = {}
    sequences: set[int] = set()
    for sender, child in peers.items():
        for step in _objects(child.get('steps')):
            extra = _obj(step.get('extra'))
            if 'eee_message' not in extra:
                continue
            m = _obj(extra['eee_message'])
            mid, seq = m.get('id'), m.get('seq')
            if not _label(mid) or mid in messages:
                raise ValueError('missing or duplicate message id')
            if not _integer(seq) or seq in sequences:
                raise ValueError(
                    'message seq must be a unique positive integer'
                )
            if step.get('source') != 'agent' or m.get('from') != sender:
                raise ValueError(
                    'message sender must match its producing agent trajectory'
                )
            recipients = set(_labels(m.get('to'), 'recipient'))
            if not recipients <= peers.keys():
                raise ValueError('unknown message recipient')
            if any((sender, r) not in allowed for r in recipients):
                raise ValueError(
                    'message destination not on a declared topology edge'
                )
            if not _label(m.get('channel')) or m['channel'] not in channels:
                raise ValueError('message channel is not declared')
            if not _integer(m.get('round')) or m['round'] > topology['rounds']:
                raise ValueError('message round outside declared range')
            messages[mid] = (seq, recipients)
            sequences.add(seq)
    for participant, child in peers.items():
        watermark = 0
        for step in _objects(child.get('steps')):
            extra = _obj(step.get('extra'))
            if 'eee_message_refs' in extra:
                for ref in _labels(
                    extra['eee_message_refs'], 'message reference'
                ):
                    if ref not in messages:
                        raise ValueError('unknown message reference')
                    seq, recipients = messages[ref]
                    if participant not in recipients:
                        raise ValueError(
                            'message reference is not addressed to this recipient'
                        )
                    watermark = max(watermark, seq)
            if 'eee_message' in extra:
                seq = extra['eee_message']['seq']
                if seq <= watermark:
                    raise ValueError(
                        'message seq must follow prior sends and any messages read'
                    )
                watermark = seq
    return set(peers)


def _trajectories(row: dict):
    """Visit carried payloads exactly once, including linked files; never follow a URI."""
    root = _obj(row.get('trace'))
    stack = [root, *_objects(list(_obj(row.get('linked_traces')).values()))]
    while stack:
        trajectory = stack.pop()
        yield trajectory
        stack.extend(_siblings(trajectory))


@dataclass
class TraceFacts:
    # No messages, free text, file bodies, or per-step arrays survive summarization.
    models: set[tuple[str, str]] = field(default_factory=set)
    agent_ids: set[str] = field(default_factory=set)
    named_counts: dict[tuple[tuple, str], int] = field(default_factory=dict)
    root_ids: dict[tuple, str] = field(default_factory=dict)
    active: dict[tuple, frozenset[str]] = field(default_factory=dict)
    has_peers: bool = False
    first_error: str | None = None

    def add(self, rollout: tuple, row: dict) -> None:
        root = _obj(row.get('trace'))
        root_id = root.get('trajectory_id')
        if _label(root_id):
            self.root_ids[rollout] = root_id
        root_extra = _obj(root.get('extra'))
        peer_mode = 'eee_topology' in root_extra
        peers = set()
        if peer_mode:
            self.has_peers = True
            try:
                peers = _peer_events(root, root_extra['eee_topology'])
                self.agent_ids.update(peers)
                self.active[rollout] = frozenset(peers)
                mid = row.get('model_id')
                if (
                    not _label(mid)
                    or mid.count('/') != 1
                    or not mid.startswith('systems/')
                    or not mid[8:].strip()
                ):
                    raise ValueError(
                        'peer run must use its own systems/<slug> model_id'
                    )
            except ValueError as exc:
                self.first_error = self.first_error or str(exc)
        scores = list(_objects(row.get('scores')))
        scoped = any(s.get('agent_id') is not None for s in scores)
        keys = set()
        for score in scores:
            owner = score.get('agent_id')
            if _label(owner):
                self.agent_ids.add(owner)
                if peer_mode and owner not in peers:
                    self.first_error = (
                        self.first_error
                        or 'score agent_id is not a participant in this rollout'
                    )
            metric = score.get('evaluation_result_id')
            if scoped or peer_mode:
                if (metric is None or isinstance(metric, str)) and (
                    owner is None or isinstance(owner, str)
                ):
                    key = (metric, owner)
                    if key in keys:
                        self.first_error = (
                            self.first_error
                            or 'duplicate score for the same metric and agent_id'
                        )
                    keys.add(key)
        direct = {id(child) for child in _siblings(root)}
        for trajectory in _trajectories(row):
            tid = trajectory.get('trajectory_id')
            bound = tid if _label(tid) else ''
            if bound:
                key = (rollout, bound)
                steps = trajectory.get('steps')
                count = len(steps) if isinstance(steps, list) else 0
                # ATIF allows identical ids under different parents. An EEE
                # citation must not silently pick one of those trajectories.
                self.named_counts[key] = (
                    -1 if key in self.named_counts else count
                )
            model = _obj(trajectory.get('agent')).get('model_name')
            if _label(model):
                self.models.add((bound, model))
            for step in _objects(trajectory.get('steps')):
                model = step.get('model_name')
                if _label(model):
                    # Outside the peer profile a step may legitimately switch
                    # to another registered model (e.g. a grader).
                    owner = (
                        bound if peer_mode and id(trajectory) in direct else ''
                    )
                    self.models.add((owner, model))
                extra = _obj(step.get('extra'))
                if ('eee_message' in extra or 'eee_message_refs' in extra) and (
                    not peer_mode or id(trajectory) not in direct
                ):
                    self.first_error = (
                        self.first_error
                        or 'peer messages require a participant under a declared peer topology'
                    )


def roster(data: dict) -> dict[str, dict]:
    return {
        p['agent_id']: p
        for p in _objects(data.get('participants'))
        if _label(p.get('agent_id'))
    }


def roster_errors(data: dict, repo_path: str | None = None) -> list[str]:
    counts = Counter(
        p['agent_id']
        for p in _objects(data.get('participants'))
        if _label(p.get('agent_id'))
    )
    errors = [
        f'duplicate agent_id {aid!r} in participants'
        for aid, n in counts.items()
        if n > 1
    ]
    identity = _obj(data.get('model_info')).get('id')
    if counts and isinstance(identity, str) and identity.startswith('systems/'):
        if identity.count('/') != 1 or not identity[8:].strip():
            errors.append('evaluated peer system id must be systems/<slug>')
        if (
            repo_path
            and repo_path.startswith('data/')
            and len(repo_path.split('/')) == 5
        ):
            slug = '/'.join(repo_path.split('/')[2:4])
            if slug != identity:
                errors.append(
                    f'peer system must be filed under {identity!r}, not {slug!r}'
                )
        if any(
            _obj(p.get('model_info')).get('id') == identity
            for p in roster(data).values()
        ):
            errors.append('a peer system must not reuse a participant model id')
    return errors


def agent_errors(data: dict, refs: set | frozenset) -> list[str]:
    participants = roster(data)
    invalid = sorted(
        a
        for a in refs
        if a not in participants
        or participants[a].get('count') not in (None, 1)
    )
    return (
        [f'agent_id(s) not declared as individual participants: {invalid!r}']
        if invalid
        else []
    )


def model_errors(data: dict, facts: TraceFacts) -> list[str]:
    if facts.has_peers and not data.get('participants'):
        return ['peer runs require aggregate participants']
    errors = agent_errors(data, facts.agent_ids)
    if not data.get('participants'):
        return errors  # no new requirements on conventional single-model runs
    participants = roster(data)
    models = {
        name: _obj(p.get('model_info')) for name, p in participants.items()
    }
    # Exact canonical ids (not guessed aliases) keep model attribution auditable.
    all_ids = {m['id'] for m in models.values() if _label(m.get('id'))}
    for aid, model in sorted(facts.models):
        expected = models.get(aid)
        if (
            expected is not None and model != expected.get('id')
        ) or model not in all_ids:
            errors.append(
                f'model {model!r} does not match declared participants for trajectory {aid!r}'
            )
    return errors


def item_agents(row: dict) -> set[str]:
    return {
        v['agent_id']
        for v in [
            _obj(row.get('evaluation')),
            *_objects(row.get('answer_attribution')),
        ]
        if _label(v.get('agent_id'))
    }


@dataclass
class ItemScoreIndex:
    """Only scoped metric groups opt into uniqueness; legacy rows are unchanged."""

    seen: set[tuple] = field(default_factory=set)
    scoped: set[tuple] = field(default_factory=set)
    repeated: set[tuple] = field(default_factory=set)

    def add(self, rollout: tuple, row: dict) -> None:
        result = row.get('evaluation_result_id')
        owner = _obj(row.get('evaluation')).get('agent_id')
        if not (result is None or isinstance(result, str)) or not (
            owner is None or _label(owner)
        ):
            return
        metric = (rollout, result)
        key = (metric, owner)
        if owner is not None:
            self.scoped.add(metric)
        if key in self.seen:
            self.repeated.add(metric)
        self.seen.add(key)

    def duplicate(self) -> bool:
        return not self.repeated.isdisjoint(self.scoped)
