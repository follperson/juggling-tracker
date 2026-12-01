"""Experimental observation-only lifecycle of the live engine's instantaneous candidates."""
from __future__ import annotations


class ProvisionalDrops:
    """Window arc IDs are not persistent ball IDs; use explicit, conservative alignment."""

    def __init__(self):
        self.report = dict(
            hypothesis=dict(event_tolerance_s=0.15, x_tolerance=0.10,
                            persistence_s=0.20, persistence_observations=2),
            qualification=("Expert experiment only. Starts are current two-signal live candidates, "
                           "not physical losses. Persistence is observational; confirms use the "
                           "unchanged engine ledger. Local arc IDs change each analysis and are "
                           "not ball identities. Support bounds describe fitted arcs, not contact. "
                           "sparse_support flags fewer than ten fitted points for review only, not a gate. "
                           "Exact contributing detection membership is unavailable. "
                           "Ambiguous alignment never asserts identity. Finalize cannot start warnings."),
            snapshots=[], transitions=[], episodes=[],
        )
        self._sequence = None
        self._active: dict[int, dict] = {}
        self._seen_confirmations = 0

    @staticmethod
    def _near(a, b):
        return abs(a['estimated_event_t'] - b['estimated_event_t']) <= 0.15 and abs(a['x'] - b['x']) <= 0.10

    def _emit(self, episode, action, position, phase, **extra):
        self.report['transitions'].append(dict(
            episode_id=episode['id'], action=action, phase=phase, **position, **extra))
        episode['status'] = action

    def observe(self, snapshot, confirmations, *, position, phase):
        fresh = snapshot is not None and snapshot['sequence'] != self._sequence
        if fresh:
            self._sequence = snapshot['sequence']
            candidates = snapshot['candidates']
            self.report['snapshots'].append(dict(**snapshot, phase=phase, **position))
            if phase == 'feed':
                # Old engine-confirmed estimates must not repeatedly issue from an aging window.
                candidates = [c for c in candidates if not any(
                    abs(c['estimated_event_t'] - t) <= 0.15
                    for t in confirmations[:self._seen_confirmations])]
                edges = {i: [j for j, c in enumerate(candidates) if self._near(e['latest'], c)]
                         for i, e in self._active.items()}
                reverse = {j: [i for i, js in edges.items() if j in js]
                           for j in range(len(candidates))}
                matched = set()
                for i, e in list(self._active.items()):
                    js = edges[i]
                    if len(js) == 1 and len(reverse[js[0]]) == 1:
                        j = js[0]
                        matched.add(j)
                        e['latest'] = candidates[j]
                        e['observations'] += 1
                        persistent = e['observations'] >= 2 and position['state_t'] - e['started_t'] >= 0.20 - 1e-9
                        e['persistent'] = persistent
                        self._emit(e, 'update', position, phase, candidate=candidates[j],
                                   alignment='unique_time_and_x', persistent=persistent)
                    else:
                        reason = 'ambiguous_alignment' if js else 'absent_from_current_candidate_set'
                        self._emit(e, 'retract', position, phase, reason=reason)
                        del self._active[i]
                for j, c in enumerate(candidates):
                    if j in matched:
                        continue
                    i = len(self.report['episodes']) + 1
                    e = dict(id=i, started_t=position['state_t'], first=c, latest=c,
                             observations=1, persistent=False)
                    self.report['episodes'].append(e)
                    self._active[i] = e
                    self._emit(e, 'start', position, phase, candidate=c,
                               alignment='ambiguous_new_identity' if reverse[j] else 'new_local_candidate')
        # Do not assign one confirmation to several nearby provisional identities.
        for t in confirmations[self._seen_confirmations:]:
            possible = [e for e in self._active.values()
                        if abs(e['latest']['estimated_event_t'] - t) <= 0.15]
            if len(possible) == 1:
                e = possible[0]
                self._emit(e, 'confirm', position, phase, estimated_event_t=t,
                           alignment='unique_event_time_only_engine_has_no_x',
                           finalized_only=phase == 'finalize')
                del self._active[e['id']]
            else:
                self.report['transitions'].append(dict(
                    episode_id=None, action='unmatched_confirmation', phase=phase,
                    estimated_event_t=t, candidate_episode_ids=[e['id'] for e in possible],
                    alignment='ambiguous' if possible else 'no_active_candidate', **position))
        self._seen_confirmations = len(confirmations)
        if phase == 'finalize':
            for e in self._active.values():
                self._emit(e, 'expire', position, phase, reason='session_closed_without_confirmation')
            self._active.clear()
