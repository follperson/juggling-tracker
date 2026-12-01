"""The reverse association must not receive the nominated fit as a prior."""
from juggletrack.detect.reverse_identity import compare_reverse, reverse_hypotheses
from juggletrack.types import Arc, Detection


def raw():
    return [Detection(frame_idx=f, t=f/30, x=.3+f*.002, y=.3+f*.004,
                      w=.02, h=.02, confidence=.9) for f in range(20)]


def test_raw_reverse_recovers_linear_path_and_preserves_rows():
    rows = raw()
    result = reverse_hypotheses(rows, 19, 640, 480)
    assert result[0]['observed_path'][-1]['row'] == 19
    assert len(result[0]['observed_path']) >= 15
    for p in result[0]['observed_path']:
        assert p['x'] == rows[p['row']].x
        assert p['t'] == rows[p['row']].t


def test_comparison_does_not_change_backward_hypotheses():
    rows = raw()
    hypotheses = reverse_hypotheses(rows, 19, 640, 480)
    before = [[p['row'] for p in h['observed_path']] for h in hypotheses]
    fits = [Arc(id=i, t_start=0, t_end=.5, ay=0, by=.12, cy=.3,
                bx=.06, cx=x, n_points=15, rmse=0) for i, x in [(1, .3), (2, .7)]]
    a = compare_reverse(hypotheses, fits, 1, 640, 480)
    b = compare_reverse(hypotheses, fits, 2, 640, 480)
    assert a['hypotheses'][0]['fits'][0]['arc_id'] == 1
    assert [h['rows'] for h in a['hypotheses']] == before
    assert [h['rows'] for h in b['hypotheses']] == before
    assert reverse_hypotheses(rows, 19, 640, 480) == hypotheses


def test_no_interpolated_rows_across_gap():
    rows = [d for d in raw() if d.frame_idx not in (10, 11, 12)]
    result = reverse_hypotheses(rows, len(rows)-1, 640, 480)
    assert all(p['frame_idx'] not in (10, 11, 12)
               for h in result for p in h['observed_path'])
