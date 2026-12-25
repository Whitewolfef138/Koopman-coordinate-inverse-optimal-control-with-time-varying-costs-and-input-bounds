import numpy as np

from koopman_revision.report import COMPLETION, POSE_REACHED, _add_completion_scores, _summary
from koopman_revision.systems import SYSTEMS


def test_completion_requires_a_full_rollout_and_pose_tolerance():
    rows = [
        {"seed": 1, "objective": "1", "position_error": "0.04", "attitude_error": "0.05"},
        {"seed": 1, "objective": "1", "position_error": "0.04", "attitude_error": "0.09"},
        {"seed": 2, "failure": "ZYX pitch chart exit"},
    ]
    _add_completion_scores(rows, SYSTEMS["drone"])
    assert [row[COMPLETION] for row in rows] == ["100", "100", "0"]
    assert [row[POSE_REACHED] for row in rows] == ["100", "0", "0"]
    mean, sd, contributing = _summary(rows, POSE_REACHED, include_failures=True)
    assert contributing == 2
    np.testing.assert_allclose([mean, sd], [25, np.std([50, 0], ddof=1)])
