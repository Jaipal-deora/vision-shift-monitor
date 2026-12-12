import numpy as np
from vision_shift_monitor.detectors import MMDDetector, MSPDetector, calibrate_threshold


def test_msp_score_rises_when_confidence_drops():
    confident = np.tile([10.0] + [0.0] * 9, (200, 1))
    uncertain = np.zeros((200, 10))
    det = MSPDetector(None, confident)
    assert det.score(None, uncertain) > det.score(None, confident)


def test_mmd_score_rises_under_shift():
    rng = np.random.default_rng(0)
    det = MMDDetector(rng.normal(size=(1000, 16)), None, n_ref=500, seed=0)
    same = det.score(rng.normal(size=(300, 16)), None)
    shifted = det.score(rng.normal(loc=1.0, size=(300, 16)), None)
    assert shifted > same


def test_threshold_gives_requested_false_alarm_rate():
    scores = np.arange(100.0)
    thr = calibrate_threshold(scores, alpha=0.05)
    assert (scores > thr).mean() <= 0.06