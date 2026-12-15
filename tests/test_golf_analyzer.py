import unittest

import cv2
import numpy as np

from golf_analyzer import PHASES, detect_phases, frame_metrics, shaft_candidates, smooth


class GolfAnalyzerTests(unittest.TestCase):
    def test_smoothing_preserves_shape_and_empty_input(self):
        np.testing.assert_array_equal(smooth(np.empty((0, 2)), 2), np.empty((0, 2)))
        np.testing.assert_array_equal(smooth([[0, 10], [8, 10], [0, 10]], 1),
                                      [[2, 10], [4, 10], [2, 10]])

    def test_phases_and_metrics_follow_kinematics(self):
        points = np.zeros((95, 33, 3))
        points[:, [7, 8], 1] = 20
        points[:, [29, 30], 1] = 120
        points[:, [23, 24], :2] = [50, 75]
        points[:, [11, 12], :2] = [50, 40]
        wrist_y = np.interp(np.arange(len(points)), [0, 25, 45, 55, 70, 94],
                            [90, 90, 18, 90, 28, 28])
        points[:, [15, 16], 0] = 55
        points[:, [15, 16], 1] = wrist_y[:, None]
        markers = detect_phases(points, 30)
        self.assertEqual(tuple(markers), PHASES)
        self.assertEqual(list(markers.values()), sorted(set(markers.values())))
        self.assertLessEqual(abs(markers["Top"] - 45), 1)
        self.assertLessEqual(abs(markers["Impact"] - 55), 1)
        club = np.column_stack((np.full(len(points), 100), wrist_y + 15))
        points[45, [7, 8], 1] -= 10
        points[45, [11, 12], 0] += 35
        metrics = frame_metrics(points, club, markers, 150)
        self.assertEqual(metrics[45]["torsoLeanDeg"], 45)
        self.assertEqual(metrics[45]["headHeightCm"], 15)
        self.assertEqual(metrics[markers["Impact"]]["preImpactGapPct"], 0)
        self.assertIsNone(metrics[-1]["preImpactGapPct"])

    def test_no_swing_is_not_labeled_as_a_swing(self):
        with self.assertRaisesRegex(ValueError, "complete backswing"):
            detect_phases(np.zeros((60, 33, 3)), 30)

    def test_shaft_candidate_follows_visible_line(self):
        frame = np.full((400, 400, 3), 220, dtype=np.uint8)
        grip = np.array([150, 150])
        expected = np.array([260, 190])
        cv2.line(frame, tuple(grip), tuple(expected), (20, 20, 20), 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(expected), 7, (18, 18, 18), -1, cv2.LINE_AA)
        endpoints, score, _ = shaft_candidates(frame, grip, 160)
        result = endpoints[np.unravel_index(np.argmax(score), score.shape)]
        self.assertLess(np.linalg.norm(result - expected), 15)
