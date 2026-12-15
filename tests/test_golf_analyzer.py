import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from golf_analyzer import (PHASES, detect_phases, fit_region, frame_metrics, sampled_frames,
                           shaft_candidates, smooth, stabilize_club)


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

    @staticmethod
    def swing_pose(keyframes, heights):
        points = np.zeros((96, 33, 3))
        points[:, [7, 8], 1] = 20
        points[:, [29, 30], 1] = 120
        points[:, [23, 24], :2] = [50, 75]
        points[:, [15, 16], 0] = 55
        points[:, [15, 16], 1] = np.interp(np.arange(len(points)), keyframes, heights)[:, None]
        return points

    def test_top_precedes_higher_follow_through_peak(self):
        points = self.swing_pose([0, 19, 30, 40, 52, 65, 95], [90, 90, 33, 84, 15, 90, 90])
        self.assertEqual(detect_phases(points, 30)["Top"], 30)

    def test_impact_precedes_closer_post_swing_reset(self):
        points = self.swing_pose([0, 19, 30, 40, 51, 63, 95], [90, 90, 15, 79, 39, 90, 90])
        self.assertEqual(detect_phases(points, 30)["Impact"], 40)

    def test_portrait_framing_keeps_head_and_feet_with_padding(self):
        tracks = {"sourceSize": (464, 832),
                  "frames": [{"pose": {"0": [220, 35, 1], "31": [230, 795, 1]},
                              "clubhead": {"xy": [430, 725]}}]}
        x, y, width, height = fit_region(tracks, 980 / 800)
        self.assertLess(x, 0)
        self.assertGreater(x + width, 464)
        self.assertLess(y, 35)
        self.assertGreater(y + height, 795)
        self.assertAlmostEqual(width / height, 980 / 800)

    @patch("golf_analyzer.cv2.VideoCapture")
    def test_variable_frame_timestamps_and_cached_window(self, factory):
        capture = factory.return_value
        capture.read.side_effect = [(True, x) for x in "ABCD"] + [(False, None)]
        capture.get.side_effect = lambda key: (
            30 if key == cv2.CAP_PROP_FPS else next(capture.timestamps))
        capture.timestamps = iter([1000, 1020, 1130, 1170])
        self.assertEqual(list(sampled_frames("vfr.mov", 30, first=1, stop=6)), list("BBCCD"))
        capture.set.assert_called_once_with(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        capture.release.assert_called_once()

    def test_polar_club_arc_rejects_a_background_edge_jump(self):
        angles = np.linspace(2.9, 3.5, 15)
        coords = 55 * np.column_stack((np.cos(angles), np.sin(angles)))
        coords[7] = [160, 0]
        arc, tracked = stabilize_club(coords, np.zeros_like(coords), np.full(15, 100.),
                                      np.ones(15, dtype=bool), {"Backswing": 5, "Impact": 10}, None, 30)
        self.assertFalse(tracked[7])
        np.testing.assert_allclose(np.linalg.norm(arc, axis=1), 55)
        self.assertLess(np.linalg.norm(np.diff(arc, axis=0), axis=1).max(), 4)

    def test_shaft_candidate_follows_visible_line(self):
        frame = np.full((400, 400, 3), 220, dtype=np.uint8)
        grip = np.array([150, 150])
        expected = np.array([260, 190])
        cv2.line(frame, tuple(grip), tuple(expected), (20, 20, 20), 2, cv2.LINE_AA)
        cv2.circle(frame, tuple(expected), 7, (18, 18, 18), -1, cv2.LINE_AA)
        endpoints, score, _ = shaft_candidates(frame, grip, 160)
        result = endpoints[np.unravel_index(np.argmax(score), score.shape)]
        self.assertLess(np.linalg.norm(result - expected), 15)
