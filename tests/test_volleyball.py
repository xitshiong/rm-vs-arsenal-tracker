import json
import unittest
from pathlib import Path

import numpy as np

from volleyball_court import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    build_homography,
    classify_team,
    compute_court_metrics,
    court_lines,
    is_on_court,
    project_points,
)
from volleyball_visuals import VolleyballRenderer


class VolleyballTrackerTests(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(Path("volleyball-profile.json").read_text())

    def test_court_homography_round_trip(self):
        h_c2i, h_i2c = build_homography(self.profile["anchors"])
        sample = np.array([[0.0, 18.0], [9.0, 18.0], [4.5, 12.0], [4.5, 9.0]], dtype=np.float32)
        img_pts = project_points(sample, h_c2i)
        back = project_points(img_pts, h_i2c)
        np.testing.assert_allclose(back, sample, atol=1e-2)
        self.assertEqual(len(court_lines()), 7)

    def test_on_court_filters_bench_and_officials(self):
        self.assertTrue(is_on_court(4.5, 14.0))
        self.assertTrue(is_on_court(1.2, 19.5))   # near-side server behind baseline
        self.assertTrue(is_on_court(4.5, 4.0))    # far-side defender
        self.assertTrue(is_on_court(5.0, -1.8))   # far-side server run-up behind baseline
        self.assertFalse(is_on_court(-2.5, 5.0))  # far-left bench
        self.assertFalse(is_on_court(-0.8, 17.2))  # near-left line judge
        self.assertFalse(is_on_court(12.0, 9.0))  # up-referee on stand

    def test_team_classification_uses_net_side_and_sky_blue_kit(self):
        self.assertEqual(classify_team(4.5, 13.0), "near")
        self.assertEqual(classify_team(4.5, 5.0), "far")
        # Sky-blue torso patch right at the net should classify as far team (UCLA)
        sky_frame = np.full((120, 120, 3), (235, 165, 55), dtype=np.uint8)  # BGR sky-blue
        self.assertEqual(classify_team(4.5, 9.3, sky_frame, [20, 10, 100, 110]), "far")
        white_frame = np.full((120, 120, 3), (240, 240, 240), dtype=np.uint8)
        self.assertEqual(classify_team(4.5, 9.3, white_frame, [20, 10, 100, 110]), "near")

    def test_court_metrics_computes_spread_coverage_and_peak_jump(self):
        players = [
            {"id": 1, "team": "near", "court": [1.0, 12.0], "jumpCm": 0.0},
            {"id": 2, "team": "near", "court": [8.0, 12.0], "jumpCm": 68.0},
            {"id": 3, "team": "near", "court": [4.5, 17.0], "jumpCm": 0.0},
            {"id": 4, "team": "far", "court": [4.5, 4.0], "jumpCm": 40.0},
        ]
        metrics = compute_court_metrics(players)
        self.assertEqual(metrics["nearCount"], 3)
        self.assertEqual(metrics["farCount"], 1)
        self.assertAlmostEqual(metrics["spreadM"], 7.0)
        self.assertAlmostEqual(metrics["depthM"], 5.0)
        self.assertGreater(metrics["coveragePct"], 15.0)
        self.assertEqual(metrics["peakJumpCm"], 68.0)
        self.assertEqual(len(metrics["nearHull"]), 3)

    def test_renderer_produces_1080x1350_frame(self):
        kpts = [[960.0, 700.0 + i * 5.0, 0.9] for i in range(17)]
        tracks = {
            "fps": 30.0,
            "profile": self.profile,
            "frames": [
                {
                    "frame": 0,
                    "time": 1.2,
                    "players": [
                        {
                            "id": 1,
                            "team": "near",
                            "conf": 0.9,
                            "box": [900.0, 680.0, 1020.0, 900.0],
                            "court": [4.5, 14.0],
                            "trail": [[4.2, 14.2], [4.5, 14.0]],
                            "jumpCm": 32.0,
                            "keypoints": kpts,
                        }
                    ],
                    "metrics": compute_court_metrics([{"team": "near", "court": [4.5, 14.0], "jumpCm": 32.0}]),
                }
            ],
        }
        renderer = VolleyballRenderer(tracks, width=1080, height=1350)
        frame = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        out = renderer.render_frame(frame, 0)
        self.assertEqual(out.shape, (1350, 1080, 3))
        self.assertGreater(float(out.std()), 10.0)


if __name__ == "__main__":
    unittest.main()
