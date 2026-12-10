import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pitch import calibrate, initial_projection, project
from run import create_viewer
from track import associate_ball, jersey


class PipelineTests(unittest.TestCase):
    def test_seeded_calibration_recovers_camera_pan_both_directions(self):
        anchors = [[0, 0, 70, 80], [105, 0, 540, 85], [105, 68, 610, 390],
                   [0, 68, 20, 390], [52.5, 0, 305, 82.5]]
        h, inliers = initial_projection(anchors, [640, 420], [640, 420])
        self.assertEqual(inliers, len(anchors))
        world = np.array([a[:2] for a in anchors])
        np.testing.assert_allclose(project(h, world), [a[2:] for a in anchors], atol=2)
        frame = np.random.default_rng(27).integers(0, 255, (420, 640, 3), dtype=np.uint8)
        before = cv2.warpAffine(frame, np.float32([[1, 0, -6], [0, 1, 3]]), (640, 420))
        after = cv2.warpAffine(frame, np.float32([[1, 0, 7], [0, 1, -4]]), (640, 420))
        first, _, last = calibrate([before, frame, after], 1, h)
        np.testing.assert_allclose(project(first, world), project(h, world) + [-6, 3], atol=.5)
        np.testing.assert_allclose(project(last, world), project(h, world) + [7, -4], atol=.5)

    def test_jersey_classifies_teams_and_cyan_official(self):
        kits = {"arsenal": "red", "madrid": "teal"}
        for hsv, label in [((2, 233, 206), "arsenal"), ((97, 108, 86), "madrid"),
                           ((95, 220, 220), "other"), ((54, 176, 130), "unknown")]:
            image = cv2.cvtColor(np.full((40, 24, 3), hsv, dtype=np.uint8), cv2.COLOR_HSV2BGR)
            self.assertEqual(jersey(image, (0, 0, 24, 40), kits), label)

    def test_ball_association_preserves_missing_frames(self):
        records = [{"candidates": candidates, "projection": np.eye(3).tolist(), "ball": None}
                   for candidates in [[(.4, [8, 9])], [], [(.18, [14, 11]), (.68, [400, 300])]]]
        associate_ball(records)
        self.assertEqual(records[0]["ball"]["pitch"], [8, 9])
        self.assertIsNone(records[1]["ball"])
        self.assertEqual(records[2]["ball"]["screen"], [14, 11])

    def test_viewer_embeds_tracks_without_allowing_script_end_in_metadata(self):
        tracks = {
            "fps": 30, "shots": [{"title": "Shot", "first": 0, "length": 1}], "pitchSize": [105, 68],
            "subtitle": "</script>", "sourceCredit": "Footage", "sourceUrl": "",
            "frames": [{"shot": 0, "projection": np.eye(3).tolist(), "ball": None,
                        "people": [{"id": "01-01", "team": "arsenal", "pitch": [8, 9]}]}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "viewer.html"
            create_viewer(tracks, path)
            payload = path.read_text().split('id="track-data" type="application/json">', 1)[1].split("</script>", 1)[0]
        data = json.loads(payload)
        self.assertEqual(data["subtitle"], "</script>")
        self.assertEqual(data["frames"], [[0, True, [["01-01", "arsenal", 8, 9]], None]])


if __name__ == "__main__":
    unittest.main()
