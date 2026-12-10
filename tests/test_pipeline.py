import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from pitch import calibrate, initial_projection, project
from run import at_frame, create_viewer
from tactics import add_tactics, breakdown_index, control_zones, passing_lanes
from track import associate_ball, cropped_size, jersey
from visuals import Presentation, draw_annotations, draw_radar


class PipelineTests(unittest.TestCase):
    def test_footage_layout_fills_square_and_follows_focus(self):
        source = np.empty((120, 240, 3), np.uint8)
        source[:, :120] = (50, 100, 150)
        source[:, 120:] = (150, 100, 50)
        record = {"sourceFrame": 0, "people": [], "ball": None, "projection": None}
        tracks = {"fps": 25, "frames": [record, dict(record, sourceFrame=25)]}
        presentation = Presentation(tracks, square=True, layout="footage", show_control=False,
                                    square_focus=[[0, .25], [1, .75]])
        for index, color in enumerate(((50, 100, 150), (150, 100, 50))):
            frame = presentation.content(source, index)
            self.assertEqual(frame.shape, (1080, 1080, 3))
            self.assertTrue(np.all(frame == color))

    def test_no_control_keeps_broadcast_lanes_and_simplifies_radar(self):
        source = np.zeros((200, 240, 3), np.uint8)
        player = {"id": "1-1", "team": "arsenal", "box": [8, 10, 16, 25],
                  "pitch": [12, 25], "trail": [[6, 25], [12, 25]], "speedKmh": 8}
        clean = {"projection": np.eye(3).tolist(), "people": [player], "ball": None}
        lane = {"start": [18, 22], "end": [50, 45]}
        overlays = dict(clean, lanes=[lane], control=[{"team": "arsenal", "polygon": [[0, 0], [55, 0], [0, 55]]}])
        no_control = draw_annotations(source, overlays, show_control=False)
        np.testing.assert_array_equal(no_control, draw_annotations(source, dict(clean, lanes=[lane]), show_control=False))
        self.assertFalse(np.array_equal(no_control, draw_annotations(source, clean, show_control=False)))
        self.assertFalse(np.array_equal(no_control, draw_annotations(source, overlays)))
        np.testing.assert_array_equal(draw_radar(clean, 200, 120, show_control=False),
                                      draw_radar(overlays, 200, 120, show_control=False))
        self.assertFalse(np.array_equal(draw_radar(clean, 200, 120, show_control=False),
                                        draw_radar(dict(clean, people=[]), 200, 120, show_control=False)))

    def test_profile_crop_bounds_and_render_coordinates(self):
        frame = np.arange(6*8*3, dtype=np.uint8).reshape(6, 8, 3)

        class Capture:
            def get(self, prop):
                return 0

            def read(self):
                return True, frame

        crop = [2, 1, 3, 4]
        self.assertEqual(cropped_size([8, 6], crop), [3, 4])
        np.testing.assert_array_equal(at_frame(Capture(), 0, crop), frame[1:5, 2:5])
        np.testing.assert_array_equal(at_frame(Capture(), 0), frame)
        for invalid in ([-1, 0, 3, 4], [2, 1, 8, 4], [2, 1, 0, 4], [0, 0, 5.5, 4]):
            with self.assertRaisesRegex(ValueError, "Crop"):
                cropped_size([8, 6], invalid)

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

    def test_calibration_rejects_collinear_pitch_anchors(self):
        anchors = [[0, y, 25, y*5] for y in range(0, 50, 10)]
        with self.assertRaisesRegex(ValueError, "non-collinear"):
            initial_projection(anchors, [640, 420], [640, 420])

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

    def test_control_cells_split_at_nearest_player_and_respect_camera_edges(self):
        people = [{"team": "arsenal", "pitch": [15, 15]}, {"team": "madrid", "pitch": [45, 15]}]
        h = np.array([[1, 0, -10], [0, 1, -5], [0, 0, 1]])
        left, right = control_zones(people, h, [50, 30])
        for cell, start, end in [(left, 10, 30), (right, 30, 59)]:
            polygon = np.asarray(cell["polygon"])
            np.testing.assert_allclose(polygon.min(axis=0), [start, 5])
            np.testing.assert_allclose(polygon.max(axis=0), [end, 34])
        self.assertEqual(control_zones(people, -h, [50, 30]), [left, right])

    def test_passing_lane_requires_detected_carrier_and_clear_path(self):
        people = [{"id": "a", "team": "arsenal", "pitch": [10, 10]},
                  {"id": "b", "team": "arsenal", "pitch": [20, 10]},
                  {"id": "c", "team": "madrid", "pitch": [15, 12]}]
        self.assertEqual(passing_lanes(people, {"pitch": [10, 10]})[0]["receiver"], "b")
        self.assertEqual(passing_lanes(people, None), [])
        self.assertEqual(passing_lanes(people, {"pitch": [8, 5]}), [])
        people[-1]["pitch"] = [15, 10]
        self.assertEqual(passing_lanes(people, {"pitch": [10, 10]}), [])

    def test_motion_uses_track_history_without_crossing_cuts(self):
        frames = [{"shot": i//10, "sourceFrame": 100+i, "projection": None, "ball": None,
                   "people": [{"id": "1", "team": "arsenal", "pitch": [i*.4, 0]}]} for i in range(14)]
        add_tactics({"fps": 10, "frames": frames, "sourceSize": [100, 100]})
        self.assertEqual(frames[9]["people"][0]["speedKmh"], 14.4)
        self.assertEqual(frames[10]["people"][0]["trail"], [[4, 0]])
        self.assertIsNone(frames[10]["people"][0]["speedKmh"])
        self.assertEqual(breakdown_index(frames, 10, {"sourceTime": 11.2}), 12)
        with self.assertRaisesRegex(ValueError, "within a selected shot"):
            breakdown_index(frames, 10, {"sourceTime": 15})


if __name__ == "__main__":
    unittest.main()
