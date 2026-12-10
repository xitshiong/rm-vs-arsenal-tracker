import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from broadcast_tracks import broadcast_rings
from formation import add_formation, stable_memberships
from passing_analysis import add_passing_analysis, cover_shadow, lane_clear, pass_packing
from pitch import calibrate, initial_projection, project
from run import at_frame, create_viewer, render
from tactics import add_broadcast_tactics, add_tactics, breakdown_index, control_zones, passing_lanes
from track import associate_ball, cropped_size, jersey, process_shot
from visuals import Presentation, draw_annotations, draw_formation, draw_radar


class PipelineTests(unittest.TestCase):
    def test_showcase_retains_raw_confidence_and_tracker_assignment(self):
        from ultralytics.engine.results import Boxes

        frame = np.full((100, 160, 3), (35, 140, 55), dtype=np.uint8)
        frame[:24] = 0
        boxes = Boxes(np.array([[7, 1, 19, 16, .99, 0], [90, 26, 110, 68, .86, 0],
                                [65, 60, 71, 66, .28, 32]], dtype=np.float32), frame.shape[:2])
        raw = []
        model = lambda *args, **kwargs: [type("Result", (), {"boxes": boxes})()]
        records = process_shot(model, [frame], [None], 0, {"arsenal": "red", "madrid": "teal"}, 1280,
                               last_detections=raw)
        track, = records[0]["people"]
        self.assertEqual([d[3] for d in raw], [None, track["id"], None])
        self.assertEqual([d[2] for d in raw], ["person", "person", "ball"])
        self.assertEqual(raw[1][0], [90, 26, 110, 68])
        self.assertAlmostEqual(raw[1][1], .86)

    def test_cover_shadow_blocks_passes_behind_defender(self):
        origin, defender = np.array([10., 30.]), np.array([14., 30.])
        shadow = cover_shadow(origin, defender)
        self.assertEqual(shadow[:, 0].min(), 14.)
        self.assertEqual(shadow[:, 0].max(), 22.)
        self.assertGreater(np.ptp(shadow[2:, 1]), np.ptp(shadow[:2, 1]))
        offset, receiver = np.array([10., 32.]), np.array([22., 31.8])
        self.assertTrue(lane_clear(offset, receiver, [defender], []))
        self.assertFalse(lane_clear(offset, receiver, [defender], [shadow]))
        self.assertFalse(lane_clear(origin, np.array([21., 30.]), [defender], []))
        self.assertTrue(lane_clear(origin, np.array([18., 38.]), [defender], [shadow]))
        clipped = cover_shadow(np.array([95., 64.]), np.array([104., 67.]))
        self.assertTrue(np.all(clipped <= [105., 68.]))

    def test_open_lane_debounces_but_never_displays_a_blocked_lane(self):
        frames = []
        for i in range(10):
            rings = dict(carrier=dict(team="madrid", pitch=[10, 30]),
                         target=dict(team="madrid", pitch=[20, 30]),
                         opponent=dict(team="arsenal", pitch=[16, 36 if i == 2 or i >= 5 else 30]))
            frames.append(dict(broadcast=dict(rings=rings, spotlight=dict(carrier="carrier"),
                                               passFrames=None, ballTrail=[])))
        add_passing_analysis(frames, 30, "arsenal", 105)
        outputs = [frame["broadcast"]["passingAnalysis"] for frame in frames]
        self.assertTrue(all(not output["lanes"] for output in outputs[:5]))
        self.assertTrue(all(output["lanes"] for output in outputs[5:]))
        self.assertLess(outputs[5]["lanes"][0][1], outputs[7]["lanes"][0][1])

    def test_packing_uses_goalward_depth_and_intersects_formation_segments(self):
        ends = [[20, 15], [10, 15]]
        defenders = [[18, 10], [12, 30], [20, 1], [10, 2], [5, 30], [22, 15]]
        formation = {"back": np.array([[12, 12], [12, 19]]),
                     "midfield": np.array([[18, 20], [18, 30]])}
        self.assertEqual(pass_packing(ends, defenders, formation, 0),
                         dict(players=2, lines=["back"], towardGoal=True))
        self.assertEqual(pass_packing(ends, defenders, formation, 105),
                         dict(players=0, lines=["back"], towardGoal=False))
        self.assertEqual(pass_packing(ends[::-1], defenders, formation, 105),
                         dict(players=2, lines=["back"], towardGoal=True))

    def test_defensive_shape_uses_visible_lines_and_highlights_widest_gap_during_pass(self):
        rings = {f"p{i}": dict(team="arsenal", pitch=p) for i, p in enumerate(
            [(10, 40), (10, 16), (10, 25), (16, 17), (16, 28), (16, 41)])}
        rings["attacker"] = dict(team="madrid", pitch=[3, 28])
        frames = [dict(projection=None if i == 14 else np.eye(3).tolist(),
                       broadcast=dict(rings=rings, passArc=([[8, 30], [11, 20]], .5, 1.) if i in (13, 14) else None))
                  for i in range(24)]
        add_formation(frames, 30, "arsenal", 0)
        self.assertNotIn("formation", frames[0]["broadcast"])
        shape = frames[14]["broadcast"]["formation"]
        np.testing.assert_array_equal(shape["back"], [[10, 16], [10, 25], [10, 40]])
        np.testing.assert_array_equal(shape["highlight"], [[10, 25], [10, 40]])
        self.assertAlmostEqual(shape["widthM"], 24)
        self.assertAlmostEqual(shape["gapM"], 6)
        self.assertIsNone(frames[15]["broadcast"]["formation"]["highlight"])
        image = np.zeros((320, 480, 3), dtype=np.uint8)
        glow = np.zeros_like(image)
        projection = np.array([[10., 0, 0], [0, 4., 0], [0, 0, 1.]])
        draw_formation(image, glow, dict(shape, projection=projection, alpha=1.), 1.)
        self.assertGreater(int(image[110, 100, 2]), int(image[110, 130, 2]))
        self.assertTrue(glow[110, 100].any())
        self.assertFalse(image[180, 300].any())

    def test_defensive_shape_ignores_single_frame_depth_reassignment(self):
        initial = dict(a=[95, 10], b=[95, 20], c=[95, 40],
                       d=[89, 12], e=[89, 23], f=[89, 39])
        changed = dict(initial, b=initial["e"], e=initial["b"])
        history = [initial]*5 + [changed] + [initial]*5 + [changed]*5
        shape = list(stable_memberships(history, 105, 4))
        self.assertEqual(shape[4], shape[5])
        self.assertIn("b", shape[13][0])
        self.assertIn("e", shape[14][0])

    def test_broadcast_possession_pass_distance_and_trail(self):
        def player(ident, team, pitch):
            x, y = pitch
            return dict(id=ident, team=team, pitch=pitch, box=[x-2, y-5, x+2, y])

        frames = []
        for n in range(30):
            frames.append(dict(
                shot=0, sourceFrame=n, projection=np.eye(3).tolist(),
                ball=dict(screen=[10+max(0, min(20, (n-7)*2)), 20]),
                people=[player("a", "madrid", [10, 20]), player("b", "madrid", [30, 20]),
                        player("c", "arsenal", [10, 23]), player("d", "arsenal", [30, 28])],
            ))
        tracks = dict(fps=30, frames=frames)
        add_broadcast_tactics(tracks)
        self.assertEqual(frames[7]["broadcast"]["spotlight"],
                         dict(carrier="a", defender="c", distanceM=3.0))
        self.assertIsNone(frames[12]["broadcast"]["spotlight"])
        self.assertIsNotNone(frames[12]["broadcast"]["passArc"])
        self.assertEqual(frames[20]["broadcast"]["spotlight"],
                         dict(carrier="b", defender="d", distanceM=8.0))
        self.assertIsNone(frames[29]["broadcast"]["passArc"])
        trail = frames[15]["broadcast"]["ballTrail"]
        self.assertGreater(trail[0][1], trail[-1][1])
        frames[1]["sourceFrame"] = 3
        with self.assertRaisesRegex(ValueError, "contiguous"):
            add_broadcast_tactics(tracks)

    def test_broadcast_writes_one_frame_per_source_frame_even_with_freeze(self):
        frames = [dict(shot=0, sourceFrame=i, projection=None, ball=None, people=[]) for i in range(5, 8)]
        tracks = dict(fps=30, frames=frames, breakdown=dict(index=1, duration=3))
        source = np.zeros((12, 24, 3), dtype=np.uint8)
        with (patch("run.cv2.VideoCapture") as capture, patch("run.cv2.imwrite", return_value=True) as still,
              patch("run.at_frame", return_value=source) as read, patch("run.encoder") as encoder):
            encoder.return_value = nullcontext(encoder)
            capture.return_value.isOpened.return_value = True
            render(Path("source.mp4"), tracks, Path("outputs"), layout="broadcast")
            self.assertEqual(encoder.call_args.args[1:3], (1920, 1080))
            self.assertEqual(encoder.call_count, 1)
            self.assertEqual(encoder.write.call_count, 3)
            self.assertEqual([call.args[1] for call in read.call_args_list], [7, 5, 6, 7])
            self.assertTrue(still.call_args.args[0].endswith("frame-carrier.png"))

    def test_broadcast_uses_foot_rings_without_boxes_or_player_trails(self):
        player = dict(id="a", team="madrid", box=[230, 120, 255, 220], trail=[[170, 216], [230, 220]])
        player["pitch"] = None
        record = dict(sourceFrame=60, people=[player], projection=None, broadcast={
            "spotlight": None, "ballTrail": [], "passArc": None,
        })
        tracks = dict(fps=30, frames=[record]*61)
        record["broadcast"]["rings"] = broadcast_rings(tracks["frames"], 30)[60]
        source = np.zeros((360, 640, 3), dtype=np.uint8)
        presentation = Presentation(tracks, layout="broadcast")
        opening = presentation.content(source, 0)
        frame = presentation.content(source, 60)
        np.testing.assert_array_equal(opening, frame)
        self.assertTrue(frame[652:669, 700:750].any())
        self.assertFalse(frame[:600].any())
        self.assertFalse(frame[:, :620].any())

    def test_broadcast_rings_bridge_gaps_and_id_switches_and_fade(self):
        frames = []
        for i in range(30):
            people = []
            if i in range(2, 25) and i != 8 and i != 14:
                x = 100+i
                height = 100 + 8*(-1)**i
                people.append(dict(id="first" if i < 14 else "second",
                                   team="arsenal" if i == 5 else "madrid",
                                   pitch=[i, 10], box=[x-8, 200-height, x+8, 200]))
            if i == 10:
                people.append(dict(id="blip", team="arsenal", pitch=None, box=[20, 50, 40, 200]))
            frames.append(dict(people=people))
        rings = broadcast_rings(frames, 30)
        self.assertTrue(all(set(rings[i]) == {"first"} for i in range(2, 25)))
        self.assertTrue(all(rings[i]["first"]["team"] == "madrid" for i in range(2, 25)))
        self.assertLess(rings[2]["first"]["alpha"], rings[5]["first"]["alpha"])
        self.assertLess(rings[24]["first"]["alpha"], rings[21]["first"]["alpha"])
        self.assertLess(abs(rings[12]["first"]["height"]-rings[13]["first"]["height"]), 16)
        self.assertEqual(rings[14]["first"]["pitch"], [14, 10])
        self.assertFalse(rings[25])

    def test_broadcast_spotlight_resists_brief_challengers(self):
        frames = []
        for i in range(30):
            people = []
            for ident, team, x in (("carrier", "madrid", 20), ("teammate", "madrid", 22),
                                   ("defender", "arsenal", 17), ("rival", "arsenal", 25 if i not in (10, 11) else 22)):
                people.append(dict(id=ident, team=team, pitch=[x, 20], box=[x-1, 15, x+1, 20]))
            frames.append(dict(shot=0, sourceFrame=i, projection=np.eye(3).tolist(),
                               people=people, ball={"screen": [22 if i in (10, 11) else 20, 20]}))
        add_broadcast_tactics(dict(fps=30, frames=frames))
        self.assertTrue(all(f["broadcast"]["spotlight"]["carrier"] == "carrier" for f in frames))
        self.assertTrue(all(f["broadcast"]["spotlight"]["defender"] == "defender" for f in frames))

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
