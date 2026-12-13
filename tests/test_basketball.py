from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from basketball import (Court, analyze_possession, basketball_frames, basketball_still_score,
                        court_lines, draw_basketball, export_basketball_tracks, handler_at, help_defense,
                        lane_clearance, stabilize_court_teams, team_formations)
from pitch import initial_projection, project
from track import ball_detections


TEAMS = {
    "home": {"color": "#5bffbe", "jerseyHSV": [[[38, 65, 45], [92, 255, 215]]]},
    "away": {"color": "#ffc469", "jerseyHSV": [[[0, 0, 160], [179, 48, 255]]]},
}


def player(team, pitch, center=(30, 80)):
    return dict(team=team, pitch=pitch, center=center, height=50)


class BasketballTests(unittest.TestCase):
    def test_court_projection_and_bounds(self):
        court = Court(TEAMS)
        corners = court_lines()[0][:-1]
        self.assertEqual(corners, [(0, 0), (94, 0), (94, 50), (0, 50)])
        expected = [(120, 90), (600, 100), (710, 450), (30, 420)]
        anchors = [(*court, *pixel) for court, pixel in zip(corners, expected)]
        h, inliers = initial_projection(anchors, (960, 540), (960, 540))
        self.assertEqual(inliers, 4)
        np.testing.assert_allclose(project(h, corners), expected, atol=1e-4)
        self.assertTrue(court.contains((94, 50)))
        self.assertFalse(court.contains((94.1, 50)))

    def test_jersey_leaves_official_unassigned(self):
        court = Court(TEAMS)
        for hsv, expected in (((60, 165, 110), "home"), ((0, 0, 220), "away"), ((0, 0, 115), "unknown")):
            frame = cv2.cvtColor(np.full((100, 60, 3), hsv, np.uint8), cv2.COLOR_HSV2BGR)
            self.assertEqual(court.jersey(frame, (10, 0, 50, 100)), expected)

    def test_spacing_contest_and_lane(self):
        roster = {"h": player("home", [0, 0]), "a": player("home", [10, 0]), "b": player("home", [0, 20]),
                  "x": player("away", [4, 1]), "y": player("away", [12, 2])}
        spacing, contest, lane = analyze_possession(roster, "home", "h")
        self.assertEqual(spacing["area"], 100)
        self.assertEqual(contest, ("h", "x", np.sqrt(17)))
        self.assertEqual(lane, ("h", "b"))
        self.assertEqual(lane_clearance((0, 0), (10, 0), [(20, 0), (3, 0)]), 0)
        self.assertIsNone(analyze_possession(roster, "home", None)[1])

    def test_spacing_ignores_players_outside_broadcast_crop(self):
        points = [(10, 150), (30, 150), (200, 150), (230, 190), (350, 110)]
        observations = [dict(id=str(i), box=[x-3, y-10, x+3, y+1], team="home", pitch=[x/10, y/10])
                        for i, (x, y) in enumerate(points)]
        frames = [dict(sourceFrame=n, shot=0, projection=None, ball=None, people=observations) for n in range(6)]
        tracks = dict(frames=frames, fps=30, sourceSize=[400, 200])
        spacing = next(basketball_frames(tracks, {"possessionTeam": "home"}, Court(TEAMS)))["spacing"]
        self.assertEqual(spacing["count"], 4)
        self.assertEqual(spacing["area"], 104)

    def test_team_formations_stay_on_the_floor_through_one_missing_calibration(self):
        court = Court(TEAMS)
        before = np.array([[10., 0, 190], [0, 10, 250], [0, 0, 1]])
        after = np.array([[10., 0, 210], [0, 10, 250], [0, 0, 1]])
        frames = [dict(sourceFrame=n, shot=0, projection=matrix, ball=None, people=[])
                  for n, matrix in enumerate((before, None, after))]
        feet = [(300, 350), (500, 350), (300, 550), (380, 400), (420, 380)]
        feet += [(x+530, y) for x, y in feet]
        review = dict(size=[1920, 1080],
                      teams={team: [f"{team}-{i}" for i in range(5)] for team in TEAMS},
                      frames=[[0, *feet], [2, *feet]])
        data = list(basketball_frames(dict(frames=frames, fps=30, sourceSize=[1920, 1080]),
                                      dict(playerFeet=review), court))
        self.assertIsNone(data[1]["projection"])
        for frame in data:
            self.assertEqual(set(frame["formations"]), set(TEAMS))
            np.testing.assert_allclose(frame["formations"]["home"][1], feet[:5])
        image = draw_basketball(np.zeros((1080, 1920, 3), np.uint8), data[1], court, "TEST")
        np.testing.assert_allclose(image[440, 322], np.asarray(court.colors["home"])*.16, atol=1)
        np.testing.assert_allclose(image[440, 852], np.asarray(court.colors["away"])*.16, atol=1)
        self.assertGreater(int(image[350, 400].max()), int(image[440, 322].max()))
        self.assertFalse(image[440, 660].any())

    def test_team_formations_exclude_feet_beyond_the_picture(self):
        feet = [(40, 30), (60, 30), (50, 70), (-1, 40), (2, 55)]
        feet += [(x+90, y) for x, y in feet]
        review = dict(size=[200, 100],
                      teams={team: [f"{team}-{i}" for i in range(5)] for team in TEAMS},
                      frames=[[0, *feet]])
        frame = dict(sourceFrame=0, shot=0, projection=np.diag([2., 2., 1.]), ball=None, people=[])
        data = next(basketball_frames(dict(frames=[frame], fps=30, sourceSize=[200, 100]),
                                      dict(playerFeet=review), Court(TEAMS)))
        self.assertNotIn("home-3", data["rings"])
        self.assertIn("home-4", data["rings"])
        hull, endpoints = data["formations"]["home"]
        self.assertEqual(set(map(tuple, hull)), set(feet[:3]))
        np.testing.assert_allclose(endpoints, feet[:3])

    def test_formation_link_reaches_inbounders_ring_beyond_sideline(self):
        court = Court(TEAMS)
        matrix = np.array([[10., 0, 200], [0, 10, 250], [0, 0, 1]])
        feet = [(400, 210), (600, 350), (200, 350)]
        roster = {str(i): player("home", None, center) for i, center in enumerate(feet)}
        hull, endpoints = team_formations(roster, court, matrix)["home"]
        self.assertEqual(hull[:, 1].min(), 250)
        self.assertEqual(endpoints, feet)

    def test_help_defender_is_nearest_other_defender(self):
        roster = {"h": player("home", [1, 1]), "a": player("home", [2, 2]),
                  "primary": player("away", [4, 1]), "help": player("away", [1, 7]),
                  "far": player("away", [1, 12])}
        _, contest, _ = analyze_possession(roster, "home", "h")
        self.assertEqual(help_defense(roster, contest), ("h", "help", 6))
        self.assertIsNone(help_defense(roster, None))
        self.assertIsNone(help_defense({k: roster[k] for k in ("h", "primary")}, contest))

    def test_still_prefers_distinct_foot_positions(self):
        first = player("home", [1, 1])
        crowded = dict(rings={"h": first, "a": player("away", [2, 2])}, help=True, lane=True)
        separate = {**crowded, "rings": {**crowded["rings"], "a": player("away", [2, 2], (60, 80))}}
        self.assertGreater(basketball_still_score(separate), basketball_still_score(crowded))

    def test_jersey_tag_moves_with_its_ring_even_when_other_rings_are_close(self):
        court = Court(TEAMS)
        background = np.zeros((1080, 1920, 3), np.uint8)
        boxes = []
        for center, height, crowded in [((500.4, 400.4), 180, False), ((503.6, 402.6), 270, True)]:
            rings = {"home-13": dict(team="home", center=center, height=height, alpha=1)}
            if crowded:
                rings["away-22"] = dict(team="away", center=(508, 431), height=180, alpha=1)
            data = dict(rings=rings, formations={}, contest=None, help=None, trail=())
            with patch.object(cv2, "rectangle", wraps=cv2.rectangle) as rectangle:
                draw_basketball(background, data, court, "TEST")
            boxes.append(np.asarray(rectangle.call_args_list[0].args[1:3]))
            self.assertEqual(len(rectangle.call_args_list), len(rings)+1)
        np.testing.assert_array_equal(boxes[1]-boxes[0], [[4, 3], [4, 3]])

    def test_screen_ball_is_not_assigned_during_a_high_shot(self):
        roster = {"h": player("home", [10, 10]), "d": player("away", [20, 11], center=(68, 80))}
        self.assertEqual(handler_at(roster, (30, 50), "home"), "h")
        self.assertIsNone(handler_at(roster, (30, 5), "home", "h"))
        self.assertIsNone(handler_at(roster, (69, 50), "home"))

    def test_ball_waypoints_scale_from_profile_source_size(self):
        frames = [
            dict(sourceFrame=n, shot=0, projection=None, people=[], ball={"screen": [4, 5]})
            for n in range(3)
        ]
        tracks = dict(frames=frames, fps=2, sourceSize=[400, 100])
        profile = dict(sourceSize=[800, 400], broadcastBall=[[0, 400, 200], [1, 200, 40]])
        overlays = list(basketball_frames(tracks, profile, Court(TEAMS)))
        self.assertEqual([r["trail"][-1] for r in overlays], [(200, 50), (150, 30), (100, 10)])
        automatic = next(basketball_frames(tracks, {"sourceSize": [800, 400]}, Court(TEAMS)))
        self.assertEqual(automatic["trail"], ([4, 5],))

    def test_basketball_ball_margin_preserves_borderline_airborne_candidate(self):
        court = Court(TEAMS)
        boxes = SimpleNamespace(data=[[955, 71, 963, 79, .8, 32], [955, 52, 963, 60, .9, 32]])
        ground = np.array([[.05, 0, 0], [0, .1, -10], [0, 0, 1]])
        self.assertEqual(ball_detections(boxes, ground, None, court.contains), [])
        self.assertEqual(ball_detections(boxes, ground, None, court.contains, margin=3),
                         [(.8, [959., 75.])])

    def test_shot_arc_grows_with_observed_ball_without_floor_warp(self):
        frames = [dict(sourceFrame=n, shot=0, projection=[[1, 0, n*3], [0, 1, 0], [0, 0, 1]],
                       people=[], ball=None) for n in range(7)]
        profile = dict(shotRelease=.2, shotRim=.4,
                       broadcastBall=[[n/10, 20+n*5, 10+(n-3)**2] for n in range(7)])
        data = list(basketball_frames(dict(frames=frames, fps=10), profile, Court(TEAMS)))
        self.assertIsNone(data[1]["shotArc"])
        self.assertEqual(data[2]["shotArc"]["screen"], [(30, 11)])
        self.assertEqual(data[4]["shotArc"]["screen"], [(30, 11), (35, 10), (40, 11)])
        self.assertFalse(data[5]["shotArc"]["airborne"])
        self.assertLess(data[5]["shotArc"]["alpha"], 1)
        output = json.loads(json.dumps(export_basketball_tracks(data[4]), allow_nan=False))
        self.assertEqual(output["ball"], [40, 11])
        self.assertEqual(output["shotArc"]["screen"][-1], output["ball"])

    def test_shot_arc_does_not_draw_or_export_a_bridge_across_ball_loss(self):
        screens = [(400, 400), (480, 400), None, None, (960, 400), (1040, 400)]
        frames = [dict(sourceFrame=n, shot=0, projection=None, people=[],
                       ball={"screen": point} if point else None) for n, point in enumerate(screens)]
        court = Court(TEAMS)
        arc = list(basketball_frames(dict(frames=frames, fps=10), dict(shotRelease=0, shotRim=.5), court))[-1]
        exported = export_basketball_tracks(arc)
        self.assertEqual(exported["shotArc"]["screen"],
                         [[400, 400], [480, 400], None, [960, 400], [1040, 400]])
        image = draw_basketball(np.zeros((1080, 1920, 3), np.uint8), arc, court, "TEST")
        self.assertTrue(image[400, 440].any())
        self.assertFalse(image[400, 700].any())
        self.assertTrue(image[400, 1000].any())

    def test_sustained_team_change_splits_an_id_switch(self):
        labels = ["unknown"] + ["home"]*20 + ["away"]*20
        frames = [{"people": [{"id": "a", "team": team}]} for team in labels]
        stabilize_court_teams(frames)
        self.assertEqual(frames[0]["people"][0], {"id": "a", "team": "home"})
        self.assertEqual(frames[-1]["people"][0], {"id": "a.1", "team": "away"})

    def test_frame_zero_rings_and_bench_filter(self):
        frames = [dict(sourceFrame=n, shot=0, projection=np.eye(3).tolist(), ball=None, people=[
            {"id": "a", "box": [30, 30, 60, 80], "team": "home", "pitch": [45, 25]},
            {"id": "b", "box": [60, 30, 90, 80], "team": "away", "pitch": None},
            {"id": "c", "box": [90, 30, 120, 80], "team": "unknown", "pitch": [65, 25]},
        ]) for n in range(15)]
        overlays = list(basketball_frames(dict(frames=frames, fps=30), {}, Court(TEAMS)))
        self.assertEqual(set(overlays[0]["rings"]), {"a"})
        self.assertEqual(overlays[0]["rings"]["a"]["alpha"], 1)
        self.assertEqual(overlays[0]["rings"]["a"]["center"], (45, 79))

    def test_reviewed_roster_interpolates_without_detector_or_referee(self):
        home = [f"h{i}" for i in range(5)]
        away = [f"a{i}" for i in range(5)]
        initial = [[10+5*i, 20] for i in range(10)]
        final = [[20+5*i, 20] for i in range(9)] + [[-2, 20]]
        profile = {"possessionTeam": "home", "possessionPlayer": "h0", "shotRelease": .2,
                   "playerFeet": {"size": [100, 50], "teams": {"home": home, "away": away},
                                  "frames": [[0, *initial], [12, *final]]}}
        frames = [dict(sourceFrame=0+n, shot=0, projection=np.diag([2, 2, 1]).tolist(), ball=None,
                       people=[{"id": "official", "team": "away", "pitch": [20, 20]}] if n == 0 else [])
                  for n in range(13)]
        overlays = list(basketball_frames(dict(frames=frames, fps=30, sourceSize=[200, 100]),
                                          profile, Court(TEAMS)))
        for n in (0, 6):
            self.assertEqual(set(overlays[n]["rings"]), set(home+away))
            self.assertEqual(overlays[n]["rings"]["h0"]["alpha"], 1)
        self.assertEqual(overlays[6]["rings"]["h0"]["center"], (30, 40))
        self.assertEqual(export_basketball_tracks(overlays[6])["players"]["h0"]["screen"], [30, 40])
        np.testing.assert_allclose(overlays[6]["rings"]["h0"]["pitch"], [15, 20])
        self.assertNotIn("a4", overlays[-1]["rings"])
        self.assertEqual(overlays[0]["help"][0], "h0")
        self.assertIsNone(overlays[6]["help"])
