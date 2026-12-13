import unittest

from var_offside import Camera, frame_image, player_faces, prepare_review


class OffsideReviewTests(unittest.TestCase):
    def setup_review(self, attacker_x=18, ball_x=26, second_x=20, goal_x=0, **kwargs):
        def x(value):
            return 105 - value if goal_x else value

        frame = {
            "sourceFrame": 240,
            "projection": [[10, 0, 0], [0, 10, 0], [0, 0, 1]],
            "people": [
                {"id": "keeper", "team": "unknown", "pitch": [x(2), 32]},
                {"id": "back", "team": "arsenal", "pitch": [x(second_x), 43]},
                {"id": "wing", "team": "arsenal", "pitch": [x(second_x + 5), 52]},
                {"id": "receiver", "team": "madrid", "pitch": [x(attacker_x), 40]},
                {"id": "unprojected", "team": "arsenal", "pitch": None},
            ],
            "ball": {"pitch": [x(ball_x), 44]},
        }
        tracks = {"pitchSize": [105, 68], "fps": 30, "frames": [frame]}
        return prepare_review(tracks, 240, "receiver", "arsenal", goal_x,
                              include_defenders=["keeper"], **kwargs)

    def test_second_last_opponent_in_both_directions(self):
        for goal_x in (0, 105):
            with self.subTest(goal_x=goal_x):
                review = self.setup_review(goal_x=goal_x)
                self.assertEqual(review.time, 8)
                self.assertEqual(review.defender.ident, "back")
                self.assertEqual(review.reference, "Second-last opponent")
                self.assertEqual(review.margin, 2)

    def test_ball_and_halfway_can_override_opponent(self):
        ball_review = self.setup_review(ball_x=16)
        self.assertEqual((ball_review.reference, ball_review.margin), ("Ball", -2))
        equal_review = self.setup_review(attacker_x=20)
        self.assertEqual(equal_review.margin, 0)
        halfway_review = self.setup_review(attacker_x=55, ball_x=60, second_x=62)
        self.assertEqual((halfway_review.reference, halfway_review.margin), ("Halfway line", -2.5))

    def test_profile_waypoint_is_projected_and_explicit_ball_wins(self):
        profile = {"broadcastBall": [[8, 170, 440]]}
        review = self.setup_review(profile=profile)
        self.assertEqual((review.reference, review.margin), ("Ball", -1))
        override = self.setup_review(profile=profile, ball=[26, 44])
        self.assertEqual(override.reference, "Second-last opponent")

    def test_render_orbits_the_same_freeze_frame(self):
        review = self.setup_review()
        point = [(review.attacker.x, review.attacker.y, 0)]
        self.assertNotEqual(Camera(review, 0)(point).tolist(), Camera(review, 1)(point).tolist())
        image = frame_image(review, player_faces(review), 176)
        self.assertEqual(image.size, (1920, 1080))
        self.assertEqual(review.attacker.x, 18)
