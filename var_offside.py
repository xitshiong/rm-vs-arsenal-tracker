import argparse
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pitch import pitch_lines, project
from run import encoder
from tactics import broadcast_ball
from visuals import text, to_bgr


SIZE = (1920, 1080)
FPS = 30
SCENE = (1256, 808)
SCENE_ORIGIN = (64, 196)
SCENE_CENTER = np.array([SCENE[0] * .50, SCENE[1] * .55])
FOCAL_LENGTH = 1110
INK = "#f4f7ff"
MUTED = "#a1b6cf"
CYAN = "#65dfff"
RED = "#ff557c"
GOLD = "#ffdc89"
GREEN = "#7aefb0"
TEAMS = {"madrid": ("Real Madrid", (93, 210, 239)), "arsenal": ("Arsenal", (228, 77, 98))}
STILLS = {20: "01-freeze", 101: "02-lines", 176: "03-verdict"}
PROJECTION_LINES = [np.column_stack((line, np.full(len(line), .02))) for line in pitch_lines()]


@dataclass(frozen=True)
class Player:
    ident: str
    team: str
    x: float
    y: float


@dataclass(frozen=True)
class Review:
    time: float
    goal_x: float
    defending_team: str
    players: tuple[Player, ...]
    attacker: Player
    defender: Player
    ball: tuple[float, float]
    line_x: float
    reference: str
    margin: float


def prepare_review(tracks, source_frame, attacker_id, defending_team, goal_x, *, profile=None,
                   ball=None, include_defenders=()):
    if tracks["pitchSize"] != [105, 68] or goal_x not in (0, 105):
        raise ValueError("Use a 105 x 68 m pitch and a goal x of 0 or 105.")
    candidates = [f for f in tracks["frames"] if f["sourceFrame"] == source_frame
                  and f["projection"] is not None]
    if not candidates:
        raise ValueError("Choose a calibrated source frame in tracks.json.")
    frame = next((f for f in candidates if any(p["id"] == attacker_id and p["pitch"] is not None
                                               for p in f["people"])), None)
    if frame is None:
        raise ValueError("Select a projected attacker from the other team.")
    players = tuple(Player(p["id"], p["team"], *p["pitch"]) for p in frame["people"]
                    if p["pitch"] is not None)
    roster = {p.ident: p for p in players}
    attacker = roster.get(attacker_id)
    if attacker is None or attacker.team in {defending_team, "unknown", "other"}:
        raise ValueError("Select a projected attacker from the other team.")
    if any(ident not in roster or ident == attacker_id for ident in include_defenders):
        raise ValueError("Included defenders must be visible and cannot be the attacker.")
    toward_goal = -1 if goal_x == 0 else 1
    defenders = sorted((p for p in players if p.team == defending_team or p.ident in include_defenders),
                       key=lambda p: toward_goal * p.x, reverse=True)
    if len(defenders) < 2:
        raise ValueError("At least two visible opponents are required, including the keeper if applicable.")
    defender = defenders[1]
    if ball is None and profile and profile.get("broadcastBall"):
        screen, = broadcast_ball([frame], profile["broadcastBall"], tracks["fps"])
        if screen is not None:
            ball = project(np.linalg.inv(frame["projection"]), [screen])[0]
    if ball is None and frame.get("ball"):
        ball = frame["ball"]["pitch"]
    if ball is None or not all(math.isfinite(v) for v in ball) or not (
            0 <= ball[0] <= 105 and 0 <= ball[1] <= 68):
        raise ValueError("Provide a valid ball position at the pass with --ball X Y.")
    line_x, reference = max(((defender.x, "Second-last opponent"), (ball[0], "Ball"),
                             (52.5, "Halfway line")), key=lambda line: toward_goal * line[0])
    margin = toward_goal * (attacker.x - line_x)
    return Review(source_frame / tracks["fps"], goal_x, defending_team, players, attacker, defender,
                  tuple(ball), line_x, reference, margin)


def smooth(value):
    p = min(1, max(0, value))
    return p * p * (3 - 2 * p)


class Camera:
    def __init__(self, review, orbit):
        sign = 1 if review.goal_x == 0 else -1
        target_x = .52 * review.line_x + .30 * review.attacker.x + .18 * review.goal_x
        self.target = np.array([target_x, .45 * review.attacker.y + .55 * review.defender.y, 0])
        angle = math.radians(39 + 48 * orbit)
        elevation = math.radians(41 - 17 * orbit)
        distance = 65 - 14 * orbit
        offset = np.array([sign * math.cos(angle) * math.cos(elevation),
                           sign * math.sin(angle) * math.cos(elevation), math.sin(elevation)])
        self.forward = -offset
        self.right = np.cross(self.forward, (0, 0, 1))
        self.right /= np.linalg.norm(self.right)
        self.up = np.cross(self.right, self.forward)
        subjects = [(p.x + dx, p.y + dy, z) for p in (review.attacker, review.defender)
                    for dx in (-.6, .6) for dy in (-.6, .6) for z in (0, 1.78)]
        subjects.append((*review.ball, .20))
        rel = np.asarray(subjects) - self.target
        horizontal = rel @ self.right
        vertical = rel @ self.up
        # Reserve room for track labels and the scene overlays while fitting the three subjects.
        required_depth = np.maximum.reduce((
            FOCAL_LENGTH * np.abs(horizontal) / (SCENE_CENTER[0] - 96),
            FOCAL_LENGTH * vertical / (SCENE_CENTER[1] - 101),
            -FOCAL_LENGTH * vertical / (SCENE[1] - 55 - SCENE_CENTER[1]),
            np.full(len(rel), 3),
        ))
        distance = max(distance, np.max(required_depth - rel @ self.forward))
        self.eye = self.target + offset * distance

    def __call__(self, points):
        rel = np.asarray(points) - self.eye
        z = np.maximum(rel @ self.forward, 3)
        return SCENE_CENTER + FOCAL_LENGTH * np.column_stack((rel @ self.right, -rel @ self.up)) / z[:, None]


def polygon(points):
    return [tuple(point) for point in points]


def quad(x0, x1, y0, y1, z=0):
    return ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


def line(draw, camera, points, color, width=1):
    draw.line(polygon(camera(points)), fill=color, width=width, joint="curve")


def paint_pitch(draw, camera):
    def field(points, color):
        draw.polygon(polygon(camera(points)), fill=color)

    field(quad(-2, 107, -2, 70, -.55), "#0a2732")
    for x in (-2, 107):
        field([(x, -2, -.55), (x, 70, -.55), (x, 70, 0), (x, -2, 0)], "#15343d")
    for y in (-2, 70):
        field([(-2, y, -.55), (107, y, -.55), (107, y, 0), (-2, y, 0)], "#15343d")
    field(quad(-2, 107, -2, 70), "#193b3e")
    for stripe in range(14):
        field(quad(stripe * 7.5, (stripe + 1) * 7.5, 0, 68),
              "#185448" if stripe % 2 else "#1c5d4e")
    for path in PROJECTION_LINES:
        line(draw, camera, path, "#79af9f", 2)
    for x in (11, 52.5, 94):
        px, py = camera([(x, 34, .02)])[0]
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill="#9ac6ad")
    for x, sign in ((0, -1), (105, 1)):
        back = x + sign * 2.2
        for y in (30.34, 37.66):
            for yy in np.linspace(y, 34, 9, endpoint=False):
                line(draw, camera, [(back, yy, 0), (back, yy, 2.44), (x, yy, 2.44)], "#528989")
            for z in np.linspace(0, 2.44, 6):
                line(draw, camera, [(x, y, z), (back, y, z), (back, 68 - y, z)], "#528989")
            line(draw, camera, [(x, y, 0), (x, y, 2.44), (back, y, 2.44), (back, y, 0)], "#a0c8be", 2)
        line(draw, camera, [(x, 30.34, 2.44), (x, 37.66, 2.44)], INK, 3)


ANGLES = np.linspace(0, math.tau, 8, endpoint=False)
RING = np.column_stack((np.cos(ANGLES), np.sin(ANGLES), np.zeros(len(ANGLES))))


def segment(a, b, widths, color):
    a, b = np.asarray(a), np.asarray(b)
    axis = b - a
    axis /= np.linalg.norm(axis)
    side = np.cross(axis, (1, 0, 0))
    side /= np.linalg.norm(side)
    circle = RING[:, :1] * side + RING[:, 1:2] * np.cross(axis, side)
    rings = [a + widths[0] * circle, b + widths[1] * circle]
    for i in range(len(RING)):
        j = (i + 1) % len(RING)
        yield np.array([rings[0][i], rings[0][j], rings[1][j], rings[1][i]]), color
    yield rings[1], color


def player_mesh(player, review):
    sign = -1 if review.goal_x == 0 else 1
    sign *= 1 if player.team == review.attacker.team else -1
    color = TEAMS.get(player.team, (None, (141, 157, 174)))[1]
    skin = (190, 161, 135)
    dark = (26, 42, 61)
    brightness = 1 if player in (review.attacker, review.defender) else .80

    def limb(a, b, radii, material):
        def position(point):
            u, v, z = point
            return player.x + sign * u, player.y + sign * v, z

        return segment(position(a), position(b), radii, tuple(int(c * brightness) for c in material))

    yield from limb((0, 0, .89), (.08, 0, 1.42), (.19, .245), color)
    yield from limb((.085, 0, 1.42), (.105, 0, 1.54), (.072, .065), skin)
    yield from limb((.112, 0, 1.48), (.14, 0, 1.61), (.075, .118), skin)
    yield from limb((.14, 0, 1.61), (.15, 0, 1.74), (.118, .062), skin)
    for s in (-1, 1):
        knee, ankle = (.29 * s + .07, s * .15, .52), (.42 * s, s * .19, .12)
        elbow, hand = (-.12 * s, s * .34, 1.13), (.13 - .17 * s, s * .37, .99)
        yield from limb((0, s * .11, .94), knee, (.113, .078), dark)
        yield from limb(knee, ankle, (.078, .047), color)
        yield from limb(ankle, (ankle[0] + .17, ankle[1], .055), (.068, .053), (224, 237, 242))
        yield from limb((.07, s * .19, 1.39), elbow, (.09, .070), color)
        yield from limb(elbow, hand, (.059, .045), skin)


def player_faces(review):
    faces = []
    light = np.array([-.45, .36, .81])
    for player in review.players:
        for points, color in player_mesh(player, review):
            normal = np.cross(points[1] - points[0], points[2] - points[0])
            shade = .73 + .27 * max(0, normal @ light / np.linalg.norm(normal))
            faces.append((points, tuple(round(c * shade) for c in color)))
    return faces


def paint_players(draw, camera, faces, review):
    for player in review.players:
        origin = np.array([player.x, player.y, .035])
        ellipse = origin + RING * (.58, .34, 0)
        mark = CYAN if player == review.defender else RED if player == review.attacker else None
        draw.polygon(polygon(camera(ellipse)), fill="#143b39", outline=mark, width=2)
    centers = np.array([points.mean(axis=0) for points, _ in faces])
    depth = (centers - camera.eye) @ camera.forward
    for i in np.argsort(-depth):
        points, color = faces[i]
        draw.polygon(polygon(camera(points)), fill=color)
    bx, by = camera([(*review.ball, .20)])[0]
    draw.ellipse((bx - 6, by - 6, bx + 6, by + 6), fill=GOLD, outline="#463a2b", width=2)


def paint_planes(scene, camera, review, opacity):
    layer = Image.new("RGBA", SCENE)
    draw = ImageDraw.Draw(layer)
    planes = [(review.defender.x, (101, 223, 255)), (review.attacker.x, (255, 85, 124))]
    if review.line_x != review.defender.x:
        planes.insert(0, (review.line_x, (255, 220, 137)))
    for x, color in sorted(planes, key=lambda item: item[0] * camera.forward[0], reverse=True):
        top = 2.35
        rgba = (*color, round(60 * opacity))
        draw.polygon(polygon(camera([(x, 0, 0), (x, 68, 0), (x, 68, top), (x, 0, top)])), fill=rgba)
        line(draw, camera, [(x, 0, top), (x, 68, top)], (*color, round(160 * opacity)), 2)
        line(draw, camera, [(x, 0, 0), (x, 68, 0)], (*color, round(255 * opacity)), 4)
    scene.paste(layer, (0, 0), layer)


def badge(draw, loc, label, color, *, width):
    x, y = loc
    draw.rounded_rectangle((x, y, x + width, y + 38), 7, fill="#172b42", outline="#304661")
    draw.ellipse((x + 14, y + 15, x + 22, y + 23), fill=color)
    text(draw, (x + 32, y + 20), label, 16, color, "mono", "lm")


def frame_image(review, faces, number):
    time = number / FPS
    stage = 0 if time < 1.2 else 1 if time < 4.55 else 2
    orbit = smooth((time - 1.05) / 3.45)
    scene = Image.new("RGB", SCENE, "#0b1928")
    draw = ImageDraw.Draw(scene)
    for y in range(0, SCENE[1], 24):
        draw.line((0, y, SCENE[0], y), fill="#112136")
    for x in range(0, SCENE[0], 24):
        draw.line((x, 0, x, SCENE[1]), fill="#112136")
    camera = Camera(review, orbit)
    paint_pitch(draw, camera)
    if stage:
        paint_planes(scene, camera, review, smooth((time - 1.16) / .45))
    paint_players(draw, camera, faces, review)
    for i, (player, color) in enumerate(((review.attacker, RED), (review.defender, CYAN))):
        px, py = camera([(player.x, player.y, 1.78)])[0]
        if 95 < px < SCENE[0] - 95 and 100 < py < SCENE[1] - 54:
            ty = py - (48 if i == 0 else 28)
            draw.line([(px, py), (px, ty)], fill=color, width=2)
            draw.rounded_rectangle((px - 29, ty - 19, px + 29, ty + 4), 5, fill="#102030", outline=color)
            text(draw, (px, ty - 7), player.ident, 13, color, "mono", "mm")

    badge(draw, (22, 23), "FREEZE FRAME", CYAN, width=174)
    direction = "→" if (review.goal_x - 52.5) * camera.right[0] > 0 else "←"
    text(draw, (SCENE[0] - 26, 44), f"ATTACK DIRECTION  {direction}", 17, INK, "mono", "rm")
    text(draw, (25, SCENE[1] - 26), f"VIEW {round(39 + 48 * orbit):02d}°   /   PITCH PROJECTION",
         15, INK, "mono", "lb")

    image = Image.new("RGB", SIZE, "#080f1a")
    draw = ImageDraw.Draw(image)
    text(draw, (65, 49), "M A T C H   R E P L A Y   /   0 1", 20, CYAN, "mono")
    text(draw, (60, 87), "OFFSIDE REVIEW", 76, INK, "bold")
    teams = [TEAMS.get(team, (team.title(), None))[0] for team in (review.attacker.team, review.defending_team)]
    text(draw, (1856, 99), f"{teams[0]}  /  {teams[1]}", 30, INK, "bold", "rt")
    text(draw, (1856, 146), "3D RECONSTRUCTION", 18, MUTED, "mono", "rt")
    image.paste(scene, SCENE_ORIGIN)
    draw.rectangle((*SCENE_ORIGIN, 1320, 1004), outline="#253a53", width=2)
    paint_panel(draw, review, stage)
    text(draw, (64, 1034), "ESTIMATED FOOT POSITIONS  /  VISIBLE TRACKS ONLY", 16, MUTED, "mono")
    text(draw, (1856, 1034), "NOT AN OFFICIAL VAR DECISION", 16, MUTED, "mono", "rt")
    return image


def paint_panel(draw, review, stage):
    x, end = 1350, 1856
    draw.rounded_rectangle((x, 196, end, 1004), 18, fill="#111e30", outline="#253a53", width=2)
    left = x + 32
    text(draw, (left, 230), "POSITION CHECK", 20, CYAN, "mono")
    text(draw, (left, 270), f"{review.time:05.2f}s", 58, INK, "bold")
    text(draw, (left, 342), "SELECTED PASS MOMENT", 16, MUTED, "mono")
    draw.line((left, 389, end - 32, 389), fill="#304661", width=2)
    for i, (label, value, color) in enumerate((
        ("ATTACKER", f"Track {review.attacker.ident}", RED),
        ("SECOND-LAST OPPONENT", f"Track {review.defender.ident}", CYAN),
        ("ACTIVE REFERENCE", review.reference, GOLD if review.line_x != review.defender.x else CYAN),
    )):
        y = 430 + i * 83
        draw.rounded_rectangle((left, y, left + 4, y + 45), 2, fill=color)
        text(draw, (left + 16, y), label, 15, color, "mono")
        text(draw, (left + 16, y + 25), value, 23, INK, "bold")

    card = (left, 694, end - 32, 877)
    color = RED if review.margin > 0 else GREEN
    draw.rounded_rectangle(card, 10, fill="#172940", outline=color if stage == 2 else "#304661", width=2)
    text(draw, (left + 20, 715), "ESTIMATED POSITION", 16, MUTED, "mono")
    if stage < 2:
        label = "FRAME LOCKED" if stage == 0 else "ALIGNING LINES"
        text(draw, (left + 18, 755), label, 35, INK, "bold")
        text(draw, (left + 20, 820), "Hold pitch coordinates fixed", 21, MUTED)
    else:
        label = "OFFSIDE POSITION" if review.margin > 0 else "NOT IN OFFSIDE POSITION"
        text(draw, (left + 18, 755), label, 31 if review.margin > 0 else 25, color, "bold")
        distance = abs(review.margin)
        relation = "beyond" if review.margin > 0 else "behind" if review.margin < 0 else ""
        delta = f"≈ {distance:.1f} m {relation} the line" if relation else "Level with the reference line"
        text(draw, (left + 20, 820), delta, 21, INK)
    for i, label in enumerate(("FREEZE", "ALIGN", "REVIEW")):
        px = left + i * 151
        color = CYAN if stage == i else MUTED
        draw.line((px, 930, px + 137, 930), fill=color if stage >= i else "#304661", width=3)
        text(draw, (px, 946), f"0{i + 1}  {label}", 16, color, "mono")


def render(review, output):
    output.mkdir(parents=True, exist_ok=True)
    master = output / "var-offside-1080p.mp4"
    mobile = output / "var-offside-imessage.mp4"
    faces = player_faces(review)
    stills = {}
    with encoder(master, *SIZE, FPS) as stream:
        previous_key = previous_frame = None
        for number in range(210):
            key = min(137, number) if number >= 34 else 0
            if key != previous_key:
                image = frame_image(review, faces, number)
                previous_frame = to_bgr(image).tobytes()
                previous_key = key
            if number in STILLS:
                stills[STILLS[number]] = image.copy()
            stream.write(previous_frame)
    partial = mobile.with_suffix(".partial.mp4")
    try:
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(master),
            "-an", "-vf", "scale=1280:720", "-c:v", "libx264", "-profile:v", "main", "-level", "3.1",
            "-threads", "3", "-crf", "22", "-maxrate", "5M", "-bufsize", "5M", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(partial),
        ], check=True)
        if partial.stat().st_size >= 10_000_000:
            raise RuntimeError("iMessage export exceeds the 10 MB limit.")
        partial.replace(mobile)
    finally:
        partial.unlink(missing_ok=True)
    for name, image in stills.items():
        image.save(output / f"var-offside-{name}.png")


def main():
    parser = argparse.ArgumentParser(description="Render a 3D offside-position replay from a selected pass frame.")
    parser.add_argument("--tracks", required=True, type=Path)
    parser.add_argument("--source-frame", required=True, type=int, help="Zero-based frame index in the original clip.")
    parser.add_argument("--attacker", required=True, help="Receiving player's track ID at the selected frame.")
    parser.add_argument("--defending-team", required=True, help="Team key in tracks.json, e.g. arsenal.")
    parser.add_argument("--goal-x", required=True, type=int, choices=(0, 105), help="Attacked goal's x coordinate.")
    parser.add_argument("--include-defender", action="append", default=[], metavar="TRACK_ID",
                        help="Include an opponent not carrying the defending team tag, e.g. the keeper.")
    parser.add_argument("--profile", type=Path, help="Use existing broadcastBall waypoints when supplied.")
    parser.add_argument("--ball", type=float, nargs=2, metavar=("X", "Y"),
                        help="Override the ball's projected coordinates, in pitch metres.")
    parser.add_argument("--out", type=Path, default=Path("outputs/var"))
    args = parser.parse_args()
    try:
        review = prepare_review(
            json.loads(args.tracks.read_text()), args.source_frame, args.attacker, args.defending_team,
            args.goal_x, profile=json.loads(args.profile.read_text()) if args.profile else None,
            ball=args.ball, include_defenders=args.include_defender,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    render(review, args.out)
    print(f"Wrote 1080p master, iMessage MP4, and stills to {args.out.resolve()}", flush=True)


if __name__ == "__main__":
    main()
