from collections import Counter, defaultdict
from itertools import combinations

import cv2
import numpy as np

from broadcast_tracks import broadcast_rings
from pitch import arc, project
from tactics import broadcast_ball, broadcast_sequence
from visuals import bgr, broadcast_label, fill_frame, fill_frame_bounds


BROADCAST_SIZE = (1920, 1080)


class Court:
    size = (94, 50)

    def __init__(self, teams):
        if len(teams) != 2:
            raise ValueError("Basketball requires exactly two team profiles.")
        self.colors = {team: bgr(config["color"]) for team, config in teams.items()}
        self.teams = teams
        self.lines = court_lines()

    def contains(self, point, margin=0):
        x, y = point
        return -margin <= x <= self.size[0]+margin and -margin <= y <= self.size[1]+margin

    def jersey(self, frame, bounds):
        x, y, right, bottom = bounds
        w, h = right-x, bottom-y
        left, right = max(0, int(x+.30*w)), int(x+.70*w)
        torso = frame[max(0, int(y+.23*h)):int(y+.52*h), left:right]
        shorts = frame[max(0, int(y+.53*h)):int(y+.72*h), left:right]
        if not torso.size or not shorts.size:
            return "unknown"
        torso = cv2.cvtColor(torso, cv2.COLOR_BGR2HSV)
        shorts = cv2.cvtColor(shorts, cv2.COLOR_BGR2HSV)
        scores = []
        for team, config in self.teams.items():
            score = color_fraction(torso, config["jerseyHSV"])
            if config.get("shortsHSV") and color_fraction(shorts, config["shortsHSV"]) < config.get("shortsMin", .20):
                score = 0
            if config.get("accentHSV"):
                accent = max(color_fraction(torso, config["accentHSV"]), color_fraction(shorts, config["accentHSV"]))
                if accent < config.get("accentMin", .04):
                    score = 0
            scores.append((score, team))
        (second, _), (best, team) = sorted(scores)
        return team if best >= self.teams[team].get("jerseyMin", .35) and best-second >= .12 else "unknown"


def color_fraction(hsv, ranges):
    selected = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in ranges:
        selected |= cv2.inRange(hsv, tuple(lo), tuple(hi))
    return np.mean(selected != 0)


def stabilize_court_teams(frames):
    histories = defaultdict(list)
    for n, frame in enumerate(frames):
        for player in frame["people"]:
            histories[player["id"]].append((n, player))
    for ident, history in histories.items():
        labels = []
        for i, (n, _) in enumerate(history):
            nearby = Counter(p["team"] for k, p in history[max(0, i-8):i+9]
                             if abs(n-k) <= 10 and p["team"] != "unknown")
            ranks = nearby.most_common(2)
            runner_up = ranks[1][1] if len(ranks) > 1 else 0
            labels.append(ranks[0][0] if ranks and ranks[0][1] >= runner_up+2 else None)
        previous = next((team for team in labels if team is not None), "unknown")
        segment = 0
        for (_, player), team in zip(history, labels):
            if team is not None and team != previous:
                previous, segment = team, segment+1
            player["team"] = previous
            player["id"] = f"{ident}.{segment}" if segment else ident


def court_lines():
    lines = [[(0, 0), (94, 0), (94, 50), (0, 50), (0, 0)], [(47, 0), (47, 50)],
             arc(47, 25, 6, 0, 2*np.pi)]
    corner_angle = np.arcsin(22/23.75)
    corner_depth = 5.25 + 23.75*np.cos(corner_angle)
    for transform in (lambda x: x, lambda x: 94-x):
        for coords in (
            [(0, 17), (19, 17), (19, 33), (0, 33)],
            arc(19, 25, 6, 0, 2*np.pi),
            arc(5.25, 25, 4, -np.pi/2, np.pi/2),
            [(0, 3), (corner_depth, 3)],
            arc(5.25, 25, 23.75, -corner_angle, corner_angle),
            [(corner_depth, 47), (0, 47)],
        ):
            lines.append([(transform(x), y) for x, y in coords])
    return lines


def lane_clearance(start, end, defenders):
    start, end = np.asarray(start), np.asarray(end)
    segment = end-start
    length2 = segment @ segment
    if not length2 or not defenders:
        return 0.
    offsets = np.asarray(defenders)-start
    t = np.clip(offsets @ segment/length2, 0, 1)
    return float(np.linalg.norm(offsets-t[:, None]*segment, axis=1).min())


def analyze_possession(roster, offense, handler, *, spacing_bounds=None):
    attack = {key: ring["pitch"] for key, ring in roster.items() if ring["team"] == offense}
    defense = {key: ring["pitch"] for key, ring in roster.items() if ring["team"] != offense}
    visible = list(attack.values())
    if spacing_bounds is not None:
        left, top, width, height = spacing_bounds
        visible = [point for key, point in attack.items() if
                   left <= roster[key]["center"][0] < left+width and top <= roster[key]["center"][1] < top+height]
    hull = cv2.convexHull(np.asarray(visible, np.float32)).reshape(-1, 2) if len(visible) >= 3 else None
    area = cv2.contourArea(hull) if hull is not None else 0
    spacing = dict(hull=hull, area=area, count=len(visible)) if area else None
    contest = lane = None
    if handler in attack and defense:
        start = np.asarray(attack[handler])
        distance, defender = min((float(np.linalg.norm(start-p)), key) for key, p in defense.items())
        contest = (handler, defender, distance)
        candidates = [(lane_clearance(start, p, list(defense.values())), key)
                      for key, p in attack.items() if key != handler and np.linalg.norm(start-p) >= 8]
        clearance, target = max(candidates, default=(0, None))
        if clearance >= 3.5:
            lane = (handler, target)
    return spacing, contest, lane


def handler_at(roster, ball, offense, previous=None):
    if ball is None:
        return None
    candidates = []
    for ident, ring in roster.items():
        if offense is not None and offense != ring["team"]:
            continue
        x, y = ring["center"]
        h = ring["height"]
        bx, by = ball
        if h and -.17 <= (y-by)/h <= 1.16:
            distance = np.hypot((x-bx)/h, .5*((y-by)/h-.50))
            if distance < .49:
                candidates.append((distance - (.10 if ident == previous else 0), ident))
    return min(candidates, default=(0, None))[1]


def help_defense(roster, contest):
    if contest is None:
        return None
    handler, primary, _ = contest
    driver = roster[handler]
    options = [(float(np.linalg.norm(np.subtract(driver["pitch"], ring["pitch"]))), key)
               for key, ring in roster.items() if key != primary and ring["team"] != driver["team"]]
    if options:
        gap, helper = min(options)
        return handler, helper, gap
    return None


def reviewed_rings(frames, source_size, review, court):
    width, height = source_size
    ref_width, ref_height = review["size"]
    teams = review["teams"]
    roster = [(ident, team) for team, players in teams.items() for ident in players]
    if (set(teams) != set(court.teams) or any(len(players) != 5 for players in teams.values())
            or len({ident for ident, _ in roster}) != 10):
        raise ValueError("Reviewed feet require five distinct players per team.")
    samples = review["frames"]
    ns = [row[0] for row in samples]
    if (not ns or ns[0] != 0 or ns[-1] != len(frames)-1
            or any(a >= b for a, b in zip(ns, ns[1:]))):
        raise ValueError("Reviewed feet must cover the shot in increasing frame order.")
    feet = np.asarray([row[1:] for row in samples], dtype=float)
    if feet.shape != (len(ns), len(roster), 2) or not np.isfinite(feet).all():
        raise ValueError("Each reviewed frame needs one finite foot point per player.")
    span = np.arange(len(frames))
    dense = np.stack([np.interp(span, ns, axis) for axis in feet.reshape(len(ns), -1).T],
                     axis=1).reshape(len(frames), len(roster), 2)
    dense[1:-1] = (.20*dense[:-2] + .60*dense[1:-1] + .20*dense[2:])
    for i, frame in enumerate(frames):
        ground = np.linalg.inv(frame["projection"]) if frame["projection"] is not None else None
        rings = {}
        for j, (ident, team) in enumerate(roster):
            x, y = dense[i, j]
            center = x*width/ref_width, y*height/ref_height
            if not (0 <= center[0] < width and 0 <= center[1] < height):
                continue
            pitch = project(ground, [center])[0] if ground is not None else None
            rings[ident] = dict(team=team, center=center, height=(.055+.34*y/ref_height)*height,
                                alpha=1, pitch=pitch if pitch is not None and court.contains(pitch, 2) else None)
        yield rings


def shot_paths(frames, balls, fps, release, rim):
    if rim is None:
        yield from (None for _ in frames)
        return
    if release is None or rim <= release:
        raise ValueError("shotRim must follow shotRelease.")
    observed = []
    fade = .45
    for frame, ball in zip(frames, balls):
        time = frame["sourceFrame"]/fps
        if release <= time <= rim:
            if ball is not None:
                observed.append(tuple(ball))
            elif observed and observed[-1] is not None:
                observed.append(None)
        if not observed or time > rim+fade:
            yield None
            continue
        yield dict(screen=observed.copy(), alpha=1-max(0, time-rim)/fade, airborne=time <= rim)


def export_basketball_tracks(data):
    spacing = data["spacing"]
    arc = data.get("shotArc")
    return dict(
        players={key: dict(team=r["team"], screen=list(r["center"]),
                           court=list(map(float, r["pitch"])) if r["pitch"] is not None else None)
                 for key, r in data["rings"].items()},
        ball=list(data["trail"][-1]) if data["trail"] else None,
        shotArc={**arc, "screen": [list(map(float, point)) if point is not None else None
                                   for point in arc["screen"]]} if arc is not None else None,
        contest=data["contest"], helpGap=data["help"], openLane=data["lane"],
        spacing=dict(area=spacing["area"], count=spacing["count"], hull=spacing["hull"].tolist())
        if spacing is not None else None,
    )


def formation_projection(frames, index):
    matrix = frames[index]["projection"]
    if matrix is not None or not 0 < index < len(frames)-1:
        return matrix
    before, after = (frames[i]["projection"] for i in (index-1, index+1))
    if before is not None and after is not None:
        before, after = np.asarray(before), np.asarray(after)
        return (before/before[2, 2] + after/after[2, 2])*.5
    return None


def team_formations(roster, court, matrix):
    if matrix is None:
        return {}
    matrix = np.asarray(matrix)
    ground = np.linalg.inv(matrix)
    formations = {}
    for team in court.teams:
        feet = [ring["center"] for ring in roster.values() if ring["team"] == team]
        if len(feet) < 2:
            continue
        points = np.clip(project(ground, feet), (0, 0), court.size).astype(np.float32)
        hull = cv2.convexHull(points).reshape(-1, 2)
        formations[team] = (project(matrix, hull), feet)
    return formations


def basketball_frames(tracks, profile, court):
    frames, fps = tracks["frames"], tracks["fps"]
    if not frames or not broadcast_sequence(frames):
        raise ValueError("Basketball requires one contiguous wide-angle shot.")
    if review := profile.get("playerFeet"):
        rings = reviewed_rings(frames, tracks["sourceSize"], review, court)
    else:
        player_frames = [{**frame, "people": [
            p for p in frame["people"] if p["team"] in court.teams and p["pitch"] is not None
        ]} for frame in frames]
        rings = broadcast_rings(player_frames, fps)
    keyframes = profile.get("broadcastBall", ())
    if keyframes and "sourceSize" in profile:
        width, height = tracks["sourceSize"]
        reference_width, reference_height = profile["sourceSize"]
        keyframes = [(t, x*width/reference_width, y*height/reference_height) for t, x, y in keyframes]
    balls = broadcast_ball(frames, keyframes, fps)
    offense = profile.get("possessionTeam")
    if offense is not None and offense not in court.teams:
        raise ValueError("possessionTeam must be a configured team.")
    previous = None
    driver = profile.get("possessionPlayer")
    trail = []
    flight_start = profile.get("shotRelease")
    arcs = shot_paths(frames, balls, fps, flight_start, profile.get("shotRim"))
    source_size = tracks.get("sourceSize")
    spacing_bounds = fill_frame_bounds(*source_size, *BROADCAST_SIZE) if source_size else None
    for i, (frame, ball, roster, arc) in enumerate(zip(frames, balls, rings, arcs)):
        visible = roster
        if spacing_bounds is not None:
            left, top, width, height = spacing_bounds
            visible = {key: ring for key, ring in roster.items()
                       if left <= ring["center"][0] < left+width and top <= ring["center"][1] < top+height}
        formations = team_formations(visible, court, formation_projection(frames, i))
        active = {key: p for key, p in roster.items() if p["pitch"] is not None and p["alpha"] >= .5}
        in_flight = flight_start is not None and frame["sourceFrame"]/fps >= flight_start
        if in_flight:
            previous = None
        elif driver is not None:
            previous = driver if driver in active else None
        else:
            previous = handler_at(active, ball, offense, previous)
        attacking = offense or (active[previous]["team"] if previous is not None else None)
        spacing, contest, lane = analyze_possession(active, attacking, previous, spacing_bounds=spacing_bounds)
        if ball is None:
            trail.clear()
        else:
            trail.append(ball)
            trail = trail[-max(2, round(fps*.20)):]
        yield dict(projection=frame["projection"], rings=roster, spacing=spacing, contest=contest,
                   lane=lane, help=help_defense(active, contest), trail=tuple(trail), attack=attacking,
                   shotArc=arc, formations=formations)


INK = (25, 27, 24)
GOLD = (129, 222, 255)
WHITE = (251, 250, 241)
HELP = (255, 198, 141)


def pixels(points):
    return np.rint(points).astype(np.int32)


def draw_team_formations(shot, formations, court, scale):
    for team, (hull, _) in formations.items():
        if len(hull) >= 3:
            layer = shot.copy()
            cv2.fillConvexPoly(layer, pixels(hull), court.colors[team], cv2.LINE_AA)
            cv2.addWeighted(layer, .16, shot, .84, 0, dst=shot)
    for team, (_, feet) in formations.items():
        layer = shot.copy()
        for start, end in combinations(pixels(feet), 2):
            cv2.line(layer, start, end, court.colors[team], max(1, round(2*scale)), cv2.LINE_AA)
        cv2.addWeighted(layer, .36, shot, .64, 0, dst=shot)


def basketball_still_score(data):
    rings = list(data["rings"].values())
    separation = min(
        (np.hypot(.35*(a["center"][0]-b["center"][0]), a["center"][1]-b["center"][1])
         / max(1, a["height"]+b["height"]) for a, b in combinations(rings, 2)),
        default=0,
    )
    arc = data.get("shotArc")
    return (arc is not None and arc["airborne"], sum(p is not None for p in arc["screen"]) if arc else 0, len(rings),
            data["help"] is not None, data["lane"] is not None, separation)


def draw_jersey_tag(shot, center, number, color, scale):
    face = cv2.FONT_HERSHEY_DUPLEX
    font_scale = max(.34, .42*scale)
    weight = max(1, round(font_scale*2))
    (text_width, text_height), descent = cv2.getTextSize(number, face, font_scale, weight)
    (two_digits, _), _ = cv2.getTextSize("00", face, font_scale, weight)
    pad = round(font_scale*9)
    width = max(text_width, two_digits) + 2*pad
    height = text_height + descent + 2*pad
    x, y = pixels(center)
    left, top = x-width//2, y+round(23*scale)
    cv2.rectangle(shot, (left, top), (left+width, top+height), (24, 32, 29), -1)
    cv2.line(shot, (left, top), (left, top+height), color, weight+1, cv2.LINE_AA)
    cv2.putText(shot, number, (x-text_width//2, top+pad+text_height),
                face, font_scale, (246, 251, 248), weight, cv2.LINE_AA)


def draw_basketball(frame, data, court, title):
    shot = frame.copy()
    height, width = shot.shape[:2]
    scale = height/1080
    rings = data["rings"]
    line_width = max(1, round(2*scale))
    draw_team_formations(shot, data["formations"], court, scale)
    label_scale = max(.42, .57*scale)
    ring_sizes = {key: max(round(10*scale), round(ring["height"]*.15)) for key, ring in rings.items()}
    occupied = []
    for key, ring in rings.items():
        x, y = ring["center"]
        radius = ring_sizes[key]
        occupied.append((x-radius, y-radius*.29, x+radius, y+radius*.29))
        if ring["alpha"] >= .5:
            draw_jersey_tag(shot, ring["center"], key.rsplit("-", 1)[-1], court.colors[ring["team"]], scale)

    def label(anchor, message, color=GOLD, **kwargs):
        broadcast_label(shot, anchor, message, color, scale=label_scale, occupied=occupied, **kwargs)

    if data["contest"]:
        handler, defender, distance = data["contest"]
        start, end = (pixels(rings[key]["center"]) for key in (handler, defender))
        cv2.line(shot, start, end, INK, line_width+2, cv2.LINE_AA)
        cv2.line(shot, start, end, WHITE, line_width, cv2.LINE_AA)
        label((start+end)*.5 + (0, 18*scale), f"CONTEST  {distance:.1f} FT", WHITE, below=True)
    if data["help"]:
        handler, helper, gap = data["help"]
        start, end = (np.asarray(rings[key]["center"]) for key in (helper, handler))
        origin, target = pixels(start+.13*(end-start)), pixels(start+.80*(end-start))
        cv2.arrowedLine(shot, origin, target, INK, line_width+2, cv2.LINE_AA, tipLength=.10)
        cv2.arrowedLine(shot, origin, target, HELP, line_width, cv2.LINE_AA, tipLength=.10)
        label(.75*start+.25*end, f"HELP GAP  {gap:.1f} FT", HELP, below=False)

    for key, ring in rings.items():
        x, y = pixels(ring["center"])
        radius = ring_sizes[key]
        axes = (radius, max(2, round(radius*.29)))
        pad = radius+line_width+4
        x0, x1, y0, y1 = max(x-pad, 0), min(x+pad, width), max(y-pad, 0), min(y+pad, height)
        if x0 >= x1 or y0 >= y1:
            continue
        area = shot[y0:y1, x0:x1]
        layer = area.copy()
        feet = (x-x0, y-y0)
        cv2.ellipse(layer, feet, axes, 0, 0, 360, INK, line_width+3, cv2.LINE_AA)
        cv2.ellipse(layer, feet, axes, 0, 0, 360, court.colors[ring["team"]], line_width, cv2.LINE_AA)
        cv2.addWeighted(layer, ring["alpha"], area, 1-ring["alpha"], 0, dst=area)

    arc = data.get("shotArc")
    segments = []
    if arc:
        path = []
        for point in [*arc["screen"], None]:
            if point is None:
                if len(path) > 1:
                    segments.append(pixels(path))
                path = []
            else:
                path.append(point)
    if segments:
        halo = shot.copy()
        cv2.polylines(halo, segments, False, GOLD, line_width+8, cv2.LINE_AA)
        cv2.addWeighted(halo, .24*arc["alpha"], shot, 1-.24*arc["alpha"], 0, dst=shot)
        core = shot.copy()
        cv2.polylines(core, segments, False, GOLD, line_width+1, cv2.LINE_AA)
        cv2.addWeighted(core, arc["alpha"], shot, 1-arc["alpha"], 0, dst=shot)

    if data["trail"]:
        trail = pixels(data["trail"])
        if len(trail) > 1 and not (arc and arc["airborne"]):
            halo = shot.copy()
            cv2.polylines(halo, [trail], False, GOLD, line_width+5, cv2.LINE_AA)
            cv2.addWeighted(halo, .22, shot, .78, 0, dst=shot)
            cv2.polylines(shot, [trail], False, GOLD, line_width, cv2.LINE_AA)
        radius = max(5, round(11*scale))
        cv2.circle(shot, trail[-1], radius, INK, line_width+2, cv2.LINE_AA)
        cv2.circle(shot, trail[-1], radius, GOLD, line_width, cv2.LINE_AA)
    label((width*.50, height*.038), title, WHITE, below=True)
    if arc and arc["airborne"]:
        label((width*.50, height*.077), "SHOT FLIGHT", GOLD, below=True)
    return fill_frame(shot, *BROADCAST_SIZE)
