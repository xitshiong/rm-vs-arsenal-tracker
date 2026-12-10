from collections import defaultdict
from itertools import groupby

import numpy as np

from tactics import PITCH, clip_polygon


def cover_shadow(origin, defender):
    direction = defender-origin
    distance = np.linalg.norm(direction)
    if distance < .15:
        return None
    axis = direction/distance
    lateral = np.array([-axis[1], axis[0]])
    reach = 8.
    near, far = .6*lateral, (1.+reach*.6/max(1.5, distance))*lateral
    end = defender + reach*axis
    polygon = np.array([defender-near, defender+near, end+far, end-far])
    for normal, limit in (([1, 0], PITCH[1, 0]), ([-1, 0], 0), ([0, 1], PITCH[2, 1]), ([0, -1], 0)):
        polygon = clip_polygon(polygon, normal, limit)
    return polygon if len(polygon) >= 3 else None


def cross(a, b):
    return a[0]*b[1]-a[1]*b[0]


def crosses_segment(start, end, a, b):
    direction, edge = end-start, b-a
    determinant = cross(direction, edge)
    if abs(determinant) < 1e-8:
        return False
    t = cross(a-start, edge)/determinant
    u = cross(a-start, direction)/determinant
    return 0 < t < 1 and 0 <= u <= 1


def lane_clear(start, end, defenders, shadows):
    delta = end-start
    length2 = delta@delta
    if length2 < 16 or length2 > 32**2:
        return False
    for defender in defenders:
        t = np.clip((defender-start)@delta/length2, 0, 1)
        if np.linalg.norm(defender-start-t*delta) <= 1.5:
            return False
    for polygon in shadows:
        edges = list(zip(polygon, np.roll(polygon, -1, axis=0)))
        if (any(crosses_segment(start, end, a, b) for a, b in edges)
                or any(all(sign*cross(b-a, point-a) >= -1e-8 for a, b in edges)
                       for point in (start, end) for sign in (-1, 1))):
            return False
    return True


def pass_packing(ends, defenders, formation, goal_x):
    start, end = np.asarray(ends)
    start_depth, end_depth = abs(start[0]-goal_x), abs(end[0]-goal_x)
    count = sum(end_depth < abs(point[0]-goal_x) < start_depth for point in defenders)
    crossed = [name for name in ("back", "midfield") if formation and
               any(crosses_segment(start, end, a, b) for a, b in zip(formation[name], formation[name][1:]))]
    return dict(players=int(count), lines=crossed, towardGoal=bool(end_depth < start_depth))


def steady_shapes(history, fps, soften):
    minimum, fade = max(2, round(.10*fps)), max(1, round(.18*fps))
    for _, group in groupby(enumerate(history), key=lambda sample: sample[0]-sample[1][0]):
        run = [sample for _, sample in group]
        if len(run) < minimum and run[0][0] != 0:
            continue
        for j, (i, data) in enumerate(run):
            alpha = min(1., (j+1)/fade if run[0][0] else 1., (len(run)-j)/fade)
            if soften:
                a, b = max(0, j-fade//2), min(len(run), j+fade//2+1)
                data = np.mean([v for _, v in run[a:b]], axis=0)
            yield i, data, alpha*alpha*(3-2*alpha)


def add_passing_analysis(frames, fps, team, goal_x):
    cones, lanes = defaultdict(list), defaultdict(list)
    contexts = []
    previous_press = set()
    previous_carrier = None
    last_pass = None
    for i, frame in enumerate(frames):
        info = frame["broadcast"]
        rings = info["rings"]
        opponents = {ident: np.asarray(r["pitch"]) for ident, r in rings.items()
                     if r["team"] == team and r["pitch"] is not None}
        data = info["passingAnalysis"] = dict(shadows=[], lanes=[], packing=None)
        if info["passFrames"] and (last_pass is None or info["passFrames"] != last_pass[0]):
            j, k = info["passFrames"]
            release = frames[j]["broadcast"]
            defenders = [r["pitch"] for r in release["rings"].values() if r["team"] == team and r["pitch"] is not None]
            ends = info["passArc"][0]
            packing = pass_packing(ends, defenders, release.get("formation"), goal_x)
            last_pass = ((j, k), ends, packing)
        if last_pass:
            (j, k), ends, packing = last_pass
            elapsed = (i-j)/fps
            if elapsed < 1.75:
                data["packing"] = dict(packing, ends=ends, alpha=min(1., elapsed/.15, (1.75-elapsed)/.25))

        carrier_id = (info["spotlight"] or {}).get("carrier")
        carrier = rings.get(carrier_id)
        contexts.append(None)
        if carrier_id != previous_carrier:
            previous_press.clear()
            previous_carrier = carrier_id
        if carrier is None or carrier["team"] == team or carrier["pitch"] is None:
            continue
        start = np.asarray(carrier["pitch"])
        trail = info["ballTrail"]
        origin = np.asarray(trail[-1][0]) if trail and trail[-1][1] == 0 else start
        distances = {ident: np.linalg.norm(pos-origin) for ident, pos in opponents.items()}
        press = sorted((distance-(.6 if ident in previous_press else 0.), ident)
                       for ident, distance in distances.items() if distance <= (9.1 if ident in previous_press else 8.5))[:2]
        previous_press = {ident for _, ident in press}
        contexts[-1] = (carrier_id, start, opponents, rings)
        for _, ident in press:
            cones[carrier_id, ident].append((i, (origin, opponents[ident])))
    for history in cones.values():
        for i, (start, end), alpha in steady_shapes(history, fps, soften=True):
            polygon = cover_shadow(start, end)
            if polygon is not None:
                frames[i]["broadcast"]["passingAnalysis"]["shadows"].append((polygon, alpha))
    for i, context in enumerate(contexts):
        if context is None:
            continue
        carrier_id, start, opponents, rings = context
        shadows = [polygon for polygon, _ in frames[i]["broadcast"]["passingAnalysis"]["shadows"]]
        options = []
        for ident, player in rings.items():
            if ident == carrier_id or player["team"] != rings[carrier_id]["team"] or player["pitch"] is None:
                continue
            end = np.asarray(player["pitch"])
            if lane_clear(start, end, opponents.values(), shadows):
                history = lanes[carrier_id, ident]
                retained = bool(history and history[-1][0] == i-1)
                options.append((np.linalg.norm(end-start)-(3 if retained else 0), ident, end))
        for _, ident, end in sorted(options, key=lambda item: item[:2])[:2]:
            lanes[carrier_id, ident].append((i, (start, end)))
    for history in lanes.values():
        for i, segment, alpha in steady_shapes(history, fps, soften=False):
            frames[i]["broadcast"]["passingAnalysis"]["lanes"].append((segment, alpha))
