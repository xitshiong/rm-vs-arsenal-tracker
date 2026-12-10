from collections import defaultdict
from itertools import groupby

import numpy as np

from broadcast_tracks import broadcast_rings
from pitch import on_pitch, project

PITCH = np.array([[0., 0.], [105., 0.], [105., 68.], [0., 68.]])
SIDES = {"arsenal", "madrid"}


def breakdown_index(frames, fps, breakdown):
    target = round(breakdown["sourceTime"] * fps)
    for index, frame in enumerate(frames):
        if frame["sourceFrame"] == target:
            return index
    raise ValueError("Breakdown sourceTime must be within a selected shot.")


def clip_polygon(points, normal, limit):
    if len(points) < 3:
        return np.empty((0, 2))
    signed = points @ normal - limit
    clipped = []
    for i, point in enumerate(points):
        j = i - 1
        a, b = signed[j], signed[i]
        if (a > 0) != (b > 0):
            clipped.append(points[j] + (point - points[j]) * (a / (a - b)))
        if b <= 0:
            clipped.append(point)
    return np.asarray(clipped).reshape(-1, 2)


def visible_pitch(matrix, size, sites):
    h = np.asarray(matrix)
    w, height = size
    depth = np.column_stack((sites, np.ones(len(sites)))) @ h[2]
    if np.median(depth) < 0:
        h = -h
    points = PITCH
    for row in (-h[2], -h[0], h[0]-(w-1)*h[2], -h[1], h[1]-(height-1)*h[2]):
        points = clip_polygon(points, row[:2], -row[2])
    return points


def control_zones(people, matrix, size):
    roster = [p for p in people if p["pitch"] is not None and p["team"] in SIDES]
    if matrix is None or len({p["team"] for p in roster}) < 2:
        return []
    sites = np.asarray([p["pitch"] for p in roster])
    visible = visible_pitch(matrix, size, sites)
    cells = []
    for i, point in enumerate(sites):
        cell = visible
        for j, rival in enumerate(sites):
            if i == j:
                continue
            normal = rival - point
            if np.linalg.norm(normal) < .03:
                if j < i:
                    cell = np.empty((0, 2))
                    break
                continue
            cell = clip_polygon(cell, normal, np.dot(normal, (point + rival) * .5))
            if len(cell) < 3:
                break
        if len(cell) >= 3:
            cells.append({"team": roster[i]["team"], "polygon": cell.round(2).tolist()})
    return cells


def estimate_speed(samples, fps):
    if len(samples) < 4 or samples[-1][0] - samples[0][0] < .28*fps:
        return None
    slopes = []
    for i, (start, origin) in enumerate(samples):
        for end, destination in samples[i+1:]:
            dt = (end-start)/fps
            if dt >= .16:
                slopes.append((np.asarray(destination)-origin)/dt)
    velocity = np.median(slopes, axis=0)
    speed = float(np.linalg.norm(velocity)*3.6)
    return round(speed, 1) if speed <= 40 else None


def passing_lanes(people, ball):
    if ball is None:
        return []
    roster = [p for p in people if p["team"] in SIDES and p["pitch"] is not None]
    if not roster:
        return []
    ball_point = np.asarray(ball["pitch"])
    carrier = min(roster, key=lambda p: np.linalg.norm(p["pitch"] - ball_point))
    if np.linalg.norm(carrier["pitch"] - ball_point) > 2.8:
        return []
    start = np.asarray(carrier["pitch"])
    opponents = np.asarray([p["pitch"] for p in roster if p["team"] != carrier["team"]]).reshape(-1, 2)
    if not len(opponents):
        return []
    choices = []
    for player in roster:
        if player is carrier or player["team"] != carrier["team"]:
            continue
        end = np.asarray(player["pitch"])
        direction = end-start
        length = np.linalg.norm(direction)
        if not 2.7 <= length <= 24:
            continue
        fraction = np.clip((opponents-start) @ direction/(length*length), .14, .93)
        margin = float(np.linalg.norm(opponents-(start+fraction[:, None]*direction), axis=1).min())
        if margin < .8:
            continue
        choices.append((min(margin, 4) - length * .045, {
            "carrier": carrier["id"], "receiver": player["id"],
            "start": start.tolist(), "end": end.tolist(), "clearanceM": round(margin, 2),
        }))
    choices.sort(key=lambda choice: choice[0], reverse=True)
    return [lane for _, lane in choices[:2]]


def add_tactics(tracks):
    fps = tracks["fps"]
    frames = tracks["frames"]
    histories = defaultdict(list)
    for i, frame in enumerate(frames):
        for player in frame["people"]:
            if player["pitch"] is not None:
                histories[frame["shot"], player["id"]].append((i, player["pitch"]))
    for i, frame in enumerate(frames):
        for player in frame["people"]:
            if player["pitch"] is None:
                continue
            samples = histories[frame["shot"], player["id"]]
            path = [(n, pos) for n, pos in samples if i-round(fps*.8) <= n <= i]
            breaks = [k for k, (a, b) in enumerate(zip(path, path[1:]), 1) if b[0]-a[0] > .16*fps]
            path = path[max(breaks, default=0):]
            player["speedKmh"] = estimate_speed([(n, pos) for n, pos in path if i-n <= .48*fps], fps)
            player["trail"] = [pos for _,pos in path[::-max(1,round(fps/11))][::-1]]
        frame["control"] = control_zones(frame["people"], frame["projection"], tracks["sourceSize"])
        frame["lanes"] = passing_lanes(frame["people"], frame["ball"])


def broadcast_sequence(frames):
    return all(b["sourceFrame"] == a["sourceFrame"] + 1 and a["shot"] == b["shot"]
               for a, b in zip(frames, frames[1:]))


def broadcast_ball(frames, keyframes, fps):
    if not keyframes:
        return [f["ball"]["screen"] if f["ball"] else None for f in frames]
    times, xs, ys = np.asarray(keyframes, dtype=float).T
    if np.any(np.diff(times) <= 0):
        raise ValueError("broadcastBall source times must increase.")
    return [tuple(np.interp(n, times, axis) for axis in (xs, ys))
            if times[0] <= (n := f["sourceFrame"] / fps) <= times[-1] else None for f in frames]


def add_broadcast_tactics(tracks, keyframes=(), possession_team=None):
    fps, frames = tracks["fps"], tracks["frames"]
    if not broadcast_sequence(frames):
        raise ValueError("Broadcast layout requires one contiguous source sequence.")
    screens = broadcast_ball(frames, keyframes, fps)
    rings = broadcast_rings(frames, fps)
    ball_pitch, carriers, rosters = [], [], []
    incumbent = None
    for frame, screen, visible in zip(frames, screens, rings):
        matrix = frame["projection"]
        pos = project(np.linalg.inv(matrix), [screen])[0] if matrix is not None and screen is not None else None
        ball_pitch.append(pos if pos is not None and on_pitch(pos) else None)
        roster = {ident: p for ident, p in visible.items() if p["team"] in SIDES and p["pitch"] is not None}
        rosters.append(roster)
        nearby = {ident: np.linalg.norm(pos-p["pitch"]) for ident, p in roster.items()
                  if possession_team is None or p["team"] == possession_team} if ball_pitch[-1] is not None else {}
        nearest = min(nearby, key=nearby.get, default=None)
        distance = nearby.get(incumbent, np.inf)
        if nearest is None or distance > min(2.6, nearby[nearest]+.55):
            incumbent = nearest if nearest is not None and nearby[nearest] <= 2.1 else None
        carriers.append(incumbent)

    # Require repeated proximity; brief occlusions between observations of the same player are bridged.
    radius = max(1, round(fps * .10))
    stable = []
    for candidate, run in groupby(carriers):
        count = len(list(run))
        stable.extend([candidate if count >= radius else None]*count)
    last = None
    events = []
    for i, ident in enumerate(stable):
        if ident is None:
            continue
        if last is not None:
            j, previous = last
            elapsed = (i-j)/fps
            if ident == previous and elapsed <= .36:
                for k in range(j+1, i):
                    if ident in rosters[k]:
                        stable[k] = ident
            elif ident != previous and .09 <= elapsed <= 1.2:
                start, end = ball_pitch[j], ball_pitch[i]
                length = np.linalg.norm(end-start)
                points = [pos for pos in ball_pitch[j+1:i] if pos is not None]
                if (rosters[j][previous]["team"] == rosters[i][ident]["team"] and length >= 4
                        and points and any(.2 < np.dot(pos-start, end-start)/length**2 < .8 for pos in points)):
                    events.append((j, i, [start.tolist(), end.tolist()]))
        last = i, ident

    distances = defaultdict(list)
    last_carrier = defender = challenger = None
    challenge_frames = 0
    for i, (frame, ident, roster) in enumerate(zip(frames, stable, rosters)):
        spotlight = None
        if ident != last_carrier:
            last_carrier, defender, challenger, challenge_frames = ident, None, None, 0
        if ident in roster:
            carrier = roster[ident]
            spotlight = {"carrier": ident}
            opponents = {other: np.linalg.norm(np.subtract(carrier["pitch"], p["pitch"]))
                         for other, p in roster.items() if p["team"] != carrier["team"]}
            if opponents:
                nearest = min(opponents, key=opponents.get)
                if defender not in opponents:
                    defender, challenger, challenge_frames = nearest, None, 0
                elif opponents[nearest] + .55 < opponents[defender]:
                    challenge_frames = challenge_frames+1 if challenger == nearest else 1
                    challenger = nearest
                    if challenge_frames >= max(2, round(fps*.13)):
                        defender, challenger, challenge_frames = nearest, None, 0
                else:
                    challenger, challenge_frames = None, 0
                samples = distances[ident, defender]
                samples.append((i, opponents[defender]))
                spotlight.update(defender=defender, distanceM=round(float(np.median(
                    [d for n, d in samples if i-n <= radius*2])), 1))

        trail = []
        for k in range(i, max(-1, i-round(fps*.48)), -1):
            if ball_pitch[k] is not None:
                if trail:
                    n, pos = trail[-1]
                    dt = (n-k)/fps
                    if dt > .13 or np.linalg.norm(ball_pitch[k]-pos) > 1.2 + 42*dt:
                        break
                trail.append((k, ball_pitch[k]))
        current = next(((j, k, ends) for j, k, ends in events if j < i < k + .38*fps), None)
        arc = None
        if current:
            j, k, ends = current
            arc = (ends, min(1., (i-j+1)/max(1, k-j)), 1-max(0., (i-k)/(.38*fps)))
        frame["broadcast"] = {"rings": rings[i], "spotlight": spotlight, "ballTrail": [
            (pos.tolist(), (i-n)/(fps*.48)) for n, pos in reversed(trail)
        ], "ballScreen": screens[i] if trail and trail[0][0] == i else None, "passArc": arc,
            "passFrames": current[:2] if current else None}
