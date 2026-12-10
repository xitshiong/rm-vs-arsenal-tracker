from collections import defaultdict

import numpy as np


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
