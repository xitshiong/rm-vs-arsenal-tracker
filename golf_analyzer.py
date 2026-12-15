import argparse
import json
import math
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PHASES = ("Address", "Backswing", "Top", "Downswing", "Impact", "Follow-through", "Finish")
JOINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32)
BONES = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24),
         (23, 24), (23, 25), (25, 27), (27, 31), (24, 26), (26, 28), (28, 32))
SIZE = (1080, 1920)
BG, CARD, PAPER = "#f6f5f1", "#efede8", "#ffffff"
INK, MUTED, RULE = "#20332e", "#596962", "#d8dcd4"
CLUB, TEAL, GOLD = "#c85a32", "#337b71", "#a98038"


def sampled_frames(clip, fps, first=0, stop=None):
    capture = cv2.VideoCapture(str(clip))
    try:
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError(f"Cannot read video or frame rate: {clip}")
        source_index = -1
        frame = None
        if first:
            source_index = round(first * source_fps / fps) - 1
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, source_index + 1):
                raise ValueError(f"Cannot seek to the swing in {clip}")
        index = first
        while stop is None or index < stop:
            target = round(index * source_fps / fps)
            while source_index < target:
                ok, frame = capture.read()
                if not ok:
                    if stop is not None:
                        raise ValueError(f"Video ended before cached frame {index}: {clip}")
                    return
                source_index += 1
            yield frame
            index += 1
    finally:
        capture.release()


def smooth(values, radius):
    values = np.asarray(values, dtype=float)
    if not len(values) or radius <= 0:
        return values.copy()
    kernel = np.r_[np.arange(1, radius + 2), np.arange(radius, 0, -1)]
    padded = np.pad(values, [(radius, radius)] + [(0, 0)] * (values.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda x: np.convolve(x, kernel / kernel.sum(), "valid"), 0, padded)


def pose_sequence(clip, fps):
    import mediapipe as mp

    poses = []
    size = None
    with mp.solutions.pose.Pose(model_complexity=1) as model:
        for frame in sampled_frames(clip, fps):
            size = frame.shape[1::-1]
            scale = min(1, 960 / max(size))
            sample = cv2.resize(frame, tuple(round(x * scale) for x in size), interpolation=cv2.INTER_AREA)
            landmarks = model.process(cv2.cvtColor(sample, cv2.COLOR_BGR2RGB)).pose_landmarks
            poses.append([(p.x * size[0], p.y * size[1], p.visibility) for p in landmarks.landmark]
                         if landmarks else [(np.nan, np.nan, 0)] * 33)
    if len(poses) < fps or not np.any(np.isfinite(np.asarray(poses)[..., 0])):
        raise ValueError("No usable golfer pose sequence; use a full-body shot at least one second long.")
    joints = np.asarray(poses)
    axis = np.arange(len(joints))
    for joint in range(33):
        valid = np.isfinite(joints[:, joint, 0]) & (joints[:, joint, 2] >= .25)
        if not valid.any():
            valid = np.isfinite(joints[:, joint, 0])
        for coord in range(2):
            joints[:, joint, coord] = np.interp(axis, axis[valid], joints[valid, joint, coord])
    joints[..., :2] = smooth(joints[..., :2], max(1, round(.065 * fps)))
    return joints, size


def midpoint(points, a, b):
    return (points[..., a, :2] + points[..., b, :2]) / 2


def grip_point(points):
    return midpoint(points, 15, 16)


def body_geometry(points):
    head = np.mean(points[..., 7:9, :2], axis=-2)
    feet = midpoint(points, 29, 30)
    hips = midpoint(points, 23, 24)
    shoulders = midpoint(points, 11, 12)
    return head, feet, hips, shoulders


def detect_phases(points, fps, clubs=None):
    if len(points) < fps:
        raise ValueError("Not enough frames to detect a swing.")
    head, feet, hips, _ = body_geometry(points)
    height = np.maximum(feet[:, 1] - head[:, 1], 1)
    grip = grip_point(points)
    relative = (grip - hips) / height[:, None]
    baseline = np.median(relative[:max(3, round(.35 * fps))], axis=0)
    excursion = np.linalg.norm(relative - baseline, axis=1)
    lift = baseline[1] - relative[:, 1]
    candidates = np.arange(max(3, round(.25 * fps)), len(points) - max(5, round(.45 * fps)))
    score = lift + .35 * excursion
    return_low = np.minimum.accumulate(excursion[::-1])[::-1]
    candidates = candidates[(return_low[candidates] < .38) & (lift[candidates] > .22)]
    if not len(candidates):
        raise ValueError("Could not find a complete backswing and return toward address.")
    peaks = candidates[(score[candidates] >= score[candidates - 1]) &
                       (score[candidates] >= score[candidates + 1])]
    top = int(max(peaks if len(peaks) else candidates, key=lambda i: score[i]))
    quiet = np.flatnonzero(excursion[:top] < max(.065, .13 * excursion[top]))
    takeaway = min(top - 1, int(quiet[-1]) + 1) if len(quiet) else 1
    end_down = min(len(points) - 3, top + max(4, round(1.3 * fps)))
    descent = np.arange(top + 2, end_down + 1)
    impact_score = excursion[descent].copy()
    if clubs is not None:
        coords, tracked = clubs
        reference = coords[max(0, takeaway - round(.25 * fps)):takeaway]
        address_mask = tracked[max(0, takeaway - round(.25 * fps)):takeaway]
        if address_mask.any():
            ground = np.median(reference[address_mask], axis=0)
            distance = np.linalg.norm(coords[descent] - ground, axis=1) / height[descent]
            impact_score += np.where(tracked[descent], .22 * np.minimum(distance, 1.2), .12)
    impact = int(descent[np.argmin(impact_score)])
    speed = smooth(np.linalg.norm(np.diff(relative, axis=0, prepend=relative[:1]), axis=1) * fps,
                   max(1, round(.08 * fps)))
    after = min(len(points) - 1, impact + max(2, round(.24 * fps)))
    hold = max(2, round(.2 * fps))
    finish = next((i for i in range(after, len(points) - hold + 1)
                   if np.max(speed[i:i + hold]) < .40 and lift[i] > .18), None)
    if finish is None:
        end = min(len(points), impact + max(3, round(1.5 * fps)))
        finish = int(after + np.argmin(speed[after:end])) if end > after else after
    return {"Address": 0, "Backswing": takeaway, "Top": top, "Downswing": top + 1,
            "Impact": impact, "Follow-through": impact + 1, "Finish": finish}


def shaft_candidates(frame, grip, scale):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0).astype(np.float32)
    angles = np.linspace(-np.pi, np.pi, 240, endpoint=False)
    rays = np.column_stack((np.cos(angles), np.sin(angles))).astype(np.float32)
    normals = rays[:, ::-1] * (-1, 1)
    radii = np.linspace(.09, 1.09, 68, dtype=np.float32) * scale
    base = grip + rays[:, None] * radii[None, :, None]

    def sample(offset):
        xy = (base + normals[:, None] * offset).astype(np.float32)
        return cv2.remap(gray, xy[..., 0], xy[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    offset = max(1.4, scale * .012)
    lengths = np.arange(23, 64, 2)
    coordinates, shaft, scores = [], [], []
    for shift in scale * np.array([-.082, -.055, -.028, 0, .028, .055, .082]):
        center = sample(shift)
        left, right = sample(shift-offset), sample(shift+offset)
        polarity = (left + right) * .5 - center
        evidence = np.maximum(np.abs(polarity) - .56 * np.abs(left - right), 0)
        wide = (sample(shift-3*offset) + sample(shift+3*offset)) * .5
        blob = np.abs(center - wide)
        for end in lengths:
            line = polarity[:, 5:end-2]
            contrast = evidence[:, 5:end-2]
            consistency = np.abs(line.mean(axis=1)) / (np.abs(line).mean(axis=1) + 1)
            coverage = (contrast > 2.4).mean(axis=1)
            core = np.minimum(contrast, 30).mean(axis=1) * (0.45 + .55 * consistency)
            endpoint = np.minimum(blob[:, end-2:end+2], 42).mean(axis=1)
            continuation = np.minimum(blob[:, end+2:end+5], 42).mean(axis=1)
            shaft.append(core * (.55 + .45 * coverage) + .33 * np.maximum(endpoint-continuation, 0)
                         - 10 * abs(shift) / scale)
            scores.append(coverage)
        coordinates.append(base[:, lengths, :] + normals[:, None] * shift)
    coords = np.concatenate(coordinates, axis=1)
    valid = ((coords[..., 0] >= 2) & (coords[..., 0] < frame.shape[1] - 2) &
             (coords[..., 1] >= 2) & (coords[..., 1] < frame.shape[0] - 2))
    return coords, np.where(valid, np.asarray(shaft).T, -np.inf), np.asarray(scores).T


def track_club(clip, points, start, fps, markers):
    grips = grip_point(points)
    head, feet, _, _ = body_geometry(points)
    height = smooth(np.maximum(feet[:, 1] - head[:, 1], 25), max(1, round(.15 * fps)))
    coords = np.full_like(grips, np.nan)
    tracked = np.zeros(len(points), dtype=bool)
    confidence = np.zeros(len(points))
    last_vector = None
    address_length = None
    ground = None
    for i, frame in enumerate(sampled_frames(clip, fps, start, start + len(points))):
        ratio = min(1, 1280 / frame.shape[1])
        work = cv2.resize(frame, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        grip, scale = grips[i] * ratio, height[i] * ratio
        ends, score, coverage = shaft_candidates(work, grip, scale)
        vectors = (ends - grip) / scale
        lengths = np.linalg.norm(vectors, axis=-1)
        ranked = score.copy()
        if address_length is not None:
            ranked -= 8 * np.maximum(lengths - address_length - .08, 0)
            ranked -= 3 * np.abs(lengths - address_length)
        if i < markers["Backswing"] - round(.14 * fps):
            ranked -= 20 * np.maximum(0, grip[1] + .35 * scale - ends[..., 1]) / scale
        if ground is not None and abs(i - markers["Impact"]) <= 2:
            anchor, anchor_grip, anchor_height = ground
            reference = anchor_grip + (anchor - anchor_grip) * (height[i] / anchor_height)
            reference += (feet[i] - feet[0]) * .65
            ranked -= 16 * np.linalg.norm((ends - reference * ratio) / scale, axis=-1)
        if last_vector is not None:
            delta = np.linalg.norm(vectors - last_vector, axis=-1)
            ranked -= (2.8 if markers["Backswing"] <= i < markers["Finish"] else 6.0) * delta
        a, b = np.unravel_index(np.argmax(ranked), ranked.shape)
        other = np.minimum((np.arange(len(ends)) - a) % len(ends),
                           (a - np.arange(len(ends))) % len(ends)) > 8
        separation = ranked[a, b] - ranked[other].max() if np.isfinite(ranked[a, b]) else 0
        raw = score[a, b]
        confidence[i] = np.clip(.055 * max(0, raw) + .13 * separation + .18 * coverage[a, b], 0, 1)
        speed = np.linalg.norm(grips[i] - grips[max(0, i-1)]) * fps / height[i]
        if (raw >= (8.5 if speed > 2.5 else 6.1) and coverage[a, b] >= .37
                and separation >= .45 and confidence[i] >= .54
                and max(points[i, 15, 2], points[i, 16, 2]) >= .38):
            tracked[i] = True
            coords[i] = ends[a, b] / ratio
            last_vector = vectors[a, b]
            if i < markers["Backswing"]:
                length = lengths[a, b]
                address_length = length if address_length is None else .85 * address_length + .15 * length
                if ground is None:
                    ground = (coords[i].copy(), grips[i].copy(), height[i])
    observed = np.flatnonzero(tracked)
    for previous, i, following in zip(observed, observed[1:], observed[2:]):
        if following - previous > max(3, round(.20 * fps)):
            continue
        before, now, after = (coords[j] - grips[j] for j in (previous, i, following))
        angle = np.unwrap(np.arctan2([before[1], after[1], now[1]], [before[0], after[0], now[0]]))
        if abs(angle[1] - angle[0]) < .65 and abs(angle[2] - (angle[0]+angle[1])/2) > 1.05:
            tracked[i] = False
    impact = markers["Impact"]
    constraints = tracked.copy()
    if ground is not None and not tracked[impact]:
        anchor, anchor_grip, anchor_height = ground
        coords[impact] = (anchor_grip + (anchor - anchor_grip) * (height[impact] / anchor_height)
                          + (feet[impact] - feet[0]) * .65)
        constraints[impact] = True
    valid = np.flatnonzero(constraints)
    if not tracked.any():
        raise ValueError("No usable shaft detections; use a well-lit shot with a visible club.")
    missing = np.flatnonzero(~constraints)
    angles = np.unwrap(np.arctan2(*(coords[valid] - grips[valid])[:, ::-1].T))
    radii = np.linalg.norm(coords[valid] - grips[valid], axis=1) / height[valid]
    angle = np.interp(missing, valid, angles)
    radius = np.interp(missing, valid, radii) * height[missing]
    coords[missing] = grips[missing] + np.column_stack((np.cos(angle), np.sin(angle))) * radius[:, None]
    return coords, tracked, confidence


def frame_metrics(points, club, markers, golfer_height):
    head, feet, hips, shoulders = body_geometry(points)
    spine = shoulders - hips
    lean = np.degrees(np.arctan2(np.abs(spine[:, 0]), -spine[:, 1]))
    address = slice(0, max(1, markers["Backswing"]))
    head_above_feet = feet[:, 1] - head[:, 1]
    baseline = float(np.median(head_above_feet[address]))
    head_delta = (head_above_feet - baseline) * golfer_height / max(baseline, 1)
    arc = float(np.linalg.norm(np.diff(club[:markers["Top"] + 1], axis=0), axis=1).sum())
    gap = np.linalg.norm(club - club[markers["Impact"]], axis=1) * 100 / max(arc, 1)
    return [{"preImpactGapPct": round(float(g), 1) if i <= markers["Impact"] else None,
             "torsoLeanDeg": round(float(t), 1), "headHeightCm": round(float(h), 1)}
            for i, (g, t, h) in enumerate(zip(gap, lean, head_delta))]


def analyze(clip, fps, golfer_height, bounds):
    poses, size = pose_sequence(clip, fps)
    first, last = bounds
    initial = detect_phases(poses[first:last], fps)
    offset = max(first, first + initial["Backswing"] - round(fps))
    stop = min(last or len(poses), first + initial["Finish"] + round(fps) + 1)
    points = poses[offset:stop]
    markers = {label: (0 if label == "Address" else index + first - offset)
               for label, index in initial.items()}
    coords, tracked, confidence = track_club(clip, points, offset, fps, markers)
    refined = detect_phases(points, fps, (coords, tracked))
    if tracked[refined["Impact"]] and abs(refined["Impact"] - markers["Impact"]) <= 2:
        markers["Impact"] = refined["Impact"]
        markers["Follow-through"] = refined["Follow-through"]
        markers["Finish"] = refined["Finish"]
    metrics = frame_metrics(points, coords, markers, golfer_height)
    phase = "Address"
    frames = []
    by_index = {index: label for label, index in markers.items()}
    for i, (pose, club, is_tracked, score, values) in enumerate(zip(points, coords, tracked, confidence, metrics)):
        phase = by_index.get(i, phase)
        frames.append({"time": round(i / fps, 4), "phase": phase,
                       "pose": {str(j): pose[j].round(3).tolist() for j in JOINTS},
                       "grip": grip_point(pose).round(2).tolist(),
                       "clubhead": {"xy": club.round(2).tolist(), "status": "tracked" if is_tracked else "estimated",
                                    "confidence": round(float(score), 3)}, "metrics": values})
    return {"fps": fps, "source": str(clip.resolve()), "sourceSize": list(size), "startFrame": offset,
            "golferHeightCm": golfer_height, "markers": markers, "frames": frames}


@lru_cache
def font(size, face="regular"):
    names = {"regular": "DejaVuSans.ttf", "bold": "DejaVuSans-Bold.ttf",
             "serif": "DejaVuSerif.ttf", "mono": "DejaVuSansMono.ttf"}
    try:
        return ImageFont.truetype(names[face], size)
    except OSError:
        return ImageFont.load_default(size=size)


def text(draw, xy, value, size, fill=INK, face="regular", anchor="lt"):
    draw.text(xy, value, font=font(size, face), fill=fill, anchor=anchor)


def dot(draw, xy, radius, fill, outline=None, width=1):
    x, y = xy
    draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=fill, outline=outline, width=width)


def segment(draw, a, b, color, width, dashed=False, dash=10, gap=7):
    if not dashed:
        draw.line((tuple(a), tuple(b)), fill=color, width=width)
        return
    a, b = np.asarray(a), np.asarray(b)
    distance = np.linalg.norm(b - a)
    if not distance:
        return
    for start in np.arange(0, distance, dash + gap):
        stop = min(start + dash, distance)
        draw.line((tuple(a + (b-a)*start/distance), tuple(a + (b-a)*stop/distance)), fill=color, width=width)


def fit_region(tracks, aspect):
    width, height = tracks["sourceSize"]
    extent = np.asarray([p for frame in tracks["frames"] for p in
                         [*(joint[:2] for joint in frame["pose"].values()), frame["clubhead"]["xy"]]])
    extent = np.clip(extent, (0, 0), (width, height))
    lo, hi = extent.min(axis=0), extent.max(axis=0)
    center = (hi + lo) / 2
    window_width = max((hi[0]-lo[0]) * 1.18, (hi[1]-lo[1]) * 1.25 * aspect)
    window_width = min(window_width, width, height * aspect)
    window_height = window_width / aspect
    origin = np.clip(center - np.array([window_width, window_height]) / 2,
                     (0, 0), (width-window_width, height-window_height))
    return (*origin, window_width, window_height)


def rounded_mask(size, radius):
    mask = Image.new("L", size)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0]-1, size[1]-1), radius=radius, fill=255)
    return mask


class SwingRenderer:
    footage = (50, 136, 980, 800)
    diagram = (50, 964, 980, 613)
    panel = (50, 1603, 1030, 1880)

    def __init__(self, tracks):
        self.tracks = tracks
        self.frames = tracks["frames"]
        _, _, width, height = self.footage
        self.region = fit_region(tracks, width / height)
        x, y, w, h = self.region
        self.source_to_footage = np.float32([[width / w, 0, -x * width / w],
                                            [0, height / h, -y * height / h]])
        self.mask = rounded_mask((width, height), 28)
        self.club = np.array([frame["clubhead"]["xy"] for frame in self.frames])
        self.tracked = np.array([frame["clubhead"]["status"] == "tracked" for frame in self.frames])
        endpoints = [np.median(self.club[:max(1, tracks["markers"]["Backswing"])], axis=0),
                     np.array(self.frames[0]["grip"])]
        direction = endpoints[1] - endpoints[0]
        self.plane = (endpoints[0] - .13 * direction, endpoints[1] + .48 * direction)
        self.base = self.make_base()

    def make_base(self):
        canvas = Image.new("RGB", SIZE, BG)
        d = ImageDraw.Draw(canvas)
        dot(d, (58, 39), 6, TEAL)
        text(d, (76, 29), "THE SWING  /  MOTION STUDY", 22, MUTED, "mono")
        text(d, (48, 62), "Golf Swing Tracker", 60, INK, "serif")
        x, y, w, h = self.diagram
        d.rounded_rectangle((x, y, x+w, y+h), radius=28, fill=CARD)
        text(d, (82, 994), "02  /  KINEMATIC VIEW", 24, MUTED, "mono")
        for gx in range(94, 1000, 49):
            segment(d, (gx, 1040), (gx, 1510), "#e2dfd7", 1)
        for gy in range(1040, 1511, 47):
            segment(d, (94, gy), (995, gy), "#e2dfd7", 1)
        d.rounded_rectangle(self.panel, radius=28, fill=PAPER, outline="#e7e7df", width=2)
        return canvas

    def footage_point(self, xy):
        return self.source_to_footage[:, :2] @ xy + self.source_to_footage[:, 2]

    def diagram_point(self, xy):
        x, y = self.footage_point(xy)
        return 540 + (x - 490) * .565, 1037 + y * .565

    def draw_skeleton(self, d, record, transform, detailed):
        pose = {int(j): (transform(v[:2]), v[2]) for j, v in record["pose"].items()}
        color = TEAL if detailed else "#f0ead2"
        for a, b in BONES if detailed else ((11, 12), (23, 24), (11, 23), (12, 24)):
            if min(pose[a][1], pose[b][1]) >= .33:
                segment(d, pose[a][0], pose[b][0], color, 5 if detailed else 3)
        shoulders = np.mean([pose[11][0], pose[12][0]], axis=0)
        hips = np.mean([pose[23][0], pose[24][0]], axis=0)
        segment(d, shoulders, hips, color, 5 if detailed else 3)
        for j in (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28) if detailed else (11, 12, 23, 24):
            p, confidence = pose[j]
            if confidence >= .33:
                dot(d, p, 7 if detailed else 6, PAPER if detailed else color, color, 3)
        if detailed:
            head = pose[0][0]
            segment(d, head, shoulders, color, 4)
            dot(d, head, 14, CARD, color, 4)

    def draw_path(self, d, start, index, transform, width):
        # Each run uses a continuous dash phase, even when estimated points are close together.
        dash_offset = 0.
        for i in range(max(1, start), index+1):
            a = np.asarray(transform(self.club[i-1]))
            b = np.asarray(transform(self.club[i]))
            distance = np.linalg.norm(b - a)
            if self.tracked[i-1] and self.tracked[i]:
                segment(d, a, b, CLUB, width)
                dash_offset = 0.
                continue
            if distance:
                for start_dash in np.arange(-dash_offset, distance, 19):
                    left, right = max(0, start_dash), min(distance, start_dash + 10)
                    if right > left:
                        segment(d, a + (b-a)*left/distance, a + (b-a)*right/distance, CLUB, width)
                dash_offset = (dash_offset + distance) % 19

    def draw_footage(self, canvas, frame, record, index):
        x, y, w, h = self.footage
        image = cv2.warpAffine(frame, self.source_to_footage, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(image)
        transform = self.footage_point
        segment(d, *(transform(p) for p in self.plane), "#a4d4c8", 2, dashed=True)
        self.draw_skeleton(d, record, transform, False)
        self.draw_path(d, index - round(.30 * self.tracks["fps"]), index, transform, 4)
        dot(d, transform(self.club[index]), 9, CLUB if self.tracked[index] else BG, CLUB, 3)
        d.rounded_rectangle((23, 23, 265, 70), radius=19, fill="#23362f")
        text(d, (41, 37), "01  /  SWING FOOTAGE", 18, BG, "mono")
        canvas.paste(image, (x, y), self.mask)

    def draw_diagram(self, d, record, index):
        transform = self.diagram_point
        segment(d, *(transform(p) for p in self.plane), TEAL, 3)
        self.draw_path(d, 1, index, transform, 4)
        self.draw_skeleton(d, record, transform, True)
        marker = transform(self.club[index])
        segment(d, transform(record["grip"]), marker, INK, 3, dashed=not self.tracked[index])
        dot(d, marker, 8, CLUB if self.tracked[index] else CARD, CLUB, 3)
        d.rounded_rectangle((508, 1518, 1002, 1557), radius=18, fill=BG)
        for x, label, color, dashed in ((529, "Clubhead", CLUB, False), (697, "Estimate", CLUB, True),
                                         (869, "Plane", TEAL, False)):
            segment(d, (x, 1537), (x+29, 1537), color, 3, dashed=dashed)
            text(d, (x+39, 1537), label, 21, MUTED, anchor="lm")

    def draw_metrics(self, d, record, index):
        metrics = record["metrics"]
        gap = metrics["preImpactGapPct"]
        tiles = (("Pre-impact gap", "—" if gap is None else f"{gap:.1f}%", CLUB),
                 ("Torso lean", f"{metrics['torsoLeanDeg']:.1f}°", TEAL),
                 ("Head height", f"{metrics['headHeightCm']:+.1f} cm", GOLD))
        for i, (label, value, color) in enumerate(tiles):
            x = 75 + 313*i
            d.rounded_rectangle((x, 1626, x+300, 1742), radius=17, fill=BG)
            dot(d, (x+22, 1653), 5, color)
            text(d, (x+36, 1642), label, 25, MUTED)
            text(d, (x+17, 1679), value, 42, INK, "bold")
        y, left, right = 1801, 111, 969
        track_x = lambda i: left + i * (right-left) / max(1, len(self.frames)-1)
        playhead = track_x(index)
        segment(d, (left, y), (right, y), RULE, 5)
        segment(d, (left, y), (playhead, y), TEAL, 5)
        for phase in ("Address", "Top", "Impact", "Finish"):
            event = self.tracks["markers"][phase]
            x = track_x(event)
            dot(d, (x, y), 6, TEAL if event <= index else RULE, PAPER, 2)
            label_y = 1845 if phase == "Impact" and abs(x-track_x(self.tracks["markers"]["Top"])) < 97 else 1822
            text(d, (x, label_y), phase, 21, MUTED, anchor="mt")
        dot(d, (playhead, y), 10, TEAL, PAPER, 3)

    def render(self, frame, index):
        canvas = self.base.copy()
        record = self.frames[index]
        self.draw_footage(canvas, frame, record, index)
        d = ImageDraw.Draw(canvas)
        d.rounded_rectangle((767, 58, 1030, 110), radius=25, fill="#e1ebe4")
        text(d, (898, 84), record["phase"], 28, INK, "bold", "mm")
        self.draw_diagram(d, record, index)
        self.draw_metrics(d, record, index)
        return canvas


def render_outputs(clip, tracks, output):
    master = output / "golf_swing_vertical_hd.mp4"
    partial = master.with_suffix(".partial.mp4")
    fps = tracks["fps"]
    frames = tracks["frames"]
    samples = {tracks["markers"][key]: key for key in ("Address", "Top", "Impact", "Finish")}
    grid = Image.new("RGB", (1080, 1920), BG)
    renderer = SwingRenderer(tracks)
    first = tracks["startFrame"]
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "1080x1920", "-framerate", str(fps), "-i", "-", "-an",
               "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-threads", "4",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(partial)]
    try:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            with process.stdin as stream:
                for i, source in enumerate(sampled_frames(clip, fps, first, first+len(frames))):
                    frame = renderer.render(source, i)
                    stream.write(frame.tobytes())
                    if i in samples:
                        panel = ("Address", "Top", "Impact", "Finish").index(samples[i])
                        grid.paste(frame.resize((540, 960), Image.Resampling.LANCZOS),
                                   (panel % 2 * 540, panel // 2 * 960))
            if process.wait():
                raise RuntimeError("FFmpeg failed to encode the HD master.")
        partial.replace(master)
    finally:
        partial.unlink(missing_ok=True)
    grid.save(output / "preview_grid.jpg", quality=93, subsampling=0)
    share = output / "golf_swing_vertical_imessage.mp4"
    if master.stat().st_size <= 8_000_000:
        shutil.copyfile(master, share)
    else:
        duration = len(frames) / fps
        rate = int(7_100_000 * 8 / duration / 1000)
        for scale, bitrate in ((1080, rate), (720, int(rate * .80))):
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(master), "-an",
                            "-vf", f"scale={scale}:-2", "-c:v", "libx264", "-preset", "fast",
                            "-b:v", f"{bitrate}k", "-maxrate", f"{bitrate}k",
                            "-bufsize", f"{bitrate*2}k", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(share)], check=True)
            if share.stat().st_size < 10_000_000:
                return
        share.unlink(missing_ok=True)
        raise RuntimeError("Could not encode an iMessage copy below 10 MB.")


def main():
    parser = argparse.ArgumentParser(description="Analyze one full golf swing and render a vertical replay.")
    parser.add_argument("--clip", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("outputs/golf-swing-analyzer"))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--start", type=float, default=0., help="Earliest source second to consider for the swing.")
    parser.add_argument("--end", type=float, help="Latest source second to consider for the swing.")
    parser.add_argument("--golfer-height-cm", type=float, default=150.,
                        help="Golfer height used to estimate on-screen head movement (default: 150 cm).")
    parser.add_argument("--reuse-tracks", action="store_true", help="Rerender from the output folder's golf_tracks.json.")
    args = parser.parse_args()
    if args.fps < 5 or not math.isfinite(args.golfer_height_cm) or args.golfer_height_cm <= 0:
        parser.error("Provide a frame rate of at least 5 and a positive, finite golfer height.")
    if not math.isfinite(args.start) or args.start < 0 or (
            args.end is not None and (not math.isfinite(args.end) or args.end <= args.start)):
        parser.error("Provide a non-negative start and an end later than start.")
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.out / "golf_tracks.json"
    if args.reuse_tracks:
        tracks = json.loads(data.read_text())
        if tracks["source"] != str(args.clip.resolve()) or tracks["fps"] != args.fps:
            parser.error("The cached tracks do not match --clip and --fps.")
    else:
        bounds = round(args.start*args.fps), round(args.end*args.fps) if args.end is not None else None
        tracks = analyze(args.clip, args.fps, args.golfer_height_cm, bounds)
        data.write_text(json.dumps(tracks, separators=(",", ":"), allow_nan=False))
    render_outputs(args.clip, tracks, args.out)
    print(f"Wrote {len(tracks['frames'])} frames to {args.out.resolve()}")


if __name__ == "__main__":
    main()
