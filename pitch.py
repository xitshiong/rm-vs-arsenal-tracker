import cv2
import numpy as np


def arc(x, y, radius, first, last):
    angles = np.linspace(first, last, 48)
    return np.column_stack((x + radius * np.cos(angles), y + radius * np.sin(angles)))


def pitch_lines():
    a = np.arccos(5.5 / 9.15)
    return [
        [(0, 0), (105, 0), (105, 68), (0, 68), (0, 0)],
        [(52.5, 0), (52.5, 68)],
        arc(52.5, 34, 9.15, 0, np.pi * 2),
        [(0, 13.84), (16.5, 13.84), (16.5, 54.16), (0, 54.16)],
        [(0, 24.84), (5.5, 24.84), (5.5, 43.16), (0, 43.16)],
        [(105, 13.84), (88.5, 13.84), (88.5, 54.16), (105, 54.16)],
        [(105, 24.84), (99.5, 24.84), (99.5, 43.16), (105, 43.16)],
        arc(11, 34, 9.15, -a, a),
        arc(94, 34, 9.15, np.pi - a, np.pi + a),
    ]


def project(h, points):
    return cv2.perspectiveTransform(np.asarray(points, np.float32).reshape(1, -1, 2), h)[0]


def on_pitch(point, margin=1.5):
    x, y = point
    return -margin <= x <= 105 + margin and -margin <= y <= 68 + margin


def initial_projection(anchors, size, reference_size):
    anchors = np.asarray(anchors, dtype=np.float64)
    pixels = anchors[:, 2:] * (np.array(size) / reference_size)
    h, inliers = cv2.findHomography(anchors[:, :2], pixels, cv2.RANSAC, 4.5)
    if h is None or np.linalg.matrix_rank(h) < 3:
        raise ValueError("Need at least four consistent, non-collinear pitch anchors.")
    errors = np.linalg.norm(project(h, anchors[:, :2]) - pixels, axis=1)
    count = np.count_nonzero(errors <= 4.5)
    if count < 4:
        raise ValueError("Need at least four consistent, non-collinear pitch anchors.")
    return h, count


def grass_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (28, 48, 28), (103, 255, 255))


def reference_mask(gray, h, lines=None):
    height, width = gray.shape
    mask = np.zeros_like(gray)
    if lines is None:
        line = np.linalg.inv(h).T @ np.array([0, 1, 0])
        if abs(line[1]) > 1e-8:
            yl = int(np.clip(-line[2]/line[1], 0, height*.55))
            yr = int(np.clip(-(line[0]*width+line[2])/line[1], 0, height*.55))
            cv2.fillConvexPoly(mask, np.array([(0, 0), (width, 0), (width, yr), (0, yl)]), 255)
    for line in pitch_lines() if lines is None else lines:
        points = project(h, line)
        if np.all(np.isfinite(points)) and np.max(np.abs(points)) < 32767:
            cv2.polylines(mask, [points.astype(np.int32)], False, 255, 24, cv2.LINE_8)
    if lines is None:
        mask[:int(height*.1), :int(width*.34)] = 0
        mask[int(height*.77):int(height*.83), int(width*.73):int(width*.915)] = 0
    return mask


def step_projection(previous, current, h, lines=None):
    """Register painted lines and static stadium keypoints between source frames."""
    mask = reference_mask(previous, h, lines)
    masked = cv2.goodFeaturesToTrack(previous, 420, .009, 9, mask=mask, blockSize=5)
    wide = cv2.goodFeaturesToTrack(previous, 110, .014, 12, blockSize=5) if lines is None or masked is None or len(masked) < 24 else None
    src = wide if masked is None else masked if wide is None else np.concatenate((masked, wide))
    if src is None or len(src) < 14:
        return None
    options = dict(winSize=(25, 25), maxLevel=3)
    dst, forward, _ = cv2.calcOpticalFlowPyrLK(previous, current, src, None, **options)
    if dst is None or forward is None:
        return None
    back, backward, _ = cv2.calcOpticalFlowPyrLK(current, previous, dst, None, **options)
    if back is None or backward is None:
        return None
    good = (forward.ravel() == 1) & (backward.ravel() == 1)
    good &= np.linalg.norm((src - back).reshape(-1, 2), axis=1) < 1.3
    if good.sum() < 14:
        return None
    motion, inliers = cv2.findHomography(src[good], dst[good], cv2.RANSAC, 1.8)
    if motion is None or inliers.sum() < max(12, good.sum() * .47):
        return None
    check = [(60, 100), (previous.shape[1] - 60, 100), (60, previous.shape[0] - 60)]
    if np.max(np.linalg.norm(project(motion, check) - check, axis=1)) > 90:
        return None
    updated = motion @ h
    return updated / updated[2, 2]


def calibrate(frames, seed, h, *, lines=None):
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    matrices = [None] * len(frames)
    matrices[seed] = h
    for direction, stop in [(1, len(gray)), (-1, -1)]:
        latest = seed
        for i in range(seed + direction, stop, direction):
            matrices[i] = step_projection(gray[latest], gray[i], matrices[latest], lines)
            if matrices[i] is not None:
                latest = i
    return matrices
