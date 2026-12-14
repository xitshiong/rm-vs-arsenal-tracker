import json
from collections import Counter, defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from volleyball_court import (
    build_homography,
    clamp_to_court_view,
    classify_team,
    compute_court_metrics,
    is_on_court,
    project_points,
)


def _foot_point(box, kpts, min_conf=0.32):
    """Estimate player foot pixel (x, y) from ankle keypoints with bbox fallback."""
    la, ra = kpts[15], kpts[16]
    if la[2] >= min_conf and ra[2] >= min_conf:
        return (float((la[0] + ra[0]) * 0.5), float(max(la[1], ra[1])))
    if la[2] >= min_conf:
        return (float(la[0]), float(la[1]))
    if ra[2] >= min_conf:
        return (float(ra[0]), float(ra[1]))
    return (float((box[0] + box[2]) * 0.5), float(box[3]))


def _smooth_keypoints(prev_kpts, curr_kpts, alpha=0.58, min_conf=0.25):
    if prev_kpts is None:
        return curr_kpts.copy()
    out = curr_kpts.copy()
    for i in range(len(out)):
        if curr_kpts[i, 2] >= min_conf and prev_kpts[i, 2] >= min_conf:
            out[i, 0] = alpha * curr_kpts[i, 0] + (1.0 - alpha) * prev_kpts[i, 0]
            out[i, 1] = alpha * curr_kpts[i, 1] + (1.0 - alpha) * prev_kpts[i, 1]
        elif curr_kpts[i, 2] < min_conf and prev_kpts[i, 2] >= min_conf:
            out[i, 0] = prev_kpts[i, 0]
            out[i, 1] = prev_kpts[i, 1]
            out[i, 2] = prev_kpts[i, 2] * 0.72
    return out


def track_volleyball_clip(clip_path, profile, weights_path, *, imgsz=1280, conf=0.18, max_frames=None):
    """Run YOLO pose + ByteTrack on a behind-the-baseline volleyball rally clip."""
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open clip: {clip_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ref_size = profile.get("referenceSize", [width, height])
    h_court_to_img, h_img_to_court = build_homography(
        profile["anchors"], frame_size=(width, height), reference_size=ref_size
    )

    roi_y = profile.get("roiY", [0, ref_size[1]])
    ry0 = max(0, min(height - 1, int(round(roi_y[0] * height / ref_size[1]))))
    ry1 = max(ry0 + 1, min(height, int(round(roi_y[1] * height / ref_size[1]))))

    model = YOLO(str(weights_path))
    model.to("cpu")

    # Per-track smoothing state
    smooth_kpts = {}
    smooth_court = {}
    team_votes = defaultdict(Counter)
    foot_y_hist = defaultdict(lambda: deque(maxlen=14))
    height_hist = defaultdict(lambda: deque(maxlen=20))
    court_trails = defaultdict(lambda: deque(maxlen=18))
    last_seen = {}
    last_record = {}

    frames_out = []
    frame_idx = 0
    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame = capture.read()
            if not ok:
                break

            roi = frame[ry0:ry1, :]
            results = model.track(
                roi,
                persist=True,
                tracker="bytetrack.yaml",
                imgsz=imgsz,
                conf=conf,
                iou=0.62,
                verbose=False,
            )
            res = results[0]

            active_ids = set()
            players = []

            if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                kpts_all = res.keypoints.data.cpu().numpy()
                if res.boxes.id is not None:
                    track_ids = [int(v) for v in res.boxes.id.cpu().numpy()]
                else:
                    track_ids = list(range(1000 + frame_idx * 30, 1000 + frame_idx * 30 + len(boxes)))

                for tid, box, det_conf, kpts in zip(track_ids, boxes, confs, kpts_all):
                    full_box = box.copy()
                    full_box[1] += ry0
                    full_box[3] += ry0

                    full_kpts = kpts.copy()
                    full_kpts[:, 1] += ry0

                    fx, fy = _foot_point(full_box, full_kpts)
                    raw_court = project_points([fx, fy], h_img_to_court)
                    cx, cy = float(raw_court[0]), float(raw_court[1])
                    on_court_now = is_on_court(cx, cy)

                    # Compute jump lift before rejecting an already-tracked player whose airborne
                    # ankle projection temporarily drifts outside court bounds
                    bh = float(full_box[3] - full_box[1])
                    standing_h = float(np.median(height_hist[tid])) if height_hist[tid] else bh
                    ground_y = float(np.percentile(foot_y_hist[tid], 85)) if len(foot_y_hist[tid]) >= 6 else fy
                    lift_px = max(0.0, ground_y - fy)
                    jump_cm = 0.0
                    if standing_h > 50.0 and bh >= standing_h * 0.92 and lift_px > standing_h * 0.16:
                        jump_cm = float(np.clip((lift_px / standing_h) * 185.0, 0.0, 95.0))

                    airborne = jump_cm >= 22.0 and tid in smooth_court
                    if not on_court_now and not airborne:
                        continue

                    height_hist[tid].append(bh)
                    foot_y_hist[tid].append(fy)

                    # Stabilize team classification per track from grounded frames
                    if not airborne or not team_votes[tid]:
                        vote_cx, vote_cy = smooth_court[tid] if airborne else (cx, cy)
                        raw_team = classify_team(vote_cx, vote_cy, frame, full_box)
                        team_votes[tid][raw_team] += 1
                    team = team_votes[tid].most_common(1)[0][0]

                    # Keep ground-plane court coordinate steady while airborne
                    if airborne:
                        target_cx, target_cy = smooth_court[tid]
                        alpha_c = 0.12
                    else:
                        target_cx, target_cy = clamp_to_court_view(cx, cy)
                        alpha_c = 0.36

                    if tid in smooth_court:
                        scx = alpha_c * target_cx + (1.0 - alpha_c) * smooth_court[tid][0]
                        scy = alpha_c * target_cy + (1.0 - alpha_c) * smooth_court[tid][1]
                    else:
                        scx, scy = target_cx, target_cy
                    smooth_court[tid] = (scx, scy)

                    sk = _smooth_keypoints(smooth_kpts.get(tid), full_kpts)
                    smooth_kpts[tid] = sk
                    court_trails[tid].append([round(scx, 2), round(scy, 2)])

                    record = {
                        "id": tid,
                        "team": team,
                        "conf": round(float(det_conf), 3),
                        "box": [round(float(v), 1) for v in full_box],
                        "court": [round(scx, 2), round(scy, 2)],
                        "trail": list(court_trails[tid]),
                        "jumpCm": round(jump_cm, 1),
                        "keypoints": [[round(float(x), 1), round(float(y), 1), round(float(c), 2)] for x, y, c in sk],
                    }
                    players.append(record)
                    active_ids.add(tid)
                    last_seen[tid] = frame_idx
                    last_record[tid] = record

            # Hold briefly occluded tracks (up to 3 frames) for flicker-free rendering
            for tid, seen_at in list(last_seen.items()):
                gap = frame_idx - seen_at
                if tid not in active_ids and 1 <= gap <= 3:
                    held = dict(last_record[tid])
                    held["held"] = True
                    held["jumpCm"] = round(held["jumpCm"] * 0.7, 1)
                    players.append(held)

            # Cap to at most 6 players per side (closest to court center / highest conf)
            near_p = [p for p in players if p["team"] == "near"]
            far_p = [p for p in players if p["team"] == "far"]
            near_p.sort(key=lambda p: (not p.get("held", False), p["conf"]), reverse=True)
            far_p.sort(key=lambda p: (not p.get("held", False), p["conf"]), reverse=True)
            players = near_p[:6] + far_p[:6]

            metrics = compute_court_metrics(players)
            frames_out.append({
                "frame": frame_idx,
                "time": round(frame_idx / fps, 3),
                "players": players,
                "metrics": metrics,
            })
            frame_idx += 1
    finally:
        capture.release()

    return {
        "fps": fps,
        "frameSize": [width, height],
        "referenceSize": ref_size,
        "homography": h_court_to_img.tolist(),
        "profile": profile,
        "frames": frames_out,
    }


def save_tracks(tracks, path):
    Path(path).write_text(json.dumps(tracks, separators=(",", ":")))


def load_tracks(path):
    return json.loads(Path(path).read_text())
