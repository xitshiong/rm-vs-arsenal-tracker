import argparse
import json
import os
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import numpy as np

from basketball import Court, stabilize_court_teams
from pitch import calibrate, grass_mask, initial_projection, on_pitch, project
from tactics import add_tactics, breakdown_index


WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"


def jersey(frame, bounds, kits):
    x, y, u, v = bounds
    w, h = u - x, v - y
    region = frame[max(0, int(y + .24*h)):int(y + .57*h),
                   max(0, int(x + .23*w)):int(x + .77*w)]
    if not region.size:
        return "unknown"
    hue, sat, val = cv2.cvtColor(region, cv2.COLOR_BGR2HSV).reshape(-1, 3).T
    scores = {
        "white": np.mean((sat < 65) & (val > 148)),
        "red": np.mean(((hue < 13) | (hue > 164)) & (sat > 110) & (val > 70)),
        "gray": np.mean((sat < 115) & (val < 175)),
        "blue": np.mean((hue > 82) & (hue < 117) & (sat > 120) & (val > 156)),
        "teal": np.mean((hue > 69) & (hue < 128) & (sat > 32) & (val < 153)),
        "yellow": np.mean((hue > 18) & (hue < 36) & (sat > 140) & (val > 154)),
    }
    if any(scores[kit] > .28 and kit not in kits.values() for kit in ("blue", "yellow")):
        return "other"
    if "red" in kits.values() and scores["red"] > .13:
        return next(team for team, kit in kits.items() if kit == "red")
    team = max(kits, key=lambda name: scores[kits[name]])
    return team if scores[kits[team]] > .25 else "unknown"


def near_grass(mask, point):
    x, y = (int(i) for i in point)
    h, w = mask.shape
    region = mask[max(0, y-7):min(h, y+11), max(0, x-10):min(w, x+11)]
    return bool(region.size and np.mean(region) >= 44)


def ball_detections(boxes, ground, mask, bounds=on_pitch, *, margin=1):
    choices = []
    for x, y, u, v, score, _ in boxes.data:
        point = ((x + u) / 2, (y + v) / 2)
        if not (3 <= u-x <= 28 and 3 <= v-y <= 28):
            continue
        if (ground is not None and bounds(project(ground, [point])[0], margin)
                and (mask is None or near_grass(mask, point))):
            choices.append((float(score), [float(i) for i in point]))
    return choices


def associate_ball(frames):
    last = None
    for index, frame in enumerate(frames):
        candidates = frame.pop("candidates")
        near = [(s, xy) for s, xy in candidates
                if last is not None and index-last[0] <= 4 and np.linalg.norm(np.subtract(xy, last[1])) < 70*(index-last[0])]
        candidates = near or candidates
        if not candidates:
            continue
        score, xy = max(candidates, key=lambda candidate: candidate[0])
        if not near and score < .26:
            continue
        last = index, xy
        ground = np.linalg.inv(frame["projection"])
        frame["ball"] = {
            "screen": [round(p, 1) for p in xy],
            "pitch": project(ground, [xy])[0].round(2).tolist(),
            "score": round(score, 3),
        }


def process_shot(model, frames, matrices, shot_index, kits, imgsz, *, last_detections=None, court=None):
    import torch
    import ultralytics
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML

    cfg = Path(ultralytics.__file__).parent / "cfg/trackers/bytetrack.yaml"
    tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(cfg)))
    bounds = on_pitch if court is None else court.contains
    votes = {}
    result = []
    for index, (frame, projection) in enumerate(zip(frames, matrices)):
        ground = np.linalg.inv(projection) if projection is not None else None
        mask = grass_mask(frame) if court is None else None
        with torch.inference_mode():
            boxes = model(frame, imgsz=imgsz, conf=.09, classes=[0, 32], device="cpu", verbose=False)[0].boxes.numpy()
        people = boxes[boxes.cls == 0]
        keep = []
        for x, y, u, v in people.xyxy:
            feet = ((x + u) * .5, v)
            keep.append((mask is None or near_grass(mask, feet)) and
                        (ground is None or bounds(project(ground, [feet])[0], 2)))
        tracks = tracker.update(people[np.array(keep, dtype=bool)])
        observations = []
        track_ids = {}
        for x, y, u, v, raw_id, score, _, detection_index in tracks:
            ident = f"{shot_index + 1:02d}-{int(raw_id):02d}"
            track_ids[int(detection_index)] = ident
            label = jersey(frame, (x, y, u, v), kits) if court is None else court.jersey(frame, (x, y, u, v))
            if court is None:
                counts = votes.setdefault(ident, {})
                counts[label] = counts.get(label, 0) + (float(score) if label != "unknown" else .1)
            feet = ((x + u) / 2, v)
            pitch = project(ground, [feet])[0] if ground is not None else None
            observations.append({
                "id": ident, "box": [round(float(i), 1) for i in (x, y, u, v)],
                "team": label, "score": round(float(score), 3),
                "pitch": [round(float(i), 2) for i in pitch] if pitch is not None and bounds(pitch) else None,
            })
        result.append({
            "projection": projection.tolist() if projection is not None else None,
            "people": observations, "ball": None,
            "candidates": ball_detections(boxes[boxes.cls == 32], ground, mask, bounds,
                                          margin=1 if court is None else 3),
        })
        if last_detections is not None and index == len(matrices)-1:
            tracked = iter(track_ids.get(i) for i in range(sum(keep)))
            last_detections.extend(
                (row[:4].tolist(), float(row[4]), "person", next(tracked) if retained else None)
                for row, retained in zip(people.data, keep)
            )
            last_detections.extend((row[:4].tolist(), float(row[4]), "ball", None)
                                   for row in boxes[boxes.cls == 32].data)
    if court is None:
        for frame in result:
            for player in frame["people"]:
                counts = votes[player["id"]]
                player["team"] = max(counts, key=counts.get)
    else:
        stabilize_court_teams(result)
    associate_ball(result)
    return result


def cropped_size(size, crop):
    if crop is None:
        return size
    if not isinstance(crop, list) or len(crop) != 4 or any(type(n) is not int for n in crop):
        raise ValueError("Crop must be [x, y, width, height] in source pixels.")
    x, y, width, height = crop
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x+width > size[0] or y+height > size[1]:
        raise ValueError("Crop must be inside the source frame.")
    return [width, height]


def crop_frame(frame, crop):
    if crop is None:
        return frame
    x, y, width, height = crop
    return frame[y:y+height, x:x+width]


def make_tracks(clip, profile, output, weights, imgsz=1280, threads=4, *, court=None):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(threads)
    cv2.setNumThreads(2)
    if not weights.is_file():
        print(f"Downloading YOLO11n weights to {weights}", flush=True)
        temporary = weights.with_suffix(".part")
        urlretrieve(WEIGHTS_URL, temporary)
        temporary.replace(weights)
    model = YOLO(weights)
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"Cannot open clip: {clip}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        size = [int(capture.get(i)) for i in [cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT]]
        if not fps or not all(size):
            raise ValueError(f"Cannot determine video size and frame rate: {clip}")
        crop = profile.get("crop")
        size = cropped_size(size, crop)
        tracks = {
            "pitchSize": [105, 68] if court is None else list(court.size), "sourceSize": size, "fps": fps,
            "subtitle": profile["subtitle"], "sourceCredit": profile["sourceCredit"],
            "sourceUrl": profile.get("sourceUrl", ""), "shots": [], "frames": [],
            "referenceSize": profile["referenceSize"],
        }
        if crop is not None:
            tracks["crop"] = crop
        for i, shot in enumerate(profile["shots"]):
            start, end, ref = (round(shot[k]*fps) for k in ("start", "end", "reference"))
            if not 0 <= start <= ref < end:
                raise ValueError(f"Shot {i+1}: reference must be within the shot.")
            capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            frames = []
            for _ in range(start, end):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"Shot {i+1} extends past the end of {clip}.")
                frames.append(crop_frame(frame, crop) if crop is None else crop_frame(frame, crop).copy())
            h, anchors = initial_projection(shot["anchors"], size, profile["referenceSize"])
            matrices = calibrate(frames, ref-start, h, lines=None if court is None else court.lines)
            good = sum(m is not None for m in matrices)
            print(f"Shot {i+1}: {shot['title']} | {anchors} anchor inliers | {good}/{len(frames)} calibrated frames", flush=True)
            kits = profile["kits"] if court is None else None
            observations = process_shot(model, frames, matrices, i, kits, imgsz, court=court)
            tracks["shots"].append({"title": shot["title"], "first": len(tracks["frames"]), "length": len(frames)})
            tracks["frames"].extend(dict(record, shot=i, sourceFrame=start+j) for j, record in enumerate(observations))
            balls = sum(f["ball"] is not None for f in observations)
            print(f"  {sum(len(f['people']) for f in observations)} person observations, {balls} ball frames", flush=True)
    finally:
        capture.release()
    tracks["hook"] = profile.get("hook")
    if breakdown := profile.get("breakdown"):
        index = breakdown_index(tracks["frames"], fps, breakdown)
        tracks["breakdown"] = dict(breakdown, index=index)
    if court is None:
        add_tactics(tracks)
    output.write_text(json.dumps(tracks, separators=(",", ":"), allow_nan=False))
    return tracks


def arguments(with_render=False):
    parser = argparse.ArgumentParser(description="Track a calibrated sports broadcast excerpt.")
    parser.add_argument("--clip", type=Path, required=True, help="Local source broadcast MP4.")
    parser.add_argument("--profile", type=Path, required=True, help="Shot timing, pitch anchors, and kit colors.")
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--weights", type=Path, help="YOLO weights file (defaults to outputs/yolo11n.pt).")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1))
    if with_render:
        parser.add_argument("--layout", choices=("dashboard", "footage", "broadcast"), help="Override the football profile's video layout.")
        parser.add_argument("--reuse-tracks", action="store_true", help="Render the current clip with existing tracks.json.")
        parser.add_argument("--no-square", action="store_true", help="Skip the optional 1080×1080 cut.")
        parser.add_argument("--stills-only", action="store_true", help="Write preview PNGs and the viewer, but no MP4.")
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    args.out.mkdir(parents=True, exist_ok=True)
    profile = json.loads(args.profile.read_text())
    court = Court(profile["teams"]) if profile.get("sport") == "basketball" else None
    make_tracks(args.clip, profile, args.out / "tracks.json",
                args.weights or args.out / "yolo11n.pt", args.imgsz, args.threads, court=court)
