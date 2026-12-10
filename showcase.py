import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from formation import add_formation
from passing_analysis import add_passing_analysis
from pitch import initial_projection, pitch_lines, project
from run import at_frame
from tactics import add_broadcast_tactics
from track import process_shot
from visuals import Presentation, bgr, font, text


WIDTH, HEIGHT = 1920, 1080
INK, BG, HEADER = "#eff7f4", "#0b151a", "#152328"
CYAN, GOLD, RED, NEUTRAL = "#75edfc", "#ffda79", "#ff758a", "#c6cfce"
TEAMS = {"arsenal": RED, "madrid": CYAN, "other": NEUTRAL, "unknown": NEUTRAL}


def read_pass(frames):
    active = next((frame["broadcast"] for frame in frames if frame["broadcast"]["passFrames"]), None)
    if active is None:
        raise ValueError("No inferred pass in the selected tracking sequence.")
    return active["passFrames"][0], active["passArc"][0]


def tag(draw, anchor, label, color, used, *, size=34):
    x, y = map(int, anchor)
    width = round(font(size, "bold").getlength(label)) + 22
    height = size + 14
    for dx, dy in ((0, -height-5), (0, 6), (-width-6, 0), (12, 0),
                   (0, -2*height-5), (0, height+6), (-width-6, height), (12, -height),
                   (-width-16, -height), (12, height), (0, 2*height+6), (0, -3*height-5)):
        left = max(8, min(draw.im.size[0]-width-8, x+dx))
        top = max(8, min(draw.im.size[1]-height-8, y+dy))
        box = (left, top, left+width, top+height)
        if not any(left < r+4 and l < box[2]+4 and top < b+4 and t < box[3]+4 for l, t, r, b in used):
            break
    else:
        return
    used.append(box)
    if not (left <= x <= box[2] and top <= y <= box[3]):
        draw.line([(x, y), (min(box[2], max(left, x)), min(box[3], max(top, y)))], fill=color, width=2)
    draw.rounded_rectangle(box, 7, fill=BG)
    text(draw, (left+11, top+7), label, size, color, "bold")


def broadcast_image(frame):
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def source_panel(frame):
    h, w = frame.shape[:2]
    scale = min(WIDTH/w, HEIGHT/h)
    size = round(w*scale), round(h*scale)
    offset = (WIDTH-size[0])//2, (HEIGHT-size[1])//2
    panel = Image.new("RGB", (WIDTH, HEIGHT), BG)
    panel.paste(broadcast_image(cv2.resize(frame, size, interpolation=cv2.INTER_AREA)), offset)
    return panel, lambda points: np.asarray(points)*scale+offset


def detection_panel(frame, detections):
    panel, screen = source_panel(frame)
    draw = ImageDraw.Draw(panel)
    labels = []
    for bounds, score, kind, ident in detections:
        a, b = screen(np.reshape(bounds, (2, 2)))
        if np.any(b < 0) or np.any(a >= (WIDTH, HEIGHT)):
            continue
        a = np.maximum(a, 1)
        b = np.minimum(b, (WIDTH-2, HEIGHT-2))
        label = f"#{int(ident.split('-')[-1])}" if ident else ("BALL?" if kind == "ball" else "DET")
        color = CYAN if ident else GOLD if kind == "ball" else NEUTRAL
        rect = (*a, *b)
        draw.rectangle(rect, outline=BG, width=7)
        draw.rectangle(rect, outline=color, width=3)
        labels.append((ident is not None, score, a, f"{label} {score:.2f}", color))
    used = []
    for _, _, anchor, label, color in sorted(labels, key=lambda row: row[:2], reverse=True):
        tag(draw, anchor, label, color, used, size=31)
    return panel


def painted_path(image, matrix, coords, color, weight):
    for a, b in zip(coords, coords[1:]):
        a, b = np.asarray(a), np.asarray(b)
        da, db = matrix[2] @ np.r_[a, 1], matrix[2] @ np.r_[b, 1]
        near = .08
        if da < near and db < near:
            continue
        if da < near:
            a = a + (b-a)*((near-da)/(db-da))
        elif db < near:
            b = b + (a-b)*((near-db)/(da-db))
        x, y = np.rint(project(matrix, [a, b])).astype(int)
        cv2.line(image, x, y, color, weight, cv2.LINE_AA)


def calibration_panel(frame, matrix, anchors, reference_size):
    layer = frame.copy()
    scale = frame.shape[0]/HEIGHT
    for x in range(0, 106, 5):
        painted_path(layer, matrix, [(x, 0), (x, 68)], bgr(CYAN), round(2*scale))
    for y in range(0, 69, 5):
        painted_path(layer, matrix, [(0, y), (105, y)], bgr(CYAN), round(2*scale))
    layer = cv2.addWeighted(layer, .48, frame, .52, 0)
    for path in pitch_lines():
        painted_path(layer, matrix, path, bgr(CYAN), round(4*scale))
    panel, screen = source_panel(layer)
    draw = ImageDraw.Draw(panel)
    used = []
    size = frame.shape[1::-1]
    seed, _ = initial_projection(anchors, size, reference_size)
    anchors = np.asarray(anchors)
    observed = anchors[:, 2:] * (np.array(size) / reference_size)
    inlier = np.linalg.norm(project(seed, anchors[:, :2])-observed, axis=1) <= 4.5
    camera = matrix @ np.linalg.inv(seed)
    for i, ((x, y), accepted) in enumerate(zip(screen(project(camera, observed)), inlier), 1):
        if accepted and 0 <= x < WIDTH and 0 <= y < HEIGHT:
            draw.ellipse((x-15, y-15, x+15, y+15), outline=BG, width=9)
            draw.ellipse((x-15, y-15, x+15, y+15), outline=GOLD, width=4)
            tag(draw, (x+14, y-14), f"A{i}", GOLD, used, size=38)
    return panel


def tactical_panel(people, shape, ends, goal_x):
    panel = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(panel)
    spots = [p for p in people if p["pitch"] is not None]
    positions = np.array([p["pitch"] for p in spots]+list(ends))
    lo = max(0, positions[:, 1].min()-7)
    hi = min(68, positions[:, 1].max()+7)
    depth = max(abs(positions[:, 0]-goal_x))+8
    scale = min(1020/(hi-lo), 800/depth)
    cx, top = WIDTH/2, 115

    def screen(points):
        points = np.asarray(points)
        x = (points[..., 1]-(lo+hi)/2) * scale * (1 if goal_x == 0 else -1)
        return np.column_stack((cx+x, top+abs(points[..., 0]-goal_x)*scale))

    left, right = cx-(hi-lo)*scale/2, cx+(hi-lo)*scale/2
    bottom = top+depth*scale
    draw.rectangle((left, top, right, bottom), fill="#173330", outline="#557a70", width=3)
    roi = (round(left), top-38, round(right), round(bottom))
    pitch = Image.new("RGBA", (WIDTH, HEIGHT))
    pitch_draw = ImageDraw.Draw(pitch)
    for path in pitch_lines():
        pitch_draw.line(list(map(tuple, screen(path))), fill="#86aaa0", width=4)
    goal = screen([[goal_x, 30.34], [goal_x, 37.66]])
    a, b = sorted(goal[:, 0])
    pitch_draw.rectangle((a, top-32, b, top), outline="#86aaa0", width=4)
    markings = pitch.crop(roi)
    panel.paste(markings, roi[:2], markings)

    if shape:
        for key, color in (("back", RED), ("midfield", "#ffbac4")):
            path = list(map(tuple, screen(shape[key])))
            draw.line(path, fill=BG, width=13)
            draw.line(path, fill=color, width=6)
    a, b = screen(ends)
    arrow = np.asarray(panel).copy()
    cv2.arrowedLine(arrow, a.astype(int), b.astype(int), (12, 19, 20), 14, cv2.LINE_AA, tipLength=.18)
    cv2.arrowedLine(arrow, a.astype(int), b.astype(int), (255, 218, 121), 7, cv2.LINE_AA, tipLength=.18)
    panel = Image.fromarray(arrow)
    draw = ImageDraw.Draw(panel)
    dots = [(p, point) for p, point in zip(spots, screen([p["pitch"] for p in spots]))]
    used = [(x-18, y-18, x+18, y+18) for _, (x, y) in dots] + [(x-12, y-12, x+12, y+12) for x, y in (a, b)]
    for player, (x, y) in dots:
        ink = TEAMS.get(player["team"], NEUTRAL)
        draw.ellipse((x-18, y-18, x+18, y+18), fill=BG, outline=ink, width=5)
        draw.ellipse((x-6, y-6, x+6, y+6), fill=ink)
        tag(draw, (x+18, y-12), f"#{int(player['id'].split('-')[-1])}", ink, used, size=27)
    x, y = a
    draw.ellipse((x-11, y-11, x+11, y+11), fill=GOLD, outline=BG, width=3)
    text(draw, (54, 108), "TEAM TRACKS", 33, INK, "bold")
    for i, (name, color) in enumerate((("Arsenal", RED), ("Real Madrid", CYAN), ("Other / unknown", NEUTRAL))):
        y = 189+67*i
        draw.ellipse((56, y+5, 84, y+33), fill=color)
        text(draw, (108, y), name, 35, INK)
    for i, (name, color) in enumerate((("Back line", RED), ("Midfield line", "#ffbac4"), ("Inferred pass", GOLD))):
        y = 462+67*i
        draw.line((56, y+20, 85, y+20), fill=color, width=6)
        text(draw, (108, y), name, 35, INK)
    text(draw, (WIDTH-60, 104), "ATTACKING END", 34, INK, "bold", "rt")
    text(draw, (WIDTH-60, 159), "Zoomed pitch view", 30, NEUTRAL, anchor="rt")
    return panel


def compose(panels, frame_number):
    inset, gutter, masthead, bar = 28, 20, 146, 123
    chart = Image.new("RGB", (2*(inset+WIDTH)+gutter, masthead+2*(bar+HEIGHT)+gutter+inset), BG)
    draw = ImageDraw.Draw(chart)
    text(draw, (inset+30, 23), "Real Madrid vs Arsenal", 72, INK, "bold")
    text(draw, (chart.width-inset-26, 33), "YOLO11n + ByteTrack + Homography", 42, CYAN, "bold", "rt")
    text(draw, (chart.width-inset-26, 91), f"PASS RELEASE  /  LOOM FRAME {frame_number}", 29, NEUTRAL, "mono", "rt")
    headers = [
        ("1. RAW DETECTION & TRACKING", "YOLO confidence  /  # = track ID  /  DET, BALL? = unassigned"),
        ("2. PITCH HOMOGRAPHY CALIBRATION", "A1–A4  /  propagated reference anchors   ·   5 m pitch grid"),
        ("3. 2D TACTICAL PROJECTION", "Team positions and defensive shape  /  gold = ball and inferred pass"),
        ("4. BROADCAST TACTICAL OVERLAY", "Smoothed rings, carrier and defensive shape on the source frame"),
    ]
    for i, (panel, (title, subtitle)) in enumerate(zip(panels, headers)):
        x, y = inset+(i%2)*(WIDTH+gutter), masthead+(i//2)*(HEIGHT+bar+gutter)
        draw.rectangle((x, y, x+WIDTH-1, y+bar-1), fill=HEADER)
        draw.rectangle((x, y, x+8, y+bar-1), fill=(CYAN, GOLD, RED, CYAN)[i])
        text(draw, (x+34, y+13), title, 59, INK, "bold")
        text(draw, (x+36, y+80), subtitle, 33, NEUTRAL)
        chart.paste(panel, (x, y+bar))
    return chart


def main():
    parser = argparse.ArgumentParser(description="Render a synchronized four-stage football tracking showcase.")
    for name in ("clip", "profile", "tracks", "weights"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("outputs/showcase"))
    parser.add_argument("--imgsz", type=int, default=1280)
    args = parser.parse_args()
    import torch
    from ultralytics import YOLO

    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    profile, tracks = (json.loads(f.read_text()) for f in (args.profile, args.tracks))
    frames, fps, crop = tracks["frames"], tracks["fps"], tracks.get("crop")
    cfg = profile["broadcastFormation"]
    add_broadcast_tactics(tracks, profile.get("broadcastBall", ()), profile.get("broadcastPossessionTeam"))
    index, ends = read_pass(frames)
    add_formation(frames, fps, cfg["team"], cfg["goalX"])
    if cfg.get("showPassingAnalysis", False):
        add_passing_analysis(frames, fps, cfg["team"], cfg["goalX"])
    record = frames[index]
    shot_index, frame_number = record["shot"], record["sourceFrame"]
    shot = profile["shots"][shot_index]
    capture = cv2.VideoCapture(str(args.clip))
    detections = []
    try:
        prefix = [f for f in frames[:index+1] if f["shot"] == shot_index]
        matrices = [np.asarray(f["projection"]) if f["projection"] is not None else None for f in prefix]
        selected = at_frame(capture, frame_number, crop)
        replay = (at_frame(capture, f["sourceFrame"], crop) for f in prefix)
        replay_tracks = process_shot(YOLO(args.weights), replay, matrices, shot_index, profile["kits"], args.imgsz,
                                     last_detections=detections)[-1]["people"]
    finally:
        capture.release()
    key = lambda people: {p["id"]: (p["box"], p["score"]) for p in people}
    if key(replay_tracks) != key(record["people"]):
        raise ValueError("Replayed observations differ from the supplied tracks; check the weights and --imgsz.")
    matrix = np.asarray(record["projection"])
    panels = [
        detection_panel(selected, detections),
        calibration_panel(selected, matrix, shot["anchors"], tracks["referenceSize"]),
        tactical_panel(record["people"], record["broadcast"].get("formation"), ends, cfg["goalX"]),
        broadcast_image(Presentation(tracks, layout="broadcast").content(selected, index)),
    ]
    chart = compose(panels, frame_number)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "pipeline-2x2.png"
    chart.save(path, optimize=True)
    if path.stat().st_size >= 10_000_000:
        chart.quantize(colors=256).save(path, optimize=True)
    if path.stat().st_size >= 10_000_000:
        raise ValueError("Showcase exceeds the 10 MB limit.")
    mobile = args.out / "pipeline-2x2-mobile.png"
    chart.resize((1080, round(chart.height*1080/chart.width)), Image.Resampling.LANCZOS).save(mobile, optimize=True)
    print(f"Loom frame {frame_number} ({frame_number/fps:.3f}s): {len(record['people'])} tracks, "
          f"{len(detections)} YOLO detections, {sum(ident is not None for *_, ident in detections)} assigned")
    for file in (path, mobile):
        with Image.open(file) as exported:
            print(f"{file}: {exported.width}x{exported.height}, {file.stat().st_size} bytes")


if __name__ == "__main__":
    main()
