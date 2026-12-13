import json
import subprocess
from contextlib import ExitStack, contextmanager
from pathlib import Path

import cv2

from basketball import Court, basketball_frames, basketball_still_score, draw_basketball, export_basketball_tracks
from formation import add_formation
from passing_analysis import add_passing_analysis
from pitch import pitch_lines
from tactics import add_broadcast_tactics
from track import arguments, crop_frame, cropped_size, make_tracks
from visuals import COLORS, CONTROL, Presentation


@contextmanager
def encoder(path, width, height, fps):
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
        "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-threads", "3", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    intermediate = path.with_name(f"{path.stem}.partial.mp4")
    command[-1] = str(intermediate)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            yield process.stdin
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f"FFmpeg failed writing {path}.")
        except BaseException:
            process.terminate()
            process.wait()
            intermediate.unlink(missing_ok=True)
            raise
    intermediate.replace(path)


def create_viewer(tracks, path, *, show_control=True):
    compact = {k: tracks[k] for k in ("fps", "shots", "subtitle", "sourceCredit", "sourceUrl", "pitchSize")}
    compact["frames"] = [
        [f["shot"], f["projection"] is not None,
         [[p["id"], p["team"], *p["pitch"]] for p in f["people"] if p["pitch"] is not None],
         f["ball"]["pitch"] if f["ball"] else None] for f in tracks["frames"]
    ]
    compact["lines"] = [[list(p) for p in line] for line in pitch_lines()]
    compact["colors"] = COLORS
    compact["controlColors"] = CONTROL
    compact["showControl"] = show_control
    compact["tactics"] = [
        {"control": f.get("control", []), "lanes": f.get("lanes", []),
         "motion": {p["id"]: [p.get("trail", []), p.get("speedKmh")] for p in f["people"] if p["pitch"] is not None}}
        for f in tracks["frames"]
    ]
    data = json.dumps(compact, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    path.write_text(Path(__file__).with_name("viewer.html").read_text().replace("__TRACK_DATA__", data))


def at_frame(capture, index, crop=None):
    if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != index:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = capture.read()
    if not ok:
        raise ValueError(f"Could not decode source frame {index}.")
    return crop_frame(frame, crop)


def previews(capture, tracks, presentations, output):
    wide = presentations[0][0]
    count = len(tracks["frames"])
    targets = []
    for fraction in (.13, .74):
        center = min(count-1, round(count*fraction))
        radius = min(round(tracks["fps"]*.8), max(0, (count-1)//6))
        targets.append(max(range(max(0,center-radius), min(count,center+radius+1)),
                           key=lambda i: (tracks["frames"][i]["projection"] is not None,
                                          len(tracks["frames"][i]["people"]) - abs(center-i)*.17)))
    crop = tracks.get("crop")
    intro = at_frame(capture, tracks["frames"][targets[0]]["sourceFrame"], crop)
    cv2.imwrite(str(output / "frame-01-title.png"), wide.card(intro))
    for n, index in enumerate(targets, 2):
        source = at_frame(capture, tracks["frames"][index]["sourceFrame"], crop)
        cv2.imwrite(str(output / f"frame-{n:02d}-tracker.png"), wide.content(source, index))
    return intro


def render(clip, tracks, output, square=True, stills_only=False, *,
           layout="dashboard", show_control=True, square_focus=(),
           broadcast_ball=(), broadcast_possession_team=None, broadcast_formation=None):
    if layout == "broadcast":
        add_broadcast_tactics(tracks, broadcast_ball, broadcast_possession_team)
        if broadcast_formation:
            add_formation(tracks["frames"], tracks["fps"], broadcast_formation["team"], broadcast_formation["goalX"])
            if broadcast_formation.get("showPassingAnalysis", False):
                add_passing_analysis(tracks["frames"], tracks["fps"], broadcast_formation["team"],
                                     broadcast_formation["goalX"])
        square = False
    if layout == "dashboard":
        create_viewer(tracks, output / "viewer.html", show_control=show_control)
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"Cannot open clip: {clip}")
    options = dict(layout=layout, show_control=show_control, square_focus=square_focus)
    presentations = [(Presentation(tracks, **options), output / "tactical-tracker.mp4")]
    if square:
        presentations.append((Presentation(tracks, square=True, **options), output / "tactical-tracker-square.mp4"))
    try:
        crop = tracks.get("crop")
        if crop is not None:
            size = [int(capture.get(i)) for i in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            cropped_size(size, crop)
        intro = previews(capture, tracks, presentations, output) if layout == "dashboard" else None
        freeze = None if layout == "broadcast" else tracks.get("breakdown")
        if layout == "broadcast":
            first = min(len(tracks["frames"])-1, round(1.5*tracks["fps"]))
            choices = range(first, len(tracks["frames"]))

            def still_score(index):
                record = tracks["frames"][index]
                spotlight = record["broadcast"]["spotlight"] or {}
                speed = record["broadcast"]["rings"].get(spotlight.get("carrier"), {}).get("speedKmh") is not None
                formation = record["broadcast"].get("formation", {})
                packing = record["broadcast"].get("passingAnalysis", {}).get("packing") or {}
                return (packing.get("alpha", 0) >= .9 and formation.get("alpha", 0) >= .8,
                        formation.get("alpha", 0) >= .8 and formation.get("highlight") is not None,
                        packing.get("alpha", 0) >= .9 and bool(record["broadcast"]["passArc"]),
                        speed, "distanceM" in spotlight, bool(record["broadcast"]["passArc"]),
                        spotlight.get("distanceM", 0))

            index = max(choices, key=still_score)
            source = at_frame(capture, tracks["frames"][index]["sourceFrame"], crop)
            if not cv2.imwrite(str(output / "frame-carrier.png"), presentations[0][0].content(source, index)):
                raise RuntimeError("Could not write frame-carrier.png.")
        if freeze:
            index = freeze["index"]
            source = at_frame(capture, tracks["frames"][index]["sourceFrame"], crop)
            for p, _ in presentations:
                name = "frame-04-freeze-square.png" if p.square else "frame-04-freeze.png"
                if not cv2.imwrite(str(output / name), p.content(source, index, freeze, zoom=1.075)):
                    raise RuntimeError(f"Could not write {name}.")
        if stills_only:
            return
        with ExitStack() as stack:
            fps = tracks["fps"]
            outputs = [(p, stack.enter_context(encoder(path, p.width, p.height, fps))) for p, path in presentations]
            if intro is not None:
                for p, stream in outputs:
                    card = p.card(intro).tobytes()
                    for _ in range(round((1.40 if freeze else 2.4)*fps)):
                        stream.write(card)
            for index, record in enumerate(tracks["frames"]):
                frame = at_frame(capture, record["sourceFrame"], crop)
                for p, stream in outputs:
                    if freeze and index == freeze["index"]:
                        hold = p.content(frame, index, freeze, zoom=1.075).tobytes()
                        for _ in range(round(freeze["duration"]*fps)):
                            stream.write(hold)
                    stream.write(p.content(frame, index).tobytes())
    finally:
        capture.release()


def render_basketball(clip, tracks, output, profile, court, *, stills_only=False):
    frames = tracks["frames"]
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        raise ValueError(f"Cannot open clip: {clip}")
    master = output / "nba-tactical-tracker.mp4"
    preview = output / "frame-basketball.png"
    title = profile.get("subtitle", "NBA  /  POSSESSION BREAKDOWN")
    options = basketball_frames(tracks, profile, court)
    best = None
    still = None
    try:
        crop = tracks.get("crop")
        if crop is not None:
            cropped_size([int(capture.get(i)) for i in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)], crop)
        with ExitStack() as stack:
            stream = None if stills_only else stack.enter_context(encoder(master, 1920, 1080, tracks["fps"]))
            for record, data in zip(frames, options):
                n = record["sourceFrame"]
                frame = at_frame(capture, n, crop)
                rendered = draw_basketball(frame, data, court, title)
                record["basketball"] = export_basketball_tracks(data)
                if stream is not None:
                    stream.write(rendered.tobytes())
                score = basketball_still_score(data)
                if best is None or score > best:
                    still, best = rendered, score
    finally:
        capture.release()
    if still is None or not cv2.imwrite(str(preview), still):
        raise RuntimeError(f"Could not write {preview}.")
    if not stills_only:
        small = output / "nba-tactical-tracker-imessage.mp4"
        max_rate = min(4_000_000, int(8_500_000*8*tracks["fps"]/len(frames)))
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(master),
            "-vf", "scale=1280:720", "-an", "-c:v", "libx264", "-preset", "medium", "-threads", "4",
            "-crf", "22", "-maxrate", str(max_rate), "-bufsize", str(min(max_rate, 2_000_000)),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(small),
        ], check=True)
        if small.stat().st_size >= 10_000_000:
            small.unlink()
            raise RuntimeError("The iMessage copy exceeded 10 MB.")
    (output / "tracks.json").write_text(json.dumps(tracks, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    args = arguments(with_render=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = args.out / "tracks.json"
    profile = json.loads(args.profile.read_text())
    court = Court(profile["teams"]) if profile.get("sport") == "basketball" else None
    if court is not None and args.layout not in (None, "broadcast"):
        raise SystemExit("Basketball only supports the broadcast layout.")
    tracks = (json.loads(dataset.read_text()) if args.reuse_tracks else
              make_tracks(args.clip, profile, dataset,
                          args.weights or args.out / "yolo11n.pt", args.imgsz, args.threads, court=court))
    if court is not None:
        if tracks.get("pitchSize") != list(court.size):
            raise SystemExit("The cached tracks were not produced for an NBA court.")
        render_basketball(args.clip, tracks, args.out, profile, court, stills_only=args.stills_only)
    else:
        render(args.clip, tracks, args.out, square=not args.no_square, stills_only=args.stills_only,
               layout=args.layout or profile.get("layout", "dashboard"), show_control=profile.get("showControl", True),
               square_focus=profile.get("squareFocus", ()), broadcast_ball=profile.get("broadcastBall", ()),
               broadcast_possession_team=profile.get("broadcastPossessionTeam"),
               broadcast_formation=profile.get("broadcastFormation"))
    print(f"Wrote deliverables to {args.out.resolve()}", flush=True)
