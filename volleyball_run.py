import argparse
import json
import subprocess
from pathlib import Path

import cv2

from run import encoder
from volleyball_track import load_tracks, save_tracks, track_volleyball_clip
from volleyball_visuals import VolleyballRenderer


def transcode_imessage(master_path, output_path, max_mb=9.2):
    """Transcode master MP4 into a crisp, under-10MB iMessage-compatible H.264 MP4."""
    master_path = Path(master_path)
    output_path = Path(output_path)
    if master_path.stat().st_size <= max_mb * 1024 * 1024:
        # Still run faststart/baseline-friendly H.264 encode at 720p width for universal iMessage playback
        pass

    probe = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(master_path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    duration = max(1.0, float(probe.stdout.strip()))
    # Target ~6.5 MB (safely below 10 MB ceiling)
    target_kbps = min(3800, int((6.5 * 8192) / duration))

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(master_path),
        "-vf", "scale=720:900:flags=lanczos",
        "-an",
        "-c:v", "libx264", "-profile:v", "high", "-level", "4.0",
        "-preset", "medium", "-b:v", f"{target_kbps}k",
        "-maxrate", f"{int(target_kbps * 1.25)}k", "-bufsize", f"{target_kbps * 2}k",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return output_path


def render_volleyball_video(clip_path, tracks, output_dir, *, width=1080, height=1350):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    master_path = output_dir / "volleyball-tracker-1080p.mp4"
    imessage_path = output_dir / "volleyball-tracker-imessage.mp4"

    capture = cv2.VideoCapture(str(clip_path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open clip: {clip_path}")

    renderer = VolleyballRenderer(tracks, width=width, height=height)
    total = len(tracks["frames"])
    key_indices = {
        int(total * 0.12): "frame-key-01.png",
        int(total * 0.45): "frame-key-02.png",
        int(total * 0.78): "frame-key-03.png",
    }

    try:
        with encoder(master_path, width, height, tracks["fps"]) as pipe:
            for i in range(total):
                ok, frame = capture.read()
                if not ok:
                    break
                rendered = renderer.render_frame(frame, i)
                pipe.write(rendered.tobytes())
                if i in key_indices:
                    cv2.imwrite(str(output_dir / key_indices[i]), rendered)
    finally:
        capture.release()

    transcode_imessage(master_path, imessage_path)
    return master_path, imessage_path


def parse_args():
    parser = argparse.ArgumentParser(description="Build LinkedIn-ready volleyball pose & 2D court tracker video.")
    parser.add_argument("--clip", required=True, help="Path to behind-the-baseline volleyball rally MP4.")
    parser.add_argument("--profile", default="volleyball-profile.json", help="Court calibration & HUD profile JSON.")
    parser.add_argument("--out", default="outputs/volleyball/render", help="Output directory.")
    parser.add_argument("--weights", default="outputs/volleyball/yolo11s-pose.pt", help="YOLO pose weights path.")
    parser.add_argument("--imgsz", type=int, default=1280, help="Pose inference size.")
    parser.add_argument("--conf", type=float, default=0.14, help="Pose detection confidence threshold.")
    parser.add_argument("--reuse-tracks", action="store_true", help="Reuse existing volleyball_tracks.json.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on processed frames.")
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = out_dir / "volleyball_tracks.json"
    profile = json.loads(Path(args.profile).read_text())

    if args.reuse_tracks and tracks_path.exists():
        tracks = load_tracks(tracks_path)
        tracks["profile"] = profile
    else:
        tracks = track_volleyball_clip(
            args.clip,
            profile,
            args.weights,
            imgsz=args.imgsz,
            conf=args.conf,
            max_frames=args.max_frames,
        )
        save_tracks(tracks, tracks_path)

    master_path, imessage_path = render_volleyball_video(args.clip, tracks, out_dir)
    print(f"Master 1080p MP4:  {master_path} ({master_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"iMessage MP4:      {imessage_path} ({imessage_path.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
