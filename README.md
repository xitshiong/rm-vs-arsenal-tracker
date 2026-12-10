# Real Madrid vs Arsenal — AI Tactical Tracker

Turn wide-angle football highlights into an annotated broadcast and a playable top-down map. This demo uses the supplied [Real Madrid–Arsenal highlight upload](https://youtu.be/YQan8IbGZDI), not a simulation. The four excerpts are cuts from the same upload: **04:29.90–04:34.17**, **05:00.27–05:05.50**, **06:00.63–06:05.73**, and **06:31.43–06:37.27** (about 20 seconds of play).

## Fetch and run

Requires Python, FFmpeg with `libx264`, and `yt-dlp` if fetching from YouTube. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

mkdir -p outputs
yt-dlp --no-playlist -f 'bv*[height=720][ext=mp4]/bv*[height<=1080][ext=mp4]/b[height<=1080]' \
  -o outputs/charles-source.mp4 'https://youtu.be/YQan8IbGZDI'
ffmpeg -i outputs/charles-source.mp4 -an -c:v libx264 -preset ultrafast -crf 18 outputs/charles-h264.mp4

python run.py --clip outputs/charles-h264.mp4 --profile match-profile.json
```

The FFmpeg transcode makes the source readable by OpenCV builds without the download’s AV1 decoder. The first run downloads the YOLO11n checkpoint. Use `--out` for another output folder, `--no-square` to skip the square cut, and `--stills-only` to export the viewer and representative frames without encoding video. For layout-only iteration on that same clip, add `--reuse-tracks` to reuse the output directory’s existing JSON.

| Output in `outputs/` | Use |
|---|---|
| `tactical-tracker.mp4` | 1920×1080 silent H.264 demo, title card, annotated broadcast, radar, and legend |
| `tactical-tracker-square.mp4` | 1080×1080 reframed version for a feed |
| `viewer.html` | Self-contained radar: play/pause, scrub, jump to a shot, toggle teams, ball and trails |
| `tracks.json` | Frame rate, source frame numbers, shot boundaries, track IDs, boxes, estimated pitch coordinates, ball candidates and projection matrices |
| `frame-01-title.png`, `frame-02-tracker.png`, `frame-03-tracker.png` | Representative 1080p PNGs |

Footage and generated outputs are not in Git. The source link is credited in the demo. Use material you have permission to repost; source attribution does not clear broadcast rights.

## How the tracker works

1. **Detect and track:** YOLO11n on CPU detects people and sports-ball candidates. A turf and pitch-boundary filter rejects many off-pitch detections. ByteTrack associates person detections within each camera shot; IDs are not roster identities and reset across cuts. Ball candidates use confidence and short-range temporal association, not interpolation.
2. **Classify kits:** Torso HSV color scores distinguish Arsenal's red kit from Madrid's dark teal kit. Each track votes across its frames; cyan/yellow and low-confidence samples can be marked as keeper/official or unclassified. No lineup data is fed into tracking.
3. **Calibrate:** Manually selected correspondences identify painted landmarks in one keyframe of each shot. OpenCV fits a RANSAC homography from a 105×68 m pitch template, then updates it using optical flow on painted-line features and stadium texture. The bottom-center of each person box is projected onto the pitch. This is an approximate planar map of visible players only; camera pans, occlusions and airborne balls can introduce errors.

## Use another MP4

Pass the new file with `--clip` and a matching profile with `--profile`. Copy `match-profile.json`, change the credits and supported kit values (`red`, `teal`, `gray`, `white`, `blue`, `yellow`), then replace the shot ranges and anchors. Times are seconds in the **source video**; end is exclusive. Pick one wide shot per entry and avoid cuts inside an entry. Extract a reference frame, for example:

```sh
ffmpeg -ss 12.5 -i your-clip.mp4 -frames:v 1 outputs/reference.png
```

For each selected landmark, enter `[pitch_x_m, pitch_y_m, pixel_x, pixel_y]`. Use at least four well-spread non-collinear landmarks; six or more are better. Both goal lines are at x=0 and x=105, the halfway line is x=52.5, the far touchline is y=0, and the near touchline is y=68. The left penalty area’s corners are x=0 or 16.5 and y=13.84 or 54.16; mirror x on the other end. Set `referenceSize` to the resolution used to click the points and `reference` to the timestamp of that frame.

## Suggested LinkedIn caption

> I used Real Madrid vs Arsenal highlights to see how far I could get from a single broadcast camera. YOLO detects the players, ByteTrack keeps temporary IDs, and a homography turns pitch markings into a top-down tactical view. It’s not official tracking data—just a quick way to see spacing and movement the broadcast angle hides. What play would you map next?

## Checks

```sh
python -m unittest discover -s tests -v
```
