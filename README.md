# Real Madrid vs Arsenal — AI Tactical Tracker

One goal, two angles: Mikel Merino's first-time finish for Arsenal's third against Real Madrid in the 2025 Champions League quarter-final. The [official Arsenal highlights](https://www.youtube.com/watch?v=rZKOrIiw_rg) show the buildup at **01:30.96–01:34.88** and the replay at **01:35.52–01:37.68**. The tactical freeze lands at **01:32.32**, just before Myles Lewis-Skelly releases the ball. The edited demo runs 10.56 seconds.

## Fetch and run

Requires Python, FFmpeg with `libx264`, and `yt-dlp` if fetching from YouTube. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

mkdir -p outputs
yt-dlp --no-playlist -f '137/bv[height<=1080][vcodec^=avc1]' \
  -o outputs/arsenal-official-1080.mp4 'https://www.youtube.com/watch?v=rZKOrIiw_rg'

python run.py --clip outputs/arsenal-official-1080.mp4 --profile match-profile.json --out outputs/merino
```

The download selects H.264 for OpenCV compatibility. The first run downloads the YOLO11n checkpoint. Use `--out` for another output folder, `--no-square` to skip the square cut, and `--stills-only` to export the viewer and representative frames without encoding video. For layout-only iteration on that same clip, add `--reuse-tracks` to reuse the output directory’s existing JSON.

| Output in `outputs/merino/` | Use |
|---|---|
| `tactical-tracker.mp4` | 1920×1080 silent H.264 demo, title card, annotated broadcast, radar, and legend |
| `tactical-tracker-square.mp4` | 1080×1080 LinkedIn/iMessage cut under 10 MB for this profile |
| `viewer.html` | Offline radar with playback, scrubbing and toggles for teams, ball, trails, space control and passing lanes |
| `tracks.json` | Source frame numbers, shots, boxes, pitch positions, ball candidates, homographies, control polygons, candidate lanes, trails, speeds and freeze metadata |
| `frame-01-title.png`, `frame-02-tracker.png`, `frame-03-tracker.png` | Representative 1080p PNGs |
| `frame-04-freeze.png`, `frame-04-freeze-square.png` | Tactical breakdown stills in wide and square |

Footage and generated outputs are not in Git. The source link is credited in the demo. Use material you have permission to repost; source attribution does not clear broadcast rights.

## How the tracker works

1. **Detect and track:** YOLO11n on CPU detects people and sports-ball candidates. A turf and pitch-boundary filter rejects many off-pitch detections. ByteTrack associates person detections within each camera shot; IDs are not roster identities and reset across cuts. Ball candidates use confidence and short-range temporal association, not interpolation.
2. **Classify kits:** Torso HSV color scores distinguish Arsenal's red kit from Madrid's gray kit. Each track votes across its frames; cyan/yellow and low-confidence samples can be marked as keeper/official or unclassified. No lineup data is fed into tracking.
3. **Calibrate:** Manually selected correspondences identify painted landmarks in one keyframe of each shot. OpenCV fits a RANSAC homography from a 105×68 m pitch template, then updates it using optical flow on painted-line features and stadium texture. The bottom-center of each person box is projected onto the pitch. This is an approximate planar map of visible players only; camera pans, occlusions and airborne balls can introduce errors.
4. **Compute control, lanes and speed:** Team-colored Voronoi cells show the nearest classified player to each visible patch of turf, not a probability of possession. The same cells are mapped back onto the broadcast. The nearest classified player to a detected ball is a carrier candidate only within 2.8 m; dashed lanes suggest nearby teammates based on clearance from detected opponents, not actual passes. Trails use recent track positions; km/h estimates use median position changes over a short window and are omitted without enough track history. Broadcast labels show one moving track per team to limit clutter. Replay speed is measured in video time, not real match time.
5. **Explain the goal:** The freeze time, caption and drawn arrows in the profile are editorial annotations. They explain the actual pass and Merino's movement; the live overlays do not infer player identities or tactical intent.

## Use another MP4

Pass the new file with `--clip` and a matching profile with `--profile`. Copy `match-profile.json`, change the credits and supported kit values (`red`, `teal`, `gray`, `white`, `blue`, `yellow`), then replace the shot ranges and anchors. Times are seconds in the **source video**; end is exclusive. Pick one wide shot per entry and avoid cuts inside an entry. Extract a reference frame, for example:

```sh
ffmpeg -ss 12.5 -i your-clip.mp4 -frames:v 1 outputs/reference.png
```

For each selected landmark, enter `[pitch_x_m, pitch_y_m, pixel_x, pixel_y]`. Use at least four well-spread non-collinear landmarks; six or more are better. Both goal lines are at x=0 and x=105, the halfway line is x=52.5, the far touchline is y=0, and the near touchline is y=68. The left penalty area’s corners are x=0 or 16.5 and y=13.84 or 54.16; mirror x on the other end. Set `referenceSize` to the resolution used to click the points and `reference` to the timestamp of that frame.

The `hook` and `breakdown` are optional. To add a freeze, specify `sourceTime` inside a selected shot, the hold `duration` in seconds, a short `title` and `caption`, and any `lane` or `run` arrows in `referenceSize` pixel coordinates.

For a screen recording, add a `crop` of `[x, y, width, height]` in the **original** video pixels, measured from the top left. The crop is applied before detection, calibration, and rendering, including with `--reuse-tracks`. Measure `referenceSize`, anchors, and freeze arrows in the **cropped** view; shot times stay relative to the original source.

The supplied Loom example is configured in `loom-profile.json`. Save the original recording at `outputs/loom/loom.mp4`, then run:

```sh
python run.py --clip outputs/loom/loom.mp4 --profile loom-profile.json --out outputs/loom-broadcast-tactics
```

The Loom crop removes the YouTube player UI. The default `broadcast` layout exports one full-bleed 1920×1080 MP4 and `frame-carrier.png` from the uninterrupted wide buildup and Madrid goal (**00:03.65–00:12.74**). The team-colored foot rings start on frame one; the cut also shows a carrier tag and speed, distance to the nearest opposing track, a fading ball trail, and a pass arc. This layout requires consecutive frames from one shot and ignores freeze metadata.

Carrier and pass are estimates. A carrier needs repeated proximity to the projected ball; a pass needs a transition between distinct same-team carriers and observed ball movement in between. Speed and distance use projected positions, not official telemetry. For the Loom, YOLO often missed the match ball or locked onto other objects, so `broadcastBall` supplies visually checked ball waypoints as `[source seconds, cropped pixel x, cropped pixel y]`, interpolated between samples. The supplied `broadcastPossessionTeam` limits carrier candidates to Madrid for this attack so that a nearby defender is not treated as receiving the pass. Without these optional settings, the layout uses detected ball positions and considers both teams.

The optional `broadcastFormation` setting names the defending `team` (`arsenal` or `madrid`) and its `goalX` (0 or 105 in pitch metres). It adds smoothed back and midfield lines from visible tracks, their typical depth separation across the shared lateral span, and the width of the visible back line. During the pass, it highlights the widest lateral gap between adjacent back-line tracks; that is not necessarily the path of the ball. It does not infer a full team formation or draw a line when the visible players do not support it. Remove the setting to disable the overlay.

Set `showPassingAnalysis: true` inside `broadcastFormation` to show up to two pressing defenders’ cover shadows and up to two open teammate options. An open lane clears the displayed shadows and stays more than 1.5 m from tracked defenders. The pass callout counts only visible defenders whose depth at release was between the pass endpoints, and only for a pass moving toward their goal. Crossing a drawn line in the other direction is called a cutback, not a goalward line break. These are geometric estimates, not official event data.

To export the four-stage pass-release showcase once tracking is complete:

```sh
python showcase.py --clip outputs/loom/loom.mp4 --profile loom-profile.json \
  --tracks outputs/loom-broadcast-tactics/tracks.json --weights outputs/loom-broadcast-tactics/yolo11n.pt
```

Use the same weights and `--imgsz` as the tracking run. The script replays YOLO and ByteTrack through the inferred release frame to recover raw boxes and their actual tracker assignments, then writes `outputs/showcase/pipeline-2x2.png` and a 1080 px mobile preview.

`--layout footage` restores the older full-bleed tracking annotations and freeze, or use `--layout dashboard` for the panels and radar. Set `squareFocus` to `[source seconds, horizontal fraction]` keyframes to pan the square crop in footage mode. The Loom profile's `showControl: false` hides Voronoi fills in either older layout.

## Suggested LinkedIn caption

> The pass before Merino made it 3–0: Lewis-Skelly draws pressure, Merino finds the pocket, and one touch does the rest. I built a tracker to show what the broadcast angle hides—who's closest to each patch of turf, how players move, and which passing lanes open. It runs on the broadcast alone: YOLO, ByteTrack and a pitch homography, not official tracking data. What goal should I map next?

## Checks

```sh
python -m unittest discover -s tests -v
```
