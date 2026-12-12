# Real Madrid vs Arsenal — AI Tactical Tracker

Turn football broadcast footage into a tactical view: track players, map them onto the pitch, and show how a pass moves through the defense.

![Four views of the same Madrid pass release: YOLO detections with ByteTrack IDs, calibrated pitch lines, a top-down tactical map, and the final broadcast overlay.](docs/pipeline-2x2.jpg)

*One frame, four stages. The top-down view shows Madrid’s inferred cutback across Arsenal’s tracked back line.*

## How it works

1. **Raw detection & tracking.** YOLO11n detects people and ball candidates on CPU. ByteTrack associates on-pitch person detections across frames. The IDs identify tracks, not shirt numbers; kit colors classify the teams.
2. **Pitch homography calibration.** Manually selected field landmarks align a 105 × 68 m pitch model to a reference frame. OpenCV propagates the calibration through the shot using optical flow and camera registration.
3. **2D tactical projection.** Projected player foot positions form the top-down view. Visible Arsenal tracks define the back and midfield lines; the gold arrow shows the inferred pass.
4. **Broadcast tactical overlay.** The final render adds team-colored foot rings, the carrier’s speed and nearest-defender distance, defensive spacing, cover shadows, open-lane estimates, and the pass arc and packing callout. The Loom cut plays continuously without a freeze.

## Quickstart

Use Python and FFmpeg with `libx264`. From the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
mkdir -p outputs/loom
```

Save the original [Loom recording](https://www.loom.com/share/23fa56b3f0ad4242b3463df299ebd115) as `outputs/loom/loom.mp4`, or use your own footage with a matching profile. The first run downloads YOLO11n weights.

```sh
python run.py --clip outputs/loom/loom.mp4 --profile loom-profile.json \
  --out outputs/loom-broadcast-tactics
```

This crops out the browser/player UI and exports a 1920 × 1080 MP4, a key still, and `tracks.json`. To regenerate the four-stage image:

```sh
python showcase.py --clip outputs/loom/loom.mp4 --profile loom-profile.json \
  --tracks outputs/loom-broadcast-tactics/tracks.json \
  --weights outputs/loom-broadcast-tactics/yolo11n.pt
```

The showcase uses the same weights and `--imgsz` as the tracking run. Its full-size PNG and 1080 px mobile preview go to `outputs/showcase/`.

## Use a different clip

- Pass your local MP4 via `--clip`. Copy [loom-profile.json](loom-profile.json) for the continuous broadcast view or [match-profile.json](match-profile.json) for the Arsenal goal dashboard, radar and freeze-frame example. The latter is calibrated to the [official Arsenal highlights](https://www.youtube.com/watch?v=rZKOrIiw_rg).
- Set the kit colors and shot times in source seconds. Each shot should be a continuous wide camera angle; `end` is exclusive. Set a reference timestamp and at least four well-spread, non-collinear anchors in `[pitch_x_m, pitch_y_m, pixel_x, pixel_y]` form.
- For screen recordings, set `crop` to `[x, y, width, height]` in original pixels. Set `referenceSize` and measure the anchor pixels in the **cropped** view. Update or remove clip-specific ball waypoints, possession team and formation settings.
- Use `--reuse-tracks` to rerender against the same clip and output folder without repeating detection. Use `--layout dashboard` for an offline interactive radar or `--layout footage` for full-bleed annotations with optional freeze metadata.

## NBA broadcast cut

The offline basketball mode renders the broadcast full-screen at source speed. It adds jersey tags, team-colored foot rings, and a glowing ball trail. Translucent team shapes and thin links between teammates show both formations on the floor, underneath the tracking overlays. The contest line reports the handler's distance to the nearest defender. The help arrow shows the gap to the next-nearest defender as a possible rotation, not a confirmed assignment. When configured, the shot arc follows the reviewed image-space flight from release to the rim.

The included [NBA Cup profile](nba-cup-profile.json) is calibrated to the Prime Video feed in ESPN's [Spurs–Celtics game highlights](https://www.espn.com/nba/video/_/gameId/401909456) from the December 11, 2026 final. Save the highlight reel locally as `cup-final-highlights.mp4`, then extract the calibrated excerpt and render:

```sh
mkdir -p outputs/nba
ffmpeg -ss 44.5 -i cup-final-highlights.mp4 -t 8.2 -map 0:v:0 -vf fps=30 -an \
  -c:v libx264 -preset fast -crf 16 outputs/nba/nba-cup-source.mp4
python run.py --clip outputs/nba/nba-cup-source.mp4 --profile nba-cup-profile.json \
  --out outputs/nba --imgsz 960
```

The outputs are `nba-tactical-tracker.mp4` (1080p), `nba-tactical-tracker-imessage.mp4` (720p, checked against a 10 MB limit), `frame-basketball.png`, and `tracks.json`. Each rendered frame's `basketball` record includes player IDs, source pixels and court feet, the ball in source pixels, shot arc, contest, help gap, and the spacing and passing-lane data kept off-screen. Airborne ball positions are not projected onto the floor. Footage and renders are not included.

The included profile uses reviewed `playerFeet` keyframes for its ten-player lineup, rather than detector boxes. Each row starts with the frame index relative to the shot, followed by foot positions in the configured reference image size and roster order. Between keyframes, tracks interpolate through occlusion; positions beyond the picture are not drawn. `possessionPlayer` identifies the reviewed ball handler up to the shot release. These annotations are specific to this excerpt, which cuts to other camera angles on either side.

Set the profile's `sourceSize` to the cropped source dimensions at which `broadcastBall` waypoints were measured to support rendering the same framing at other resolutions. If omitted, waypoint pixels are used as entered. Set `shotRelease` and `shotRim` in source seconds to draw the flight between those events; the arc traces the ball's apparent path in broadcast pixels, including camera motion, then fades after it reaches the rim.
Missing ball samples break the rendered arc; a `null` in `shotArc.screen` separates the runs of observations.

For another possession, use `"sport": "basketball"`, configure two teams' jersey HSV ranges and display colors, and mark at least four well-spread court anchors in feet on a reference frame. The full court is 94 × 50 ft. Optional `shortsHSV` and `accentHSV` checks help separate officials; the court boundary filters bench detections. Set `possessionTeam` for a known offense, and use `broadcastBall` (source seconds and cropped source pixels) for hand-checked ball positions where detections are unreliable. Set `shotRelease` to stop inferring a ball handler after a known release. Ball locations stay in screen space; contest and spacing estimates use projected feet, not airborne ball coordinates or off-camera players.

## Caveats

- Ball detections on the Loom were unreliable. The profile interpolates hand-checked ball waypoints and limits carrier candidates to Madrid for this attack. Possession and pass timing are inferred from proximity and ball movement, not official event data.
- Speed, distance and defensive spacing are estimates from a planar homography. Camera motion, occlusion and airborne balls can distort the estimates, and players outside the camera view are not counted.
- Open lanes clear the drawn cover shadows and maintain more than 1.5 m clearance from visible defenders. Packing counts visible defenders bypassed in goalward depth, not simply everyone the pass crosses in the image.

## Credits

Showcase footage: beIN SPORTS broadcast via the supplied Loom recording. The alternate profile uses Arsenal’s official highlights. Detection and tracking use [Ultralytics YOLO11n](https://docs.ultralytics.com/models/yolo11/) and [ByteTrack](https://github.com/FoundationVision/ByteTrack); calibration uses [OpenCV](https://opencv.org/). Source footage and full renders are not included. Use footage you have permission to share.

Run the tests with `python -m unittest discover -s tests`.
