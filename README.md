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

## 3D offside replay

Freeze a selected pass frame from `tracks.json` and orbit a reconstructed pitch. The replay compares the receiver's projected foot position with the second-last visible opponent, the ball, and halfway. It marks the most goalward of those references as the active line.

For the supplied Loom clip, this example reviews Madrid's inferred cutback around 8.37 s:

```sh
python track.py --clip outputs/loom/loom.mp4 --profile loom-profile.json --out outputs/loom-var
python var_offside.py --tracks outputs/loom-var/tracks.json --profile loom-profile.json \
  --source-frame 251 --attacker 01-06 --defending-team arsenal --goal-x 0 \
  --include-defender 01-13 --out outputs/var
```

For another clip, select the original source frame at the pass, the receiver's track ID, the defending team, and the goal being attacked (`0` or `105`). Use `--include-defender` for an opponent not tagged with the defending team, such as the keeper in the example. The optional profile supplies manually checked ball waypoints; without them the replay uses the tracked ball. Use `--ball X Y` to override either with pitch coordinates in metres.

The output folder contains a 1920 × 1080 H.264 master, a separate 1280 × 720 iMessage MP4 under 10 MB, and freeze, line-alignment, and verdict PNGs. The result is an estimated **position**, not an offside call: generic figures illustrate projected feet, not measured body pose, and missing tracks, ball depth, or an incorrect pass frame can change the result.

## Caveats

- Ball detections on the Loom were unreliable. The profile interpolates hand-checked ball waypoints and limits carrier candidates to Madrid for this attack. Possession and pass timing are inferred from proximity and ball movement, not official event data.
- Speed, distance and defensive spacing are estimates from a planar homography. Camera motion, occlusion and airborne balls can distort the estimates, and players outside the camera view are not counted.
- Open lanes clear the drawn cover shadows and maintain more than 1.5 m clearance from visible defenders. Packing counts visible defenders bypassed in goalward depth, not simply everyone the pass crosses in the image.

## Credits

Showcase footage: beIN SPORTS broadcast via the supplied Loom recording. The alternate profile uses Arsenal’s official highlights. Detection and tracking use [Ultralytics YOLO11n](https://docs.ultralytics.com/models/yolo11/) and [ByteTrack](https://github.com/FoundationVision/ByteTrack); calibration uses [OpenCV](https://opencv.org/). Source footage and full renders are not included. Use footage you have permission to share.

Run the tests with `python -m unittest discover -s tests`.
