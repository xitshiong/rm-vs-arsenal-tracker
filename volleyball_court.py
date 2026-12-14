import cv2
import numpy as np


COURT_WIDTH_M = 9.0
COURT_LENGTH_M = 18.0
NET_Y_M = 9.0
ATTACK_OFFSET_M = 3.0


def court_lines():
    """Return regulation 9m x 18m volleyball court line segments."""
    return [
        ((0.0, 0.0), (COURT_WIDTH_M, 0.0)),
        ((0.0, NET_Y_M - ATTACK_OFFSET_M), (COURT_WIDTH_M, NET_Y_M - ATTACK_OFFSET_M)),
        ((0.0, NET_Y_M), (COURT_WIDTH_M, NET_Y_M)),
        ((0.0, NET_Y_M + ATTACK_OFFSET_M), (COURT_WIDTH_M, NET_Y_M + ATTACK_OFFSET_M)),
        ((0.0, COURT_LENGTH_M), (COURT_WIDTH_M, COURT_LENGTH_M)),
        ((0.0, 0.0), (0.0, COURT_LENGTH_M)),
        ((COURT_WIDTH_M, 0.0), (COURT_WIDTH_M, COURT_LENGTH_M)),
    ]


def build_homography(anchors, frame_size=None, reference_size=None):
    """Compute (court_to_img, img_to_court) 3x3 homography matrices from anchors.

    Each anchor is [court_x_m, court_y_m, pixel_x, pixel_y].
    """
    if len(anchors) < 4:
        raise ValueError("At least four court calibration anchors are required.")
    arr = np.asarray(anchors, dtype=np.float64)
    court_pts = arr[:, :2].astype(np.float32)
    img_pts = arr[:, 2:4].astype(np.float32)
    if frame_size is not None and reference_size is not None:
        scale = np.asarray(frame_size, dtype=np.float32) / np.asarray(reference_size, dtype=np.float32)
        img_pts = img_pts * scale
    h_court_to_img, _ = cv2.findHomography(court_pts, img_pts)
    h_img_to_court, _ = cv2.findHomography(img_pts, court_pts)
    if h_court_to_img is None or h_img_to_court is None:
        raise ValueError("Could not compute volleyball court homography from anchors.")
    return h_court_to_img, h_img_to_court


def project_points(points, homography):
    """Project an (N, 2) array of points through a 3x3 homography."""
    pts = np.asarray(points, dtype=np.float32)
    if pts.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    single = pts.ndim == 1
    if single:
        pts = pts.reshape(1, 2)
    projected = cv2.perspectiveTransform(pts.reshape(1, -1, 2), np.asarray(homography, dtype=np.float64))[0]
    return projected[0] if single else projected


def is_on_court(cx, cy):
    """Return True if projected court coordinates belong to an active player, not bench or officials."""
    if not (np.isfinite(cx) and np.isfinite(cy)):
        return False
    # Exclude near-left line judge standing outside the left sideline near the baseline
    if cx < -0.15 and cy > 15.0:
        return False
    in_near = (-1.6 <= cx <= COURT_WIDTH_M + 1.8) and (8.4 <= cy <= COURT_LENGTH_M + 2.4)
    in_far = (-0.45 <= cx <= COURT_WIDTH_M + 0.45) and (-2.4 <= cy < 8.4)
    return in_near or in_far


def jersey_is_sky_blue(frame, box):
    """Check upper-torso HSV pixels to detect UCLA's sky-blue kit near the net."""
    if frame is None:
        return False
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 12:
        return False
    tx1 = max(0, int(round(x1 + bw * 0.22)))
    tx2 = min(w, int(round(x2 - bw * 0.22)))
    ty1 = max(0, int(round(y1 + bh * 0.18)))
    ty2 = min(h, int(round(y1 + bh * 0.52)))
    if tx2 <= tx1 or ty2 <= ty1:
        return False
    patch = cv2.cvtColor(frame[ty1:ty2, tx1:tx2], cv2.COLOR_BGR2HSV)
    hue = patch[:, :, 0]
    sat = patch[:, :, 1]
    val = patch[:, :, 2]
    sky_mask = (hue >= 92) & (hue <= 118) & (sat >= 70) & (val >= 75)
    return float(np.mean(sky_mask)) >= 0.22


def classify_team(cx, cy, frame=None, box=None):
    """Classify player as 'near' or 'far' using net side + net-zone jersey disambiguation."""
    if cy >= 9.9:
        return "near"
    if cy <= 8.1:
        return "far"
    if frame is not None and box is not None and jersey_is_sky_blue(frame, box):
        return "far"
    return "near" if cy >= NET_Y_M else "far"


def clamp_to_court_view(cx, cy, margin_x=1.2, margin_y=2.0):
    """Clamp coordinates for clean 2D tactical court rendering."""
    return (
        float(np.clip(cx, -margin_x, COURT_WIDTH_M + margin_x)),
        float(np.clip(cy, -1.0, COURT_LENGTH_M + margin_y)),
    )


def compute_court_metrics(players):
    """Compute live tactical metrics for the near-side defensive formation."""
    near_pts = np.array(
        [p["court"] for p in players if p["team"] == "near" and p.get("court") is not None],
        dtype=np.float32,
    )
    far_pts = np.array(
        [p["court"] for p in players if p["team"] == "far" and p.get("court") is not None],
        dtype=np.float32,
    )

    spread_m = 0.0
    depth_m = 0.0
    coverage_area_m2 = 0.0
    coverage_pct = 0.0
    hull_pts = []

    if len(near_pts) >= 2:
        spread_m = float(np.clip(np.ptp(near_pts[:, 0]), 0.0, COURT_WIDTH_M + 1.5))
        depth_m = float(np.clip(np.ptp(near_pts[:, 1]), 0.0, NET_Y_M + 2.0))
    if len(near_pts) >= 3:
        hull = cv2.convexHull(near_pts)
        coverage_area_m2 = float(cv2.contourArea(hull))
        half_court_area = COURT_WIDTH_M * NET_Y_M  # 81 m^2
        coverage_pct = float(np.clip(100.0 * coverage_area_m2 / half_court_area, 0.0, 99.0))
        hull_pts = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in hull[:, 0, :]]

    peak_jump_cm = max((float(p.get("jumpCm", 0.0)) for p in players), default=0.0)
    return {
        "nearCount": int(len(near_pts)),
        "farCount": int(len(far_pts)),
        "spreadM": round(spread_m, 1),
        "depthM": round(depth_m, 1),
        "coverageAreaM2": round(coverage_area_m2, 1),
        "coveragePct": round(coverage_pct, 0),
        "peakJumpCm": round(peak_jump_cm, 0),
        "nearHull": hull_pts,
    }
