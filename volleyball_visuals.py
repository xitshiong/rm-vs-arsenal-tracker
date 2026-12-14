from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from volleyball_court import ATTACK_OFFSET_M, COURT_LENGTH_M, COURT_WIDTH_M, NET_Y_M


# Palette inspired by dark broadcast tactical HUD + lime pose skeletons (no AI branding)
BG_HEX = "#0d1921"
PANEL_HEX = "#11222c"
BORDER_HEX = "#213a47"
COURT_TEAL_HEX = "#156963"
COURT_SURROUND_HEX = "#0a141b"
TEXT_HEX = "#f2f7f5"
MUTED_HEX = "#8ea6ad"
LIME_HEX = "#d8ff4f"
GOLD_HEX = "#f6d84c"
BADGE_RED_HEX = "#c93852"
UCI_DOT_HEX = "#ffffff"
UCLA_DOT_HEX = "#58beff"

# Clean COCO-17 full-body skeleton (torso, arms, legs, head stem — no messy ear/eye web)
SKELETON_EDGES = [
    (5, 6),    # shoulders
    (5, 7), (7, 9),    # left arm
    (6, 8), (8, 10),   # right arm
    (5, 11), (6, 12),  # torso sides
    (11, 12),  # hips
    (11, 13), (13, 15),  # left leg
    (12, 14), (14, 16),  # right leg
]
VISIBLE_JOINTS = (0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (5, 3, 1))


@lru_cache
def _font(size, style="body"):
    root = Path("/usr/share/fonts/truetype/dejavu")
    names = {
        "bold": "DejaVuSans-Bold.ttf",
        "body": "DejaVuSans.ttf",
        "mono": "DejaVuSansMono-Bold.ttf",
    }
    for candidate in (str(root / names[style]), names[style]):
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _draw_skeleton(canvas, player, crop_xy, scale_xy, min_conf=0.28):
    """Draw crisp lime-green full-body pose skeleton with dark outline & circular joints."""
    kpts = player.get("keypoints")
    if not kpts or len(kpts) < 17:
        return
    cx0, cy0 = crop_xy
    sx, sy = scale_xy

    box = player["box"]
    bh_px = (box[3] - box[1]) * sy
    # Perspective-aware stroke sizing: bold for near players, fine & crisp for far players
    bone_w = max(2, min(4, int(round(bh_px / 52.0))))
    outline_w = bone_w + 3
    joint_r = max(3, min(5, int(round(bh_px / 44.0))))

    pts = []
    for x, y, c in kpts:
        px = (x - cx0) * sx
        py = (y - cy0) * sy
        pts.append((px, py, c))

    lime_bgr = bgr(LIME_HEX)
    outline_bgr = (14, 20, 24)
    joint_fill = (185, 255, 245)  # bright yellow-white in BGR

    # Optional neck stem from shoulder midpoint to nose/head
    if pts[0][2] >= min_conf and pts[5][2] >= min_conf and pts[6][2] >= min_conf:
        neck = (int(round((pts[5][0] + pts[6][0]) * 0.5)), int(round((pts[5][1] + pts[6][1]) * 0.5)))
        head = (int(round(pts[0][0])), int(round(pts[0][1])))
        cv2.line(canvas, neck, head, outline_bgr, outline_w, cv2.LINE_AA)
        cv2.line(canvas, neck, head, lime_bgr, bone_w, cv2.LINE_AA)

    for a, b in SKELETON_EDGES:
        if pts[a][2] >= min_conf and pts[b][2] >= min_conf:
            p1 = (int(round(pts[a][0])), int(round(pts[a][1])))
            p2 = (int(round(pts[b][0])), int(round(pts[b][1])))
            cv2.line(canvas, p1, p2, outline_bgr, outline_w, cv2.LINE_AA)
            cv2.line(canvas, p1, p2, lime_bgr, bone_w, cv2.LINE_AA)

    for idx in VISIBLE_JOINTS:
        if pts[idx][2] >= min_conf:
            center = (int(round(pts[idx][0])), int(round(pts[idx][1])))
            r = joint_r + 1 if idx == 0 else joint_r
            cv2.circle(canvas, center, r + 2, outline_bgr, -1, cv2.LINE_AA)
            cv2.circle(canvas, center, r, joint_fill, -1, cv2.LINE_AA)


def _phase_label(profile, t_sec):
    for phase in profile.get("phases", []):
        if phase["start"] <= t_sec < phase["end"]:
            return phase["label"]
    phases = profile.get("phases", [])
    return phases[-1]["label"] if phases else "Live 6v6 rally"


def draw_2d_court(canvas_bgr, rect, players, metrics, profile):
    """Draw the crisp 2D top-down teal volleyball court with trails, hull, and player dots."""
    rx, ry, rw, rh = rect
    # Outer dark surround card
    cv2.rectangle(canvas_bgr, (rx, ry), (rx + rw, ry + rh), bgr(COURT_SURROUND_HEX), -1)
    cv2.rectangle(canvas_bgr, (rx, ry), (rx + rw, ry + rh), bgr(BORDER_HEX), 2, cv2.LINE_AA)

    # Inner regulation 9m x 18m court rectangle (aspect 1:2) with generous surround for servers
    pad_x = 58
    pad_top = 42
    pad_bot = 52
    avail_w = rw - 2 * pad_x
    avail_h = rh - pad_top - pad_bot
    scale = min(avail_w / COURT_WIDTH_M, avail_h / COURT_LENGTH_M)
    cw = int(round(COURT_WIDTH_M * scale))
    ch = int(round(COURT_LENGTH_M * scale))
    cx0 = rx + (rw - cw) // 2
    cy0 = ry + pad_top + (avail_h - ch) // 2

    def to_px(mx, my):
        return (int(round(cx0 + mx * scale)), int(round(cy0 + my * scale)))

    # Teal court fill
    cv2.rectangle(canvas_bgr, to_px(0, 0), to_px(COURT_WIDTH_M, COURT_LENGTH_M), bgr(COURT_TEAL_HEX), -1)

    # Subtle attack-zone shading on both sides of the net
    zone_overlay = canvas_bgr.copy()
    cv2.rectangle(
        zone_overlay,
        to_px(0, NET_Y_M - ATTACK_OFFSET_M),
        to_px(COURT_WIDTH_M, NET_Y_M + ATTACK_OFFSET_M),
        (115, 130, 32),
        -1,
    )
    cv2.addWeighted(zone_overlay, 0.16, canvas_bgr, 0.84, 0, dst=canvas_bgr)

    # Defensive coverage convex hull on near half (UCI)
    hull = metrics.get("nearHull") or []
    if len(hull) >= 3:
        hull_px = np.array([to_px(x, y) for x, y in hull], dtype=np.int32)
        hull_layer = canvas_bgr.copy()
        cv2.fillConvexPoly(hull_layer, hull_px, bgr(LIME_HEX), cv2.LINE_AA)
        cv2.addWeighted(hull_layer, 0.14, canvas_bgr, 0.86, 0, dst=canvas_bgr)
        cv2.polylines(canvas_bgr, [hull_px], True, bgr(LIME_HEX), 2, cv2.LINE_AA)

    # Crisp white court lines
    white = (242, 247, 245)
    cv2.rectangle(canvas_bgr, to_px(0, 0), to_px(COURT_WIDTH_M, COURT_LENGTH_M), white, 3, cv2.LINE_AA)
    cv2.line(canvas_bgr, to_px(0, NET_Y_M - ATTACK_OFFSET_M), to_px(COURT_WIDTH_M, NET_Y_M - ATTACK_OFFSET_M), white, 2, cv2.LINE_AA)
    cv2.line(canvas_bgr, to_px(0, NET_Y_M + ATTACK_OFFSET_M), to_px(COURT_WIDTH_M, NET_Y_M + ATTACK_OFFSET_M), white, 2, cv2.LINE_AA)

    # Bold yellow net line extending slightly past sidelines (like real net posts)
    net_y = to_px(0, NET_Y_M)[1]
    cv2.line(canvas_bgr, (cx0 - 12, net_y), (cx0 + cw + 12, net_y), bgr(GOLD_HEX), 5, cv2.LINE_AA)
    cv2.circle(canvas_bgr, (cx0 - 12, net_y), 5, bgr(GOLD_HEX), -1, cv2.LINE_AA)
    cv2.circle(canvas_bgr, (cx0 + cw + 12, net_y), 5, bgr(GOLD_HEX), -1, cv2.LINE_AA)

    # Smooth motion trails
    for player in players:
        trail = player.get("trail") or []
        if len(trail) < 2:
            continue
        dot_hex = UCI_DOT_HEX if player["team"] == "near" else UCLA_DOT_HEX
        color = bgr(dot_hex)
        n = len(trail)
        for i in range(1, n):
            alpha = (i / n) * 0.45
            p1 = to_px(trail[i - 1][0], trail[i - 1][1])
            p2 = to_px(trail[i][0], trail[i][1])
            seg = canvas_bgr.copy()
            cv2.line(seg, p1, p2, color, 2, cv2.LINE_AA)
            cv2.addWeighted(seg, alpha, canvas_bgr, 1.0 - alpha, 0, dst=canvas_bgr)

    # Crisp circular player dots with dark outline (and lime ring on airborne jump)
    for player in players:
        if not player.get("court"):
            continue
        px, py = to_px(player["court"][0], player["court"][1])
        px = int(np.clip(px, rx + 14, rx + rw - 14))
        py = int(np.clip(py, ry + 14, ry + rh - 14))
        dot_color = bgr(UCI_DOT_HEX if player["team"] == "near" else UCLA_DOT_HEX)
        if player.get("jumpCm", 0.0) >= 24.0:
            cv2.circle(canvas_bgr, (px, py), 18, bgr(LIME_HEX), 2, cv2.LINE_AA)
        cv2.circle(canvas_bgr, (px, py), 12, (12, 19, 24), -1, cv2.LINE_AA)
        cv2.circle(canvas_bgr, (px, py), 9, dot_color, -1, cv2.LINE_AA)

    return (cx0, cy0, cw, ch)


class VolleyballRenderer:
    """Renders LinkedIn-ready 1080x1350 (4:5) volleyball pose + 2D court tracker frames."""

    def __init__(self, tracks, width=1080, height=1350):
        self.tracks = tracks
        self.profile = tracks["profile"]
        self.width = width
        self.height = height
        self.video_h = 612  # Top 16:9-ish broadcast window
        # Pre-compute bottom gradient mask for seamless transition into HUD
        grad = np.linspace(0.0, 1.0, 96, dtype=np.float32)[:, None, None]
        self._grad_alpha = grad
        self._bg_bgr = np.full((96, width, 3), bgr(BG_HEX), dtype=np.uint8)
        self._peak_jump_seen = 0.0

    def render_frame(self, source_bgr, frame_index):
        record = self.tracks["frames"][frame_index]
        players = record["players"]
        metrics = record["metrics"]
        t_sec = record["time"]

        self._peak_jump_seen = max(self._peak_jump_seen, float(metrics.get("peakJumpCm", 0.0)))

        canvas = np.full((self.height, self.width, 3), bgr(BG_HEX), dtype=np.uint8)

        # 1. Crop & place broadcast court video in top pane (keeping full court + scoreboard)
        src_h, src_w = source_bgr.shape[:2]
        # Clean 16:9-ish crop focusing on court + scoreboard with zero distortion
        crop_x, crop_y = 90, 32
        crop_w = min(src_w - crop_x, 1740)
        crop_h = min(src_h - crop_y, 986)
        cropped = source_bgr[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]
        resized = cv2.resize(cropped, (self.width, self.video_h), interpolation=cv2.INTER_AREA)

        sx = self.width / float(crop_w)
        sy = self.video_h / float(crop_h)

        # 2. Draw crisp lime full-body pose skeletons (far players first so near players layer cleanly)
        ordered = sorted(players, key=lambda p: p["court"][1] if p.get("court") else 0.0)
        for player in ordered:
            _draw_skeleton(resized, player, (crop_x, crop_y), (sx, sy))

        # Blend bottom 96px of broadcast pane smoothly into dark slate HUD
        band = resized[self.video_h - 96:self.video_h].astype(np.float32)
        blended = band * (1.0 - self._grad_alpha) + self._bg_bgr.astype(np.float32) * self._grad_alpha
        resized[self.video_h - 96:self.video_h] = np.clip(blended, 0, 255).astype(np.uint8)
        canvas[:self.video_h] = resized

        # 3. Draw 2D tactical court in right half of HUD
        court_rect = (520, 704, 512, 578)
        inner_court = draw_2d_court(canvas, court_rect, players, metrics, self.profile)

        # 4. Crisp typography & HUD chrome via Pillow
        pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)

        # Floating dark pill badge straddling bottom of video pane
        badge_text = self.profile.get("badge", "CourtScope  /  UCI vs UCLA")
        badge_font = _font(22, "bold")
        bbox = draw.textbbox((0, 0), badge_text, font=badge_font)
        bw = (bbox[2] - bbox[0]) + 36
        bh = 44
        bx, by = 48, 536
        draw.rounded_rectangle([bx, by, bx + bw, by + bh], radius=10, fill="#101d26", outline="#2a4654", width=2)
        draw.text((bx + 18, by + bh // 2), badge_text, fill=TEXT_HEX, font=badge_font, anchor="lm")

        # Main title bar
        title = self.profile.get("title", "UCI defence")
        draw.text((48, 608), title, fill=TEXT_HEX, font=_font(44, "bold"), anchor="lm")

        set_lbl = self.profile.get("setLabel", "SET 2")
        rally_lbl = self.profile.get("rallyLabel", "RALLY 4-2")
        draw.text((1032, 610), f"{set_lbl}   /   {rally_lbl}", fill=LIME_HEX, font=_font(24, "mono"), anchor="rm")

        # Full-width lime accent divider rule
        draw.rectangle([48, 654, 1032, 658], fill=LIME_HEX)

        # Left column tactical telemetry
        lx = 48
        phase_text = _phase_label(self.profile, t_sec)
        draw.text((lx, 706), phase_text, fill=GOLD_HEX, font=_font(24, "bold"), anchor="lt")

        # Big rally timer + player count
        mins = int(t_sec // 60)
        secs = t_sec % 60.0
        draw.text((lx, 756), f"{mins:02d}:{secs:04.1f}", fill=TEXT_HEX, font=_font(62, "bold"), anchor="lt")
        near_n = metrics["nearCount"]
        far_n = metrics["farCount"]
        draw.text(
            (lx, 834),
            f"{near_n + far_n} players tracked  ·  Behind baseline",
            fill=MUTED_HEX,
            font=_font(21, "body"),
            anchor="lt",
        )

        # Telemetry cards (100% geometry-derived live formation metrics)
        card_w = 432
        cards = [
            ("DEFENSIVE SPREAD", f"{metrics['spreadM']:.1f} m", min(1.0, metrics["spreadM"] / 9.0), TEXT_HEX),
            ("DEFENSIVE DEPTH", f"{metrics['depthM']:.1f} m", min(1.0, metrics["depthM"] / 9.0), TEXT_HEX),
            ("COURT COVERAGE", f"{int(metrics['coveragePct'])}%", min(1.0, metrics["coveragePct"] / 65.0), LIME_HEX),
        ]
        cy = 886
        for label, val, frac, val_color in cards:
            draw.rounded_rectangle([lx, cy, lx + card_w, cy + 84], radius=12, fill=PANEL_HEX, outline=BORDER_HEX, width=1)
            draw.text((lx + 18, cy + 16), label, fill=MUTED_HEX, font=_font(16, "mono"), anchor="lt")
            draw.text((lx + card_w - 18, cy + 14), val, fill=val_color, font=_font(26, "bold"), anchor="rt")
            # Progress bar
            bar_x1, bar_x2, bar_y = lx + 18, lx + card_w - 18, cy + 58
            draw.rounded_rectangle([bar_x1, bar_y, bar_x2, bar_y + 10], radius=5, fill="#1a313d")
            fill_w = max(8, int(round((bar_x2 - bar_x1) * frac)))
            draw.rounded_rectangle([bar_x1, bar_y, bar_x1 + fill_w, bar_y + 10], radius=5, fill=LIME_HEX if val_color == LIME_HEX else "#58beff")
            cy += 102

        # Iconic "6 ON 6" badge at bottom-left (inspired by reference reel)
        by_6 = 1212
        draw.text((lx, by_6 + 34), "6 ON", fill=TEXT_HEX, font=_font(50, "bold"), anchor="lm")
        draw.rounded_rectangle([lx + 150, by_6 + 2, lx + 216, by_6 + 68], radius=12, fill=BADGE_RED_HEX)
        draw.text((lx + 183, by_6 + 36), "6", fill=TEXT_HEX, font=_font(48, "bold"), anchor="mm")

        # Court labels cleanly placed along top/bottom edges of surround card (never overlapping dots)
        icx, icy, icw, ich = inner_court
        rx, ry, rw, rh = court_rect
        draw.text((rx + 22, ry + 20), "UCLA  (FAR)", fill=UCLA_DOT_HEX, font=_font(16, "mono"), anchor="lm")
        draw.text((rx + rw - 22, ry + 20), "9m × 18m", fill=MUTED_HEX, font=_font(15, "mono"), anchor="rm")
        draw.text((rx + 22, ry + rh - 20), "UCI  (NEAR)", fill=UCI_DOT_HEX, font=_font(16, "mono"), anchor="lm")
        draw.text((icx + icw + 22, icy + ich // 2), "NET", fill=GOLD_HEX, font=_font(15, "mono"), anchor="lm")

        # Subtle footer legend under court card
        draw.ellipse([524, 1300, 538, 1314], fill=UCI_DOT_HEX, outline="#0a141b", width=2)
        draw.text((548, 1307), "UCI (Near)", fill=MUTED_HEX, font=_font(17, "body"), anchor="lm")
        draw.ellipse([664, 1300, 678, 1314], fill=UCLA_DOT_HEX, outline="#0a141b", width=2)
        draw.text((688, 1307), "UCLA (Far)", fill=MUTED_HEX, font=_font(17, "body"), anchor="lm")
        draw.ellipse([812, 1300, 826, 1314], fill=BG_HEX, outline=LIME_HEX, width=2)
        draw.text((836, 1307), "Jump / Attack", fill=MUTED_HEX, font=_font(17, "body"), anchor="lm")

        return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
