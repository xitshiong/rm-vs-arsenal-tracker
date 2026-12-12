from functools import lru_cache
from pathlib import Path
from textwrap import wrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pitch import pitch_lines, project


BG = "#0d1518"
PANEL = "#142124"
LINE = "#2a3b3d"
TEXT = "#f0f5ee"
MUTED = "#a8bab7"
ACCENT = "#ccf985"
COLORS = {"arsenal": "#ff687b", "madrid": "#d9e3ff", "other": "#75d6e2",
          "unknown": "#9daaa7", "ball": "#ffe77a"}
CONTROL = {"arsenal": "#ee4465", "madrid": "#7da3fe"}
TEAMS = {"arsenal": "Arsenal", "madrid": "Real Madrid", "other": "Keeper / official",
         "unknown": "Unclassified", "ball": "Ball candidate"}


def bgr(color):
    return tuple(int(color[i:i+2], 16) for i in (5, 3, 1))


@lru_cache
def font(size, style):
    root = Path("/usr/share/fonts/truetype/dejavu")
    names = {"bold": "DejaVuSans-Bold.ttf", "body": "DejaVuSans.ttf", "mono": "DejaVuSansMono.ttf"}
    for path in (str(root / names[style]), names[style]):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(draw, pos, label, size, color=TEXT, style="body", anchor="lt"):
    draw.text(pos, label, fill=color, font=font(size, style), anchor=anchor)


def to_bgr(image):
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def round_xy(point):
    return tuple(round(float(v)) for v in point)


def draw_control(image, data, transform, opacity):
    if not data.get("control"):
        return
    overlay = image.copy()
    for cell in data["control"]:
        points = np.asarray(transform(cell["polygon"]))
        if np.all(np.isfinite(points)) and np.max(np.abs(points)) < 32767:
            points = np.rint(points).astype(np.int32)
            color = bgr(CONTROL[cell["team"]])
            cv2.fillConvexPoly(overlay, points, color, cv2.LINE_AA)
            cv2.polylines(overlay, [points], True, bgr(COLORS[cell["team"]]), 2, cv2.LINE_AA)
    cv2.addWeighted(overlay, opacity, image, 1-opacity, 0, dst=image)


def draw_lane(image, a, b, color, width):
    a, b = np.asarray(a), np.asarray(b)
    if not np.all(np.isfinite((a,b))) or np.max(np.abs((a,b))) > 32767:
        return
    length = np.linalg.norm(b-a)
    if length < 2:
        return
    steps = max(1, int(length / (width*5)))
    for i in range(steps):
        start = a+(b-a)*(i/steps)
        stop = a+(b-a)*((i+.65)/steps)
        cv2.line(image, round_xy(start), round_xy(stop), (12,17,18), width+3, cv2.LINE_AA)
        cv2.line(image, round_xy(start), round_xy(stop), color, width, cv2.LINE_AA)
    cv2.circle(image, round_xy(b), width+3, color, 2, cv2.LINE_AA)


def breakdown_arrows(image, freeze, reference_size):
    size = np.array(image.shape[1::-1])
    for arrow in freeze.get("arrows", []):
        a, b = [round_xy(np.asarray(arrow[k])*size/reference_size) for k in ("from", "to")]
        width = max(3, round(size[0]/320))
        if arrow["kind"] == "lane":
            draw_lane(image, a, b, bgr(COLORS["ball"]), width)
        else:
            cv2.arrowedLine(image, a, b, (14,20,21), width+4, cv2.LINE_AA, tipLength=.34)
            cv2.arrowedLine(image, a, b, bgr(ACCENT), width, cv2.LINE_AA, tipLength=.34)


def draw_annotations(frame, data, freeze=None, reference_size=None, zoom=1, *,
                     show_control=True, show_pitch_lines=True):
    scale = frame.shape[1] / 1280
    out = frame.copy()
    if freeze:
        monochrome = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        cv2.addWeighted(out, .46, monochrome, .54, -9, dst=out)
    if data["projection"] is not None:
        h = np.asarray(data["projection"])
        if show_control:
            draw_control(out, data, lambda points: project(h, points), .28 if freeze else .22)
        if show_pitch_lines:
            overlay = out.copy()
            for line in pitch_lines():
                points = project(h, line)
                if not np.all(np.isfinite(points)) or np.max(np.abs(points)) > 100_000:
                    continue
                cv2.polylines(overlay, [np.rint(points).astype(np.int32)], False, bgr(ACCENT), 2, cv2.LINE_AA)
            cv2.addWeighted(overlay, .48, out, .52, 0, dst=out)
        if not freeze:
            for player in data["people"]:
                trail = player.get("trail", [])
                if player["team"] in CONTROL and len(trail) >= 2 and (player.get("speedKmh") or 0) >= 4:
                    path = project(h, trail)
                    color = bgr(COLORS[player["team"]])
                    if np.all(np.isfinite(path)) and np.max(np.abs(path)) < 32767:
                        cv2.polylines(out, [np.rint(path).astype(np.int32)], False, color, max(2, round(scale*1.7)), cv2.LINE_AA)
            for lane in data.get("lanes", []):
                a, b = project(h, [lane["start"], lane["end"]])
                draw_lane(out, a, b, bgr(COLORS["ball"]), max(2, round(scale*2)))
    if freeze:
        breakdown_arrows(out, freeze, reference_size)
        height, width = out.shape[:2]
        dx, dy = round(width*(1-1/zoom)/2), round(height*(1-1/zoom)/2)
        return out[dy:height-dy, dx:width-dx]
    speeds = set()
    for team in CONTROL:
        options = [p for p in data["people"] if p["team"] == team and (p.get("speedKmh") or 0) >= 4]
        if options:
            speeds.add(max(options, key=lambda p: p["speedKmh"])["id"])
    for player in data["people"]:
        x, y, u, v = map(round, player["box"])
        color = bgr(COLORS[player["team"]])
        length = max(4, min(9, (u-x)//3))
        for a, b, sx, sy in [(x,y,1,1),(u,y,-1,1),(x,v,1,-1),(u,v,-1,-1)]:
            for endpoint in [(a+sx*length,b),(a,b+sy*length)]:
                cv2.line(out, (a,b), endpoint, (21, 29, 31), 3, cv2.LINE_AA)
                cv2.line(out, (a,b), endpoint, color, 1, cv2.LINE_AA)
        cv2.ellipse(out, ((x+u)//2,v), (max(5, (u-x)//2), 3), 0, 0, 360, color, 1, cv2.LINE_AA)
        label = (f"{player['speedKmh']:.0f} km/h" if player["id"] in speeds else player["id"].split("-")[-1])
        fontsize = (.49 if player["id"] in speeds else .39)*scale
        thickness = max(1, round(scale))
        (lw,lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fontsize, thickness)
        cy = max(lh+8, y-2)
        lx = max(0, min(x, out.shape[1]-lw-9))
        cv2.rectangle(out, (lx,cy-lh-7), (lx+lw+8,cy), (20,28,30), -1)
        cv2.putText(out, label, (lx+4,cy-4), cv2.FONT_HERSHEY_SIMPLEX, fontsize, color, thickness, cv2.LINE_AA)
    if data["ball"]:
        center = round_xy(data["ball"]["screen"])
        cv2.circle(out, center, 8, (14, 22, 25), 3, cv2.LINE_AA)
        cv2.circle(out, center, 8, bgr(COLORS["ball"]), 2, cv2.LINE_AA)
    return out


def draw_radar(data, width, height, *, show_control=True):
    out = np.full((height, width, 3), bgr("#112221"), np.uint8)
    scale = min((width-28)/105, (height-25)/68)
    x0, y0 = (width-105*scale)/2, (height-68*scale)/2

    def xy(point):
        return round_xy((x0+point[0]*scale, y0+point[1]*scale))

    for x in range(0, 105, 15):
        cv2.rectangle(out, xy((x,0)), xy((x+15,68)), bgr("#172d29" if x//15%2 else "#1a332d"), -1)
    if show_control:
        draw_control(out, data, lambda points: [xy(p) for p in points], .53)
    for line in pitch_lines():
        cv2.polylines(out, [np.array([xy(p) for p in line])], False, bgr("#5c8071"), 1, cv2.LINE_AA)
    if show_control:
        for lane in data.get("lanes", []):
            draw_lane(out, xy(lane["start"]), xy(lane["end"]), bgr(COLORS["ball"]), 1)
    for player in data["people"]:
        if player["pitch"] is None:
            continue
        color = bgr(COLORS[player["team"]])
        trail = player.get("trail", [])
        if len(trail) > 1:
            cv2.polylines(out, [np.array([xy(p) for p in trail])], False, color, 2, cv2.LINE_AA)
        location = xy(player["pitch"])
        cv2.circle(out, location, 6, bgr(BG), -1, cv2.LINE_AA)
        cv2.circle(out, location, 4, color, -1, cv2.LINE_AA)
    if show_control and data["ball"]:
        point = data["ball"]["pitch"]
        if 0 <= point[0] <= 105 and 0 <= point[1] <= 68:
            cv2.circle(out, xy(point), 4, bgr(COLORS["ball"]), -1, cv2.LINE_AA)
    return out


def blit(canvas, content, box):
    x, y, w, h = box
    fh, fw = content.shape[:2]
    scale = min(w/fw, h/fh)
    rw, rh = round(fw*scale), round(fh*scale)
    x += (w-rw)//2
    y += (h-rh)//2
    canvas[y:y+rh, x:x+rw] = cv2.resize(content, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)


def fill_frame_bounds(iw, ih, width, height, focus=.5, zoom=1):
    scale = max(width/iw, height/ih)*zoom
    w, h = round(width/scale), round(height/scale)
    x = max(0, min(iw-w, round(iw*focus-w/2)))
    y = (ih-h)//2
    return x, y, w, h


def fill_frame(image, width, height, focus=.5, zoom=1):
    ih, iw = image.shape[:2]
    x, y, w, h = fill_frame_bounds(iw, ih, width, height, focus, zoom)
    return cv2.resize(image[y:y+h, x:x+w], (width, height),
                      interpolation=cv2.INTER_AREA if max(width/iw, height/ih)*zoom < 1 else cv2.INTER_LINEAR)


def broadcast_label(image, anchor, label, color, *, scale, below=False, occupied=None):
    face = cv2.FONT_HERSHEY_DUPLEX
    weight = max(1, round(scale*2))
    (w, h), descent = cv2.getTextSize(label, face, scale, weight)
    pad = round(scale*12)
    x, y = map(round, anchor)
    width, height = w+2*pad, h+descent+2*pad
    inset = max(2, (image.shape[1]-round(image.shape[0]*16/9))//2+8)
    sign = 1 if below else -1
    for dx, dy in ((0, 0), (0, sign*height), (0, -sign*height),
                   (-width//2, sign*height), (width//2, sign*height), (0, 2*sign*height)):
        left = max(inset, min(image.shape[1]-width-inset, x+dx-width//2))
        top = max(2, min(image.shape[0]-height-2, y+dy-(0 if below else height)))
        box = (left, top, left+width, top+height)
        if occupied is None or not any(left < r+4 and l < box[2]+4 and top < b+4 and t < box[3]+4
                                       for l, t, r, b in occupied):
            break
    else:
        return
    if occupied is not None:
        occupied.append(box)
    cv2.rectangle(image, (left, top), (left+w+2*pad, top+h+descent+2*pad), (24, 32, 29), -1)
    cv2.line(image, (left, top), (left, top+h+descent+2*pad), color, weight+1, cv2.LINE_AA)
    cv2.putText(image, label, (left+pad, top+pad+h), face, scale, (246, 251, 248), weight, cv2.LINE_AA)


def draw_formation(image, glow_layer, formation, scale, occupied=None):
    matrix, alpha = formation["projection"], formation["alpha"]
    back = bgr("#ff8495")
    mid = bgr("#ffd0d4")
    highlight = bgr("#ffb56e")

    def pixels(points):
        return np.rint(project(matrix, points)).astype(np.int32)

    band = image.copy()
    cv2.fillPoly(band, [pixels(formation["band"])], back, cv2.LINE_AA)
    cv2.addWeighted(band, .12*alpha, image, 1-.12*alpha, 0, dst=image)

    overlay = image.copy()
    for key, color, weight in (("midfield", mid, 1.7), ("back", back, 2.5)):
        path = pixels(formation[key])
        cv2.polylines(glow_layer, [path], False, tuple(round(c*.48*alpha) for c in color),
                      max(2, round((weight+4)*scale)), cv2.LINE_AA)
        cv2.polylines(overlay, [path], False, (56, 47, 86), max(2, round((weight+3)*scale)), cv2.LINE_AA)
        cv2.polylines(overlay, [path], False, color, max(1, round(weight*scale)), cv2.LINE_AA)
    far_end = pixels(formation["back"][:1])[0]
    broadcast_label(overlay, (far_end[0]+24*scale, far_end[1]-9*scale),
                    f"BACK WIDTH  {formation['widthM']:.0f} m", back, scale=.48*scale, occupied=occupied)
    gap_at = pixels([formation["gapAt"]])[0]
    broadcast_label(overlay, (gap_at[0]+32*scale, gap_at[1]+5*scale),
                    f"{formation['gapM']:.1f} m GAP", mid, scale=.45*scale, below=True, occupied=occupied)
    if formation["highlight"] is not None:
        a, b = pixels(formation["highlight"])
        glow = overlay.copy()
        cv2.line(glow, a, b, (46, 83, 171), max(3, round(9*scale)), cv2.LINE_AA)
        cv2.line(glow, a, b, highlight, max(2, round(4*scale)), cv2.LINE_AA)
        strength = formation["highlightAlpha"]
        cv2.addWeighted(glow, strength, overlay, 1-strength, 0, dst=overlay)
    cv2.addWeighted(overlay, alpha*.88, image, 1-alpha*.88, 0, dst=image)


def draw_passing_options(image, projection, analysis, scale):
    for polygon, alpha in analysis["shadows"]:
        points = np.rint(project(projection, polygon)).astype(np.int32)
        layer = image.copy()
        cv2.fillPoly(layer, [points], bgr("#f68695"), cv2.LINE_AA)
        cv2.polylines(layer, [points], True, bgr("#ffc5cb"), max(1, round(scale)), cv2.LINE_AA)
        cv2.addWeighted(layer, .22*alpha, image, 1-.22*alpha, 0, dst=image)
    for segment, alpha in analysis["lanes"]:
        a, b = np.rint(project(projection, segment)).astype(np.int32)
        layer = image.copy()
        cv2.line(layer, a, b, (37, 64, 49), max(2, round(3*scale)), cv2.LINE_AA)
        cv2.line(layer, a, b, bgr("#8dffda"), max(1, round(1.5*scale)), cv2.LINE_AA)
        cv2.addWeighted(layer, .65*alpha, image, 1-.65*alpha, 0, dst=image)


def draw_packing(image, projection, packing, scale, occupied):
    start, end = project(projection, packing["ends"])
    anchor = (start+end)*.5 + (0, 25*scale)
    lines = len(packing["lines"])
    players = packing["players"]
    if packing["towardGoal"] and lines:
        heading = f"PASS BREAKS {lines} LINE{'S' if lines != 1 else ''}"
    elif lines and not packing["towardGoal"]:
        heading = "CUTBACK ACROSS BACK LINE" if packing["lines"] == ["back"] else "CUTBACK"
    else:
        heading = "PASS PACKING"
    layer = image.copy()
    broadcast_label(layer, anchor, f"{heading}  /  {players} PLAYER{'S' if players != 1 else ''} BYPASSED",
                    bgr("#ffda79"), scale=.61*scale, below=True, occupied=occupied)
    alpha = packing["alpha"]
    cv2.addWeighted(layer, alpha, image, 1-alpha, 0, dst=image)


def draw_broadcast(source, record):
    out = source.copy()
    info = record["broadcast"]
    spotlight = info["spotlight"] or {}
    players = {}
    scale = source.shape[0] / 1080
    glow = np.zeros_like(source)
    occupied = []
    h = np.asarray(record["projection"]) if record["projection"] is not None else None
    analysis = info.get("passingAnalysis")
    if h is not None and analysis:
        draw_passing_options(out, h, analysis, scale)
    if "formation" in info:
        draw_formation(out, glow, info["formation"], scale, occupied)
    for ident, ring in info["rings"].items():
        feet = tuple(map(round, ring["center"]))
        width = max(round(9*scale), round(ring["height"]*.21))
        axes = (width, max(2, round(width*.27)))
        color = bgr({"arsenal": "#ff5365", "madrid": "#70efff"}.get(ring["team"], "#d6e0dc"))
        stroke = max(1, round(scale*2))
        alpha = ring["alpha"]
        cv2.ellipse(glow, feet, axes, 0, 0, 360, tuple(round(c*alpha) for c in color), stroke*2, cv2.LINE_AA)
        pad = stroke+3
        x, y = feet
        x0, x1 = max(0, x-axes[0]-pad), min(out.shape[1], x+axes[0]+pad+1)
        y0, y1 = max(0, y-axes[1]-pad), min(out.shape[0], y+axes[1]+pad+1)
        if x1 > x0 and y1 > y0:
            region = out[y0:y1, x0:x1]
            layer = region.copy()
            center = (x-x0, y-y0)
            cv2.ellipse(layer, center, axes, 0, 0, 360, (25, 36, 30), stroke+2, cv2.LINE_AA)
            cv2.ellipse(layer, center, axes, 0, 0, 360, color, stroke, cv2.LINE_AA)
            cv2.addWeighted(layer, alpha, region, 1-alpha, 0, dst=region)
        players[ident] = (ring, feet, color)
    cv2.addWeighted(out, 1, cv2.GaussianBlur(glow, (0, 0), max(1., 3*scale)), .65, 0, dst=out)

    arc = info["passArc"]
    trail = info["ballTrail"]
    gold = bgr("#ffda79")
    if h is not None and arc:
        ends, progress, fade = arc
        start, end = project(h, ends)
        t = np.linspace(0., progress, 32)
        curve = start + t[:, None]*(end-start)
        curve[:, 1] -= np.sin(t*np.pi) * min(42*scale, np.linalg.norm(end-start)*.09)
        faded = out.copy()
        cv2.polylines(faded, [np.rint(curve).astype(np.int32)], False, (21, 31, 28),
                      max(2, round(6*scale)), cv2.LINE_AA)
        cv2.polylines(faded, [np.rint(curve).astype(np.int32)], False, gold,
                      max(1, round(3*scale)), cv2.LINE_AA)
        tip = tuple(np.rint(curve[-1]).astype(int))
        cv2.circle(faded, tip, max(2, round(4*scale)), gold, -1, cv2.LINE_AA)
        cv2.addWeighted(faded, fade*.90, out, 1-fade*.90, 0, dst=out)

    if h is not None and trail:
        points = np.rint(project(h, [pos for pos, _ in trail])).astype(np.int32)
        padding = round(6*scale)
        x0, y0 = np.maximum(0, points.min(axis=0)-padding)
        x1, y1 = np.minimum(source.shape[1::-1], points.max(axis=0)+padding+1)
        if x1 > x0 and y1 > y0:
            mask = np.zeros((y1-y0, x1-x0), np.uint8)
            path = points - (x0, y0)
            for i, (a, b) in enumerate(zip(path, path[1:])):
                strength = (1 - trail[i][1])**2
                cv2.line(mask, a, b, round(230*strength),
                         max(1, round(scale*(1+3*strength))), cv2.LINE_AA)
            weight = mask[:, :, None]/255.
            region = out[y0:y1, x0:x1]
            region[:] = np.rint(region*(1-weight) + weight*(255, 249, 217))
        if info["ballScreen"] is not None:
            center = tuple(map(round, info["ballScreen"]))
            cv2.circle(out, center, round(8*scale), (245, 251, 242), max(1, round(scale)), cv2.LINE_AA)

    if spotlight.get("carrier") in players:
        player, feet, color = players[spotlight["carrier"]]
        opponent = players.get(spotlight.get("defender"))
        if opponent is not None:
            _, other, _ = opponent
            cv2.line(out, feet, other, (26, 34, 31), max(3, round(scale*4)), cv2.LINE_AA)
            cv2.line(out, feet, other, (230, 247, 235), max(1, round(scale*1.5)), cv2.LINE_AA)
            mid = ((feet[0]+other[0])/2, (feet[1]+other[1])/2+11*scale)
            broadcast_label(out, mid, f"{spotlight['distanceM']:.1f} m", color, scale=.46*scale,
                            below=True, occupied=occupied)
        speed = player.get("speedKmh")
        label = "BALL CARRIER" if speed is None else f"BALL CARRIER  /  {speed:.1f} km/h"
        broadcast_label(out, (feet[0], feet[1]-player["height"]-10*scale), label, color,
                        scale=.59*scale, occupied=occupied)
    if h is not None and analysis and analysis["packing"]:
        draw_packing(out, h, analysis["packing"], scale, occupied)
    return out


class Presentation:
    def __init__(self, tracks, square=False, *, layout="dashboard", show_control=True, square_focus=()):
        self.tracks = tracks
        self.square = square
        self.width = 1080 if square else 1920
        self.height = 1080
        self.layout = layout
        self.show_control = show_control
        self.square_focus = tuple(zip(*square_focus))
        if layout in ("footage", "broadcast"):
            return
        if square:
            self.video = (40, 128, 1000, 562)
            self.radar_panel = (40, 720, 520, 297)
            self.legend = (585, 720, 455, 297)
            self.radar = (51, 777, 498, 222)
        else:
            self.video = (44, 157, 1408, 792)
            self.radar_panel = (1476, 157, 400, 349)
            self.legend = (1476, 525, 400, 424)
            self.radar = (1492, 238, 368, 248)
        self.base = self.make_base()

    def make_base(self):
        im = Image.new("RGB", (self.width, self.height), BG)
        d = ImageDraw.Draw(im)
        edge = 40 if self.square else 44
        d.rectangle((edge,24,edge+28,27), fill=ACCENT)
        text(d,(edge+41,18),"TOUCHLINE  /  MATCH LAB",17,ACCENT,"mono")
        text(d,(self.width-edge,18),"COMPUTER VISION STUDY",17,MUTED,"mono","rt")
        text(d,(edge,53),"Real Madrid vs Arsenal",46 if self.square else 58,TEXT,"bold")
        if self.square:
            text(d,(1038,67),"AI TACTICAL TRACKER",17,ACCENT,"mono","rt")
        else:
            text(d,(47,122),self.tracks["subtitle"],16,MUTED,"mono")
            text(d,(1875,87),"AI TACTICAL TRACKER",24,ACCENT,"mono","rt")
        x,y,w,h = self.video
        d.rectangle((x-1,y-1,x+w,y+h), outline=LINE, fill="#101719")
        for x,y,w,h in (self.radar_panel,self.legend):
            d.rounded_rectangle((x,y,x+w,y+h), radius=10, outline=LINE, fill=PANEL)
        x,y,w,h = self.radar_panel
        title = "LIVE SPACE CONTROL" if self.show_control else "TACTICAL RADAR"
        text(d,(x+18,y+18),f"02  /  {title}",17,ACCENT,"mono")
        if not self.square:
            hint = "Closest tracked player  ·  visible area" if self.show_control else "Tracked players  ·  movement trails"
            text(d,(x+18,y+51),hint,16,MUTED)
        x,y,w,h = self.legend
        text(d,(x+18,y+18),"03  /  READING THE PLAY",17,ACCENT,"mono")
        for n,(key,title) in enumerate(TEAMS.items()):
            row = y+61+n*(35 if self.square else 44)
            d.ellipse((x+19,row+1,x+30,row+12),fill=COLORS[key])
            text(d,(x+43,row),title,16 if self.square else 18)
        separator = y+(243 if self.square else 303)
        d.line((x+18,separator,x+w-18,separator),fill=LINE,width=1)
        text(d,(x+18,separator+14),"YOLO11n  /  BYTETRACK",15 if self.square else 16,MUTED,"mono")
        if not self.square:
            text(d,(x+18,separator+44),"Dashes = candidate passing lane",16,MUTED)
            text(d,(x+18,separator+69),"Trails & km/h = estimated movement",16,MUTED)
        return to_bgr(im)

    def content(self, source, index, freeze=None, zoom=1.06):
        record = self.tracks["frames"][index]
        if self.layout in ("footage", "broadcast"):
            focus = .5
            if self.square and self.square_focus:
                focus = np.interp(record["sourceFrame"]/self.tracks["fps"], *self.square_focus)
            if self.layout == "broadcast":
                return fill_frame(draw_broadcast(source, record), self.width, self.height, focus)
            annotated = draw_annotations(source, record, freeze, self.tracks.get("referenceSize"),
                                         show_control=self.show_control, show_pitch_lines=False)
            return fill_frame(annotated, self.width, self.height, focus, zoom if freeze and not self.square else 1)
        out = self.base.copy()
        blit(out, draw_annotations(source, record, freeze, self.tracks.get("referenceSize"), zoom,
                                   show_control=self.show_control), self.video)
        rx,ry,rw,rh = self.radar
        out[ry:ry+rh,rx:rx+rw] = draw_radar(record, rw, rh, show_control=self.show_control)
        if freeze:
            x,y,w,h = self.legend
            panel = Image.new("RGB", (w,h), "#212d25")
            annotation = ImageDraw.Draw(panel)
            text(annotation,(19,18),"TACTICAL FREEZE",16,ACCENT,"mono")
            text(annotation,(19,64),freeze["title"],32 if self.square else 33,TEXT,"bold")
            for i,row in enumerate(wrap(freeze["caption"], 34 if self.square else 29)):
                text(annotation,(19,123+i*30),row,21 if self.square else 22,TEXT)
            text(annotation,(19,h-67),"—  PLAYER MOVEMENT",16,ACCENT,"mono")
            text(annotation,(19,h-39),"┄  PASSING LANE",16,COLORS["ball"],"mono")
            out[y:y+h,x:x+w] = to_bgr(panel)
        footer_y = 1029 if self.square else 969
        footer = Image.new("RGB", (self.width, 1080-footer_y), BG)
        d = ImageDraw.Draw(footer)
        edge = 40 if self.square else 44
        shot = self.tracks["shots"][record["shot"]]
        status = ("FREEZE FRAME" if freeze else "LIVE SPACE CONTROL" if self.show_control and record.get("control") else
                  "CALIBRATED" if record["projection"] is not None else "RADAR PAUSED")
        if self.square:
            text(d,(edge,4),shot["title"],17,TEXT,"bold")
            text(d,(1040,4),status,14,ACCENT,"mono","rt")
            text(d,(edge,29),self.tracks["sourceCredit"],12,MUTED,"mono")
        else:
            text(d,(edge,2),"01  /  ANNOTATED BROADCAST",16,ACCENT,"mono")
            text(d,(edge,31),shot["title"],30,TEXT,"bold")
            text(d,(edge,72),self.tracks["sourceCredit"],15,MUTED,"mono")
            text(d,(1875,2),status,16,ACCENT,"mono","rt")
            text(d,(1875,36),f"{len(record['people']):02d} LIVE TRACKS  /  SHOT {record['shot']+1:02d}",17,MUTED,"mono","rt")
        out[footer_y:] = to_bgr(footer)
        bar_y = 1070 if self.square else 1064
        cv2.line(out,(edge,bar_y),(self.width-edge,bar_y),bgr(LINE),2)
        end = round(edge+(self.width-2*edge)*(index+1)/len(self.tracks["frames"]))
        cv2.line(out,(edge,bar_y),(end,bar_y),bgr(ACCENT),2)
        return out

    def card(self, source):
        w,h = self.width,self.height
        base = np.zeros((h,w,3), np.uint8)
        bh,bw = source.shape[:2]
        scale = max(w/bw,h/bh)
        large = cv2.resize(source,(round(bw*scale),round(bh*scale)))
        y,x = (large.shape[0]-h)//2,(large.shape[1]-w)//2
        shade = np.linspace(.09,.59,w)[None,:,None]
        base[:] = (large[y:y+h,x:x+w]*shade + np.array(bgr(BG))[None,None,:]*(1-shade)).astype(np.uint8)
        image = Image.fromarray(cv2.cvtColor(base,cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(image)
        edge = 62 if self.square else 126
        d.rectangle((edge,134,edge+66,139),fill=ACCENT)
        text(d,(edge,164),"TOUCHLINE  /  MATCH LAB",22,ACCENT,"mono")
        text(d,(edge,300),"Real Madrid",92 if self.square else 131,TEXT,"bold")
        text(d,(edge,419 if self.square else 465),"vs Arsenal",92 if self.square else 131,TEXT,"bold")
        text(d,(edge,574 if self.square else 664),"AI Tactical Tracker",40 if self.square else 61,ACCENT,"bold")
        text(d,(edge,652 if self.square else 751),self.tracks.get("hook") or "FROM BROADCAST FOOTAGE TO A TOP-DOWN PLAYBOOK",
             27 if self.square else 36,TEXT,"bold")
        d.line((edge,929,w-edge,929),fill="#536157",width=1)
        text(d,(edge,959),self.tracks["subtitle"],16 if self.square else 20,TEXT,"mono")
        return to_bgr(image)
