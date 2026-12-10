from functools import lru_cache
from pathlib import Path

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


def draw_annotations(frame, data):
    out = frame.copy()
    if data["projection"] is not None:
        h = np.asarray(data["projection"])
        overlay = out.copy()
        for line in pitch_lines():
            points = project(h, line)
            if not np.all(np.isfinite(points)) or np.max(np.abs(points)) > 100_000:
                continue
            cv2.polylines(overlay, [np.rint(points).astype(np.int32)], False, bgr(ACCENT), 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, .57, out, .43, 0, dst=out)
    for player in data["people"]:
        x, y, u, v = map(round, player["box"])
        color = bgr(COLORS[player["team"]])
        length = max(4, min(9, (u-x)//3))
        for a, b, sx, sy in [(x,y,1,1),(u,y,-1,1),(x,v,1,-1),(u,v,-1,-1)]:
            for endpoint in [(a+sx*length,b),(a,b+sy*length)]:
                cv2.line(out, (a,b), endpoint, (21, 29, 31), 3, cv2.LINE_AA)
                cv2.line(out, (a,b), endpoint, color, 1, cv2.LINE_AA)
        cv2.ellipse(out, ((x+u)//2,v), (max(5, (u-x)//2), 3), 0, 0, 360, color, 1, cv2.LINE_AA)
        label = player["id"].split("-")[-1]
        cy = max(14, y-2)
        cv2.rectangle(out, (x,cy-14), (x+21,cy), (20, 28, 30), -1)
        cv2.putText(out, label, (x+2,cy-3), cv2.FONT_HERSHEY_SIMPLEX, .345, color, 1, cv2.LINE_AA)
    if data["ball"]:
        center = round_xy(data["ball"]["screen"])
        cv2.circle(out, center, 8, (14, 22, 25), 3, cv2.LINE_AA)
        cv2.circle(out, center, 8, bgr(COLORS["ball"]), 2, cv2.LINE_AA)
    return out


def draw_radar(data, previous, width, height):
    out = np.full((height, width, 3), bgr("#112221"), np.uint8)
    scale = min((width-28)/105, (height-25)/68)
    x0, y0 = (width-105*scale)/2, (height-68*scale)/2

    def xy(point):
        return round_xy((x0+point[0]*scale, y0+point[1]*scale))

    for x in range(0, 105, 15):
        cv2.rectangle(out, xy((x,0)), xy((x+15,68)), bgr("#172d29" if x//15%2 else "#1a332d"), -1)
    for line in pitch_lines():
        cv2.polylines(out, [np.array([xy(p) for p in line])], False, bgr("#5c8071"), 1, cv2.LINE_AA)
    sight = []
    for frame in previous[::3]:
        if frame["shot"] == data["shot"]:
            sight.append({p["id"]: p["pitch"] for p in frame["people"] if p["pitch"] is not None})
    for player in data["people"]:
        if player["pitch"] is None:
            continue
        color = bgr(COLORS[player["team"]])
        ident = player["id"]
        for a, b in zip(sight, sight[1:]):
            if ident in a and ident in b:
                cv2.line(out, xy(a[ident]), xy(b[ident]), tuple(int(v*.66) for v in color), 2, cv2.LINE_AA)
        location = xy(player["pitch"])
        cv2.circle(out, location, 6, bgr(BG), -1, cv2.LINE_AA)
        cv2.circle(out, location, 4, color, -1, cv2.LINE_AA)
    if data["ball"]:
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


class Presentation:
    def __init__(self, tracks, square=False):
        self.tracks = tracks
        self.square = square
        self.width = 1080 if square else 1920
        self.height = 1080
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
        text(d,(x+18,y+18),"02  /  TACTICAL RADAR",17,ACCENT,"mono")
        if not self.square:
            text(d,(x+18,y+51),"Ground-plane projection  ·  105 × 68 m",16,MUTED)
        x,y,w,h = self.legend
        text(d,(x+18,y+18),"03  /  TRACK KEY",17,ACCENT,"mono")
        for n,(key,title) in enumerate(TEAMS.items()):
            row = y+61+n*(35 if self.square else 44)
            d.ellipse((x+19,row+1,x+30,row+12),fill=COLORS[key])
            text(d,(x+43,row),title,16 if self.square else 18)
        separator = y+(243 if self.square else 303)
        d.line((x+18,separator,x+w-18,separator),fill=LINE,width=1)
        text(d,(x+18,separator+14),"YOLO11n  /  BYTETRACK",15 if self.square else 16,MUTED,"mono")
        if not self.square:
            text(d,(x+18,separator+44),"Box ID = track, not player identity",16,MUTED)
            text(d,(x+18,separator+69),"Green lines = projected pitch model",16,MUTED)
        return to_bgr(im)

    def content(self, source, index):
        record = self.tracks["frames"][index]
        out = self.base.copy()
        blit(out, draw_annotations(source, record), self.video)
        rx,ry,rw,rh = self.radar
        history = self.tracks["frames"][max(0,index-round(self.tracks["fps"]*1.25)):index]
        out[ry:ry+rh,rx:rx+rw] = draw_radar(record, history, rw, rh)
        footer_y = 1029 if self.square else 969
        footer = Image.new("RGB", (self.width, 1080-footer_y), BG)
        d = ImageDraw.Draw(footer)
        edge = 40 if self.square else 44
        shot = self.tracks["shots"][record["shot"]]
        status = "CALIBRATED" if record["projection"] is not None else "RADAR PAUSED"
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
        text(d,(edge,652 if self.square else 751),"FROM BROADCAST FOOTAGE TO A TOP-DOWN PLAYBOOK",17 if self.square else 23,MUTED,"mono")
        d.line((edge,929,w-edge,929),fill="#536157",width=1)
        text(d,(edge,959),self.tracks["subtitle"],16 if self.square else 20,TEXT,"mono")
        return to_bgr(image)
