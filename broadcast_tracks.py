from collections import Counter, defaultdict

import numpy as np


def ring_geometry(box):
    x, y, u, v = box
    return np.array([(x+u)*.5, v-1, v-y])


def stitch_tracks(histories, max_gap):
    teams = {ident: Counter(p["team"] for _, p in history).most_common(1)[0][0]
             for ident, history in histories.items()}
    starts, ends = defaultdict(list), defaultdict(list)
    for ident, history in histories.items():
        last, player = history[-1]
        previous, prior = history[max(0, len(history)-4)]
        feet = ring_geometry(player["box"])
        velocity = (feet-ring_geometry(prior["box"]))/max(1, last-previous)
        for other, observations in histories.items():
            first, newcomer = observations[0]
            dt = first-last
            if teams[ident] != teams[other] or not 0 < dt <= max_gap+1:
                continue
            target = ring_geometry(newcomer["box"])
            height = min(feet[2], target[2])
            if not .7 <= target[2]/max(1., feet[2]) <= 1.43 or height <= 0:
                continue
            error = np.linalg.norm(target[:2]-feet[:2]-dt*velocity[:2])/height
            separation = np.linalg.norm(target[:2]-feet[:2])/height
            if error < .48 and separation < .8:
                cost = error + .15*separation + .02*dt
                ends[ident].append((cost, other))
                starts[other].append((cost, ident))
    links = {}
    for ident, options in ends.items():
        cost, other = min(options)
        incoming = sorted(starts[other])
        outgoing = sorted(options)
        if (incoming[0][1] == ident and
                all(len(ranked) == 1 or ranked[1][0]-cost > .10 for ranked in (incoming, outgoing))):
            links[ident] = other
    continuations = set(links.values())
    for ident, history in histories.items():
        if ident in continuations:
            continue
        chain = list(history)
        following = ident
        while following in links:
            following = links[following]
            chain.extend(histories[following])
        yield ident, teams[ident], chain


def broadcast_rings(frames, fps):
    histories = defaultdict(list)
    for i, frame in enumerate(frames):
        for p in frame["people"]:
            histories[p["id"]].append((i, p))
    max_gap = max(1, round(fps/3))
    fade = max(1, round(fps*.23))
    rings = [{} for _ in frames]
    for ident, team, history in stitch_tracks(histories, max_gap):
        breaks = [j for j, ((a, _), (b, _)) in enumerate(zip(history, history[1:]), 1) if b-a > max_gap+1]
        for start, end in zip([0, *breaks], [*breaks, len(history)]):
            samples = history[start:end]
            if len(samples) < max(2, round(fps*.20)):
                continue
            ns, people = zip(*samples)
            geometry = np.array([ring_geometry(p["box"]) for p in people])
            span = np.arange(ns[0], ns[-1]+1)
            dense = np.stack([np.interp(span, ns, values) for values in geometry.T], axis=1)
            radius = max(1, round(fps*.10))
            pitches = [(n, p["pitch"]) for n, p in samples if p["pitch"] is not None]
            speeds = [(n, p["speedKmh"]) for n, p in samples if p.get("speedKmh") is not None]
            pitch_by_frame = dict(pitches)
            for (a, origin), (b, dest) in zip(pitches, pitches[1:]):
                if 1 < b-a <= max_gap+1:
                    for n in range(a+1, b):
                        pitch_by_frame[n] = (np.asarray(origin) + (np.asarray(dest)-origin)*(n-a)/(b-a)).tolist()
            for j, n in enumerate(span):
                lo, hi = max(0, j-radius), min(len(span), j+radius+1)
                weights = radius+1-np.abs(np.arange(lo, hi)-j)
                x, y, height = np.average(dense[lo:hi], axis=0, weights=weights)
                age = fade if ns[0] == 0 else n-ns[0]+1
                remaining = fade if ns[-1] == len(frames)-1 else ns[-1]-n+1
                t = min(1., age/fade, remaining/fade)
                recent = [s for k, s in speeds if abs(n-k) <= radius]
                rings[n][ident] = dict(team=team, center=(x, y), height=height, alpha=t*t*(3-2*t),
                                       pitch=pitch_by_frame.get(n), speedKmh=float(np.median(recent)) if recent else None)
    return rings
