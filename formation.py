from collections import defaultdict

import numpy as np


def depth_lines(points, goal_x):
    order = sorted(points, key=lambda ident: abs(points[ident][0]-goal_x))
    depths = [abs(points[ident][0]-goal_x) for ident in order]
    choices = []
    for split in range(3, min(5, len(order)-3)+1):
        if depths[split]-depths[split-1] < 2.:
            continue
        end = split+3
        while end < min(split+5, len(order)) and depths[end]-depths[end-1] < 3.:
            end += 1
        back, midfield = order[:split], order[split:end]
        if min(np.ptp([points[p][1] for p in line]) for line in (back, midfield)) < 8.:
            continue
        choices.append((depths[split]-depths[split-1], (frozenset(back), frozenset(midfield))))
    return max(choices, key=lambda choice: choice[0])[1] if choices else None


def stable_memberships(positions, goal_x, hold):
    active = pending = None
    streak = 0
    for points in positions:
        candidate = depth_lines(points, goal_x)
        if candidate != pending:
            pending, streak = candidate, 0
        streak += 1
        if streak >= hold:
            active = pending
        yield active if active is not None and all(line <= points.keys() for line in active) else None


def projected_matrices(frames, hold):
    matrices = [np.asarray(f["projection"], dtype=float) if f["projection"] is not None else None for f in frames]
    good = [i for i, h in enumerate(matrices) if h is not None and abs(h[2, 2]) > 1e-8]
    for a, b in zip(good, good[1:]):
        if 1 < b-a <= hold+1:
            start, end = (matrices[i]/matrices[i][2, 2] for i in (a, b))
            for i in range(a+1, b):
                if matrices[i] is None:
                    matrices[i] = start + (end-start)*(i-a)/(b-a)
    return matrices


def line_measurements(back, mid):
    lo, hi = max(back[0, 1], mid[0, 1]), min(back[-1, 1], mid[-1, 1])
    if hi-lo < 4.:
        return None
    widths = np.unique(np.r_[lo, hi, back[:, 1], mid[:, 1]])
    widths = widths[(lo <= widths) & (widths <= hi)]
    depths = [np.interp(widths, line[:, 1], line[:, 0]) for line in (back, mid)]
    gap = float(np.median(abs(depths[1]-depths[0])))
    band = np.column_stack([np.r_[depths[0], depths[1][::-1]], np.r_[widths, widths[::-1]]])
    return band, gap, (float(np.mean([depths[0][0], depths[1][0]])), float(lo+1.))


def add_formation(frames, fps, team, goal_x):
    if team not in ("arsenal", "madrid") or goal_x not in (0, 105):
        raise ValueError('broadcastFormation requires team "arsenal" or "madrid" and goalX 0 or 105.')
    window = max(1, round(.17*fps))
    fade = max(1, round(.23*fps))
    observations = defaultdict(list)
    for i, frame in enumerate(frames):
        for ident, ring in frame["broadcast"]["rings"].items():
            if ring["team"] == team and ring["pitch"] is not None:
                observations[ident].append((i, ring["pitch"]))
    positions = [{} for _ in frames]
    for ident, samples in observations.items():
        for j, (i, _) in enumerate(samples):
            points = [point for n, point in samples[max(0, j-window):j+window+1] if abs(n-i) <= window]
            positions[i][ident] = np.mean(points, axis=0)

    matrices = projected_matrices(frames, window)
    memberships = list(stable_memberships(positions, goal_x, window))
    visible = [i for i, (members, matrix) in enumerate(zip(memberships, matrices))
               if members is None or matrix is None]
    highlight = None
    for i, frame in enumerate(frames):
        info = frame["broadcast"]
        arc = info["passArc"]
        if arc is None:
            highlight = None
        matrix = matrices[i]
        members = memberships[i]
        if matrix is None or members is None:
            continue
        points = positions[i]
        back, mid = [np.array([points[p] for p in sorted(line, key=lambda p: points[p][1])]) for line in members]
        measurements = line_measurements(back, mid)
        if measurements is None:
            continue
        band, gap, gap_at = measurements
        context = memberships[max(0, i-fade):min(len(frames), i+fade+1)]
        consistency = context.count(members)/len(context)
        distance = min((abs(i-j) for j in visible if abs(i-j) < fade), default=fade)
        t = distance/fade
        alpha = t*t*(3-2*t)*min(1., .55+consistency)
        back_ids = sorted(members[0], key=lambda p: points[p][1])
        if arc and highlight is None:
            edge = int(np.argmax(np.diff(back[:, 1])))
            highlight = (back_ids[edge], back_ids[edge+1])
        active_gap = ([points[p] for p in highlight] if arc and highlight is not None and
                      all(p in members[0] for p in highlight) else None)
        info["formation"] = dict(projection=matrix, back=back, midfield=mid, band=band, alpha=alpha,
                                 widthM=float(np.ptp(back[:, 1])), gapM=gap, gapAt=gap_at,
                                 highlight=active_gap, highlightAlpha=arc[2]*min(1., arc[1]*4) if arc else 0.)
