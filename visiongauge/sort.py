"""Sort measured parts into M4, M5, M6 or M8, or flag them.

There are two kinds of flag. A misfit (a diameter or length that fits no
size) is a sorting decision: the part goes in the reject bin. A part that
couldn't be measured whole, usually because another part lies across it,
gets RESHOOT instead: take it out, lay it apart and photograph it again.
"""

import yaml

from . import CONFIG


def load_sizes(path=CONFIG / "sizes.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


RESHOOT = "separate and re-shoot"
WHY = {"edges": "a shank edge has gaps",
       "thread": "a dark shadow hides one side of the thread, use softer light",
       "head": "the head's underside is not found on both sides",
       "tip": "the tip's end face is not found", "outer": "the outer circle has a gap",
       "hole": "the hole's circle has a gap"}


UNKNOWN = "object not identified"  # no bolt, washer or nut: found by objects.py, or never measurable in the live view
EDGE_FLAG = f"{RESHOOT}: too close to the tray's edge, move it inside the markers"


LENGTH_UNKNOWN = "length not measured"  # sized by diameter and thread pitch together, see classify()
PITCH_CAN_SETTLE = ("head", "tip", "thread")
NEAR = 0.6  # mm; wider than bolt_d, because a shadow or a poor edge has moved the diameter
THIN = 0.75  # mm that a video may read a bolt too thin: its blur rounds off the thread's crests
VERY_CLEAR = 2.0  # how clearly the thread must name a size (see thread.py) to be believed over the diameter's


def length_only(flag):
    """True if the size is certain and only the length is missing."""
    return flag.startswith(LENGTH_UNKNOWN)


def needs_reshoot(flag):
    return flag.startswith(RESHOOT)


def outline_gap(kind, m, limits):
    """The first outline check (see measure.py) below its limit, or None."""
    for check, share in m.get("outline", {}).items():
        if share < limits.get(f"{kind}_{check}", 0):
            return check
    return None


def nearest_bolt(d, sizes):
    """The bolt size whose thread diameter range lies nearest to d, or None if d is over NEAR mm outside it."""
    def off(n):
        low, high = sizes["bolts"][n]["major"]
        return max(low - d, d - high)
    best = min(sizes["bolts"], key=off)
    return best if off(best) <= NEAR else None


def thread_says(m, sizes):
    """(size, certain) for a bolt in a video: what its thread pitch says, and whether nothing speaks against it.

    Size is None if the pitch is unclear. The diameter has to allow the size: it may be the nearest one, or up
    to THIN mm smaller than it should be if the pitch is very clear. A pitch that names a size the diameter
    rules out is not certain.
    """
    size = m.get("pitch_size")
    if not size:
        return None, False
    short = sizes["bolts"][size]["major"][0] - m["d"]
    clear = m.get("pitch_clear", 0) >= VERY_CLEAR
    if size == nearest_bolt(m["d"], sizes) or clear and 0 <= short <= THIN:
        return size, True
    return (size, False) if clear else (None, False)


def outside(v, limits):
    """How far v lies outside [smallest, largest]; 0 inside."""
    return max(limits[0] - v, v - limits[1], 0)


def nearest_washer(m, sizes):
    """The size whose hole and outside both fit, in any series; the closest if two do. None if none does."""
    tol, fits = sizes["tolerance"], []
    for name, series in sizes["washers"].items():
        wide = "_wide" if name != "normal" else ""
        low = wide and wide + "_low"  # the wide series have their own limits for readings that are too small
        for size, w in series.items():
            a, b = outside(m["d1"], w["d1"]), outside(m["d2"], w["d2"])
            if (a <= tol["washer_d1" + (low if m["d1"] < w["d1"][0] else wide)]
                    and b <= tol["washer_d2" + (low if m["d2"] < w["d2"][0] else wide)]):
                fits.append((a + b, size))
    return min(fits)[1] if fits else None


def classify(kind, m, sizes, video=False):
    """Return (size, nominal length or None, flag). size is None and flag says why for a suspicious part.

    A bolt that fails an outline check still gets its size if the thread pitch
    (m["pitch_size"], see thread.py) names the size nearest its diameter: two
    measurements that don't share an error agree. Its length stays unknown.

    With video, the pitch has a say on every bolt, because a video reads the diameter too thin. A bolt
    measured on edges that are soft enough for a shadow (m["soft"]) gets a size only from both together.
    """
    tol = sizes["tolerance"]
    if kind not in ("bolt", "washer", "nut"):
        return None, None, f"{kind} is not sorted"
    if m is None:
        return None, None, f"{RESHOOT}: not measured"
    gap = outline_gap(kind, m, sizes.get("outline", {}))
    thread, certain = thread_says(m, sizes) if video and kind == "bolt" else (None, False)
    if certain and (gap in PITCH_CAN_SETTLE or m.get("soft")):
        return thread, None, f"{LENGTH_UNKNOWN}: {WHY[gap] if gap else 'the edges are soft'}"
    if gap in PITCH_CAN_SETTLE and kind == "bolt" and m.get("pitch_size") and m["pitch_size"] == nearest_bolt(m["d"], sizes):
        return m["pitch_size"], None, f"{LENGTH_UNKNOWN}: {WHY[gap]}"
    if gap:
        return None, None, f"{RESHOOT}: {WHY[gap]}"
    if m.get("soft"):
        return None, None, f"{RESHOOT}: the edges are too soft"
    if kind == "bolt":
        size = next((n for n, b in sizes["bolts"].items()
                     if b["major"][0] - tol["bolt_d"] <= m["d"] <= b["major"][1] + tol["bolt_d"]), None)
        if certain:
            size = thread
        elif thread and size and thread != size:
            return None, None, f"{RESHOOT}: the thread says {thread}, the diameter {size}"
        elif video and size and any(n != size and 0 < b["major"][0] - m["d"] <= THIN for n, b in sizes["bolts"].items()):
            return None, None, f"{RESHOOT}: between two sizes, and the thread is unclear"
        length = min(sizes["lengths"], key=lambda v: abs(v - m["L"]))
        if size is None:
            return None, length, f"diameter {m['d']:.2f} mm fits no size"
        if abs(length - m["L"]) > tol["bolt_L"]:
            return size, None, f"length {m['L']:.1f} mm is not a standard length"
        return size, length, ""
    if kind == "washer":
        if m["d1"] is None:
            return None, None, f"{RESHOOT}: no hole found"
        size = nearest_washer(m, sizes)
        if size is None:
            return None, None, f"{m['d1']:.2f} / {m['d2']:.2f} mm fits no size"
        return size, None, ""
    if kind == "nut":
        if m["fit"] > tol["nut_fit"]:
            return None, None, f"{RESHOOT}: the outline is no hexagon, lay the nut flat and apart"
        size = min(sizes["nuts"], key=lambda n: outside(m["s"], sizes["nuts"][n]["s"]))
        if outside(m["s"], sizes["nuts"][size]["s"]) > tol["nut_s"]:
            return None, None, f"{m['s']:.2f} mm across flats fits no size"
        return size, None, ""
