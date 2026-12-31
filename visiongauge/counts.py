"""Count the parts in one photo by kind and size."""

from collections import Counter

from .sort import UNKNOWN, needs_reshoot

MISFIT, UNCERTAIN = "suspicious", "uncertain"  # suspicious: measured, but fits no size
FIELDS = ["photo", "kind", "size", "count"]


def group(p):
    """(kind, size) a part is counted under. The kind is "" for misfits and uncertain parts.

    A bolt whose diameter fits a size counts as that size even if its length
    isn't a standard one; the length has its own flag in measurements.csv.
    """
    if p["flag"] == UNKNOWN:
        return "", UNKNOWN
    if needs_reshoot(p["flag"]):
        return "", UNCERTAIN
    if p["size"]:
        return p["kind"], p["size"]
    return "", MISFIT


def count(parts, sizes):
    """[(kind, size, number)] adding up to len(parts).

    Every bolt size, misfit and uncertain are always listed, also at 0;
    washers, nuts and other objects only when there are any.
    """
    n = Counter(map(group, parts))
    order = [("bolt", b) for b in sizes["bolts"]]
    order += [k for k in (("washer", w) for w in sizes["washers"]["normal"]) if n[k]]
    order += [k for k in (("nut", w) for w in sizes["nuts"]) if n[k]]
    order += [("", MISFIT), ("", UNCERTAIN)] + ([("", UNKNOWN)] if n["", UNKNOWN] else [])
    return [(kind, size, n[kind, size]) for kind, size in order]


def name(kind, size):
    return f"{size} {kind}".strip()


def total(counted):
    """How many parts there are; other objects are none."""
    return sum(n for _, size, n in counted if size != UNKNOWN)


def table(counted):
    """The counts as text, with a total."""
    lines = [(name(kind, size), n) for kind, size, n in counted]
    lines.append(("total", total(counted)))
    return "\n".join(f"  {label:<22}{n:>4}" for label, n in lines)


def rows(photo, counted):
    return [{"photo": photo, "kind": kind, "size": size, "count": n} for kind, size, n in counted]
