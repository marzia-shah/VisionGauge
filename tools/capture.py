"""Watch a folder for phone photos, check each one, and file the good ones.

    python tools/capture.py board
    python tools/capture.py tray --set pilot --session 1

Put photos in data/own/inbox while it runs. Each is checked for the right
lens and size, all four markers, height, tilt, sharpness, and whether the
parts were moved since the last photo. One high beep means kept, two low
beeps mean take it again, with the reason on screen.

Good photos are copied unchanged to data/own/<set>/ (or calib_<phone>/ for
the checkerboard) under a name with the session, layout and height, and
listed in data/own/photos.csv. Originals stay in the inbox; nothing is
deleted. Stop with Ctrl+C.
"""

import argparse
import csv
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2

from visiongauge import ROOT
from visiongauge.capture import check_board, check_tray, next_number, phone_name, read, same_layout
from visiongauge.tray import load_tray

OWN = ROOT / "data" / "own"
FIELDS = ["file", "original", "bytes", "phone", "height_mm", "tilt_deg", "blur_mm"]

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("what", choices=["board", "tray"])
ap.add_argument("--set", default="pilot", help="folder under data/own for tray photos")
ap.add_argument("--session", type=int, default=1, help="one sitting with one lamp setup")
ap.add_argument("--background", default="white")
ap.add_argument("--inbox", default=str(OWN / "inbox"))
ap.add_argument("--own", default=str(OWN), help="where the sorted photos go")
ap.add_argument("--same-layout", action="store_true", help="keep photos even if no part was moved")
ap.add_argument("--once", action="store_true", help="check what is in the inbox now, then stop")
ap.add_argument("--quiet", action="store_true", help="no beeps")
args = ap.parse_args()

own, inbox = Path(args.own), Path(args.inbox)
inbox.mkdir(parents=True, exist_ok=True)
log = own / "photos.csv"
rows = list(csv.DictReader(open(log, newline=""))) if log.exists() else []
filed = {(r["original"], int(r["bytes"])) for r in rows}
tray = load_tray()
seen, sizes, last, cells, kept, rejected = set(), {}, None, set(), 0, 0


def beep(good):
    if args.quiet:
        return
    if sys.platform == "darwin":
        subprocess.Popen(["afplay", f"/System/Library/Sounds/{'Glass' if good else 'Basso'}.aiff"])
        return
    if sys.platform != "win32":
        return
    import winsound
    for hz, ms in [(1400, 150)] if good else [(400, 200), (400, 200)]:
        winsound.Beep(hz, ms)


def last_thumb():
    """Thumbnail of the newest photo already in this set, so a restart still notices an unmoved layout."""
    done = sorted((q for q in (own / args.set).glob("*") if q.suffix.lower() in (".jpg", ".jpeg", ".heic", ".heif")), key=lambda p: p.stat().st_mtime)
    return check_tray(*read(done[-1]), tray)[1].get("thumb") if done else None


def handle(p):
    global last, kept, rejected
    facts = {}
    try:
        img, info = read(p)
        problems, facts = check_board(img, info) if args.what == "board" else check_tray(img, info, tray)
    except (OSError, ValueError, cv2.error) as e:
        problems = [str(e)]
    if args.what == "tray" and not problems and last is not None and not args.same_layout:
        if same_layout(last, facts["thumb"]):
            problems.append("no part was moved since the last photo: rearrange them")
    seen_at = ", ".join(f"{label} {facts[k]:{fmt}}{unit}" for k, label, fmt, unit in
                        (("height_mm", "height", ".0f", " mm"), ("tilt_deg", "tilt", ".0f", " deg"),
                         ("blur_mm", "blur", ".2f", " mm")) if k in facts)
    if problems:
        rejected += 1
        print(f"AGAIN  {p.name}  {seen_at}")
        for q in problems:
            print(f"         - {q}")
        beep(False)
        return

    phone = phone_name(info["model"])
    prefix = f"{phone}_s{args.session:02d}"
    folder = own / (f"calib_{phone}" if args.what == "board" else args.set)
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{prefix}_l{next_number(folder, prefix):02d}"
    name += "_board" if args.what == "board" else f"_h{facts['height_mm'] / 10:.0f}_{args.background}"
    name += p.suffix.lower()
    shutil.copy2(p, folder / name)
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"file": f"{folder.name}/{name}", "original": p.name, "bytes": p.stat().st_size, "phone": phone,
                    **{k: round(facts[k], 2) for k in FIELDS[4:] if k in facts}})
    kept += 1
    last = facts.get("thumb")
    cells.update(facts.get("cells", ()))
    print(f"KEPT   {folder.name}/{name}  {seen_at}  ({kept} kept)")
    if args.what == "board":
        where = [f"{('top', 'middle', 'bottom')[r]} {('left', 'centre', 'right')[c]}"
                 for r in range(3) for c in range(3) if (r, c) not in cells]
        print("         board still needed at: " + (", ".join(where) or "nowhere, the whole frame is covered"))
    beep(True)


if args.what == "tray":
    last = last_thumb()
print(f"Watching {inbox}. Stop with Ctrl+C.", flush=True)
try:
    while True:
        files = sorted((p for p in inbox.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".heic", ".heif")),
                       key=lambda p: (p.stat().st_mtime, p.name))
        for p in files:
            key = (p.name, p.stat().st_size)
            if key in seen or key in filed:
                continue
            # A photo still being copied keeps growing, so wait until its size holds still.
            if not args.once and sizes.get(p.name) != key[1]:
                sizes[p.name] = key[1]
                continue
            seen.add(key)
            handle(p)
            sys.stdout.flush()
        if args.once:
            break
        time.sleep(0.7)
except KeyboardInterrupt:
    pass
print(f"{kept} kept, {rejected} to take again")
