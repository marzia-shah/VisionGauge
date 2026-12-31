"""Write the tray and checkerboard PDFs to printables/ at true scale.

Both are rasterised at 600 dpi and embedded without resampling, so a print at
100% (actual size) has the dimensions in config/tray.yaml.
"""

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from visiongauge import ROOT
from visiongauge.calibrate import PATTERN, SQUARE, render_board
from visiongauge.tray import load_tray, render

DPI = 600
S = DPI / 25.4  # px per mm
OUT = ROOT / "printables"


def save_pdf(img, page, path):
    w, h = page
    fig = plt.figure(figsize=(w / 25.4, h / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none", extent=[0, w, h, 0])
    ax.set_axis_off()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(path)


OUT.mkdir(exist_ok=True)
tray = load_tray(design=True)
save_pdf(render(tray, S), tray["page"], OUT / "tray.pdf")

board = render_board(S)
cols, rows = PATTERN
note = (f"Checkerboard {cols} x {rows} inner corners, {SQUARE:g} mm squares. "
        f"Print at 100% (actual size), check one square with a ruler, tape it flat to card.")
cv2.putText(board, note, (int(23.5 * S), int(203 * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.075 * S, 0, 4, cv2.LINE_AA)
save_pdf(board, (297, 210), OUT / "checkerboard.pdf")
