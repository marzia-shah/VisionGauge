"""YOLOv8n-seg on the rectified tray."""

import time
import warnings
from collections import Counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.nms import non_max_suppression

from .shadow import bounds
from .tray import ON_TRAY, marker_area, tray_area


def best_device():
    """The fastest thing PyTorch can use here: an NVIDIA card, a Mac's own GPU, or the processor."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class _Whole(torch.nn.Module):
    """The network with only the two outputs that are used, which is what torch.jit.trace can record."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        boxes, protos = self.net(x)[0][:2]
        return boxes, protos


class Segmenter:
    """Find parts with the trained model: call it on the rectified tray to get [(kind, mask, confidence)].

    The rectified tray is 2970 px wide and an M5 washer is about 100 px
    across in it, so the default inference size is 1280 rather than the 640
    used in training; at 640 that washer would be about 20 px.

    confidence, from 0 to 1, is how sure the network is that a part of this
    kind is there. It says nothing about the size.

    Only the network itself runs on the graphics chip. Picking the detections and
    drawing their masks are many small steps, for which a Mac's GPU takes
    longer than its processor. fast=True also tries half precision and the
    processor at the start and keeps what is quickest; "runs_on" says what
    that was.

    detections counts what the model returned and dropped what each filter
    in clean() removed, summed over every call.
    """

    traced = None  # (input shape, the network recorded as one call)
    chip = 0.0     # seconds the network took for the last picture, without preparing it and drawing the masks

    def __init__(self, weights, tray, imgsz=1280, conf=0.25, device=None, fast=False):
        self.device, self.dtype = device or best_device(), torch.float32
        yolo = YOLO(weights)
        self.names = yolo.names
        self.net = yolo.model.fuse(verbose=False).float().eval()
        self.tray = tray
        self.imgsz = imgsz
        self.conf = conf
        self.detections = 0
        self.dropped = Counter()
        self.net.to(self.device)
        self.runs_on = self.device
        if fast:
            self._pick_fastest()

    def _pick_fastest(self):
        w, h = self.tray["page"]
        x = np.random.default_rng(0).integers(0, 255, (round(self.imgsz * h / w), self.imgsz, 3), np.uint8)
        x = cv2.GaussianBlur(x, (0, 0), 5)
        ways = [(self.device, torch.float32)]
        if self.device != "cpu":
            ways += [(self.device, torch.float16), ("cpu", torch.float32)]
        times, right = {}, None
        for way in ways:
            try:
                self.net.to(*way)
                self.device, self.dtype = way
                self._trace(x)
                out = [self.forward(x)[0] for _ in range(3)][-1]
                t = time.perf_counter()
                for _ in range(3):
                    self.forward(x)
                took = (time.perf_counter() - t) / 3
            except (RuntimeError, TypeError, NotImplementedError):
                continue  # this machine can't run it that way
            right = out if right is None else right
            if torch.isfinite(out).all() and (out[:, 4:7] - right[:, 4:7]).abs().max() < 0.05:
                times[way] = took
        self.device, self.dtype = min(times, key=times.get)
        self.net.to(self.device, self.dtype)
        self._trace(x)
        self.runs_on = ", ".join(f"{d}{' half precision' if k == torch.float16 else ''} {1000 * v:.0f} ms"
                                 for (d, k), v in sorted(times.items(), key=lambda q: q[1]))

    @torch.inference_mode()
    def _trace(self, small):
        """Record the network as a single call. Layer by layer, Python gives way to the window's thread at every step."""
        self.traced, x = None, self._input(small)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                whole = torch.jit.trace(_Whole(self.net), x, check_trace=False)
            whole(x)
            self.traced = x.shape, whole
        except Exception:  # without it the network runs layer by layer, as usual
            pass

    def _input(self, small):
        h, w = small.shape[:2]
        x = np.full((-(-h // 32) * 32, -(-w // 32) * 32, 3), 114, np.uint8)
        x[:h, :w] = small
        return torch.from_numpy(x).to(self.device).permute(2, 0, 1)[None].flip(1).to(self.dtype) / 255

    @torch.inference_mode()
    def forward(self, small):
        """The network's raw answer for a BGR picture: (candidates, mask prototypes), on the processor."""
        t, x = time.perf_counter(), self._input(small)
        boxes, protos = self.traced[1](x) if self.traced and self.traced[0] == x.shape else self.net(x)[0][:2]
        boxes, protos = boxes.float().cpu(), protos[0].float().cpu()
        self.chip = time.perf_counter() - t
        return boxes, protos

    def __call__(self, img):
        k = max(1, max(img.shape[:2]) / self.imgsz)
        small = img if k == 1 else cv2.resize(img, None, fx=1 / k, fy=1 / k, interpolation=cv2.INTER_AREA)
        boxes, protos = self.forward(small)
        found = non_max_suppression(boxes, self.conf, 0.7, nc=len(self.names))[0].numpy()  # strongest first
        c, h, w = protos.shape
        soft = (found[:, 6:] @ protos.numpy().reshape(c, -1)).reshape(-1, h, w).astype(np.float32)
        kept, dropped = clean([(self.names[int(f[5])], grow(m, f[:4], small.shape, img.shape), float(f[4]))
                               for f, m in zip(found, soft)], self.tray)
        self.detections += len(found)
        self.dropped.update(dropped)
        return kept


def grow(soft, box, small, shape):
    """A mask of 0 and 255 at the size shape, from the network's coarse one, whose pixels are 4 wide in the picture it saw.

    soft is above 0 where the part is. box is the part's (x0, y0, x1, y1) in
    that picture, whose shape is small; nothing outside it belongs to the part.
    """
    H, W = shape[:2]
    ky, kx = H / small[0], W / small[1]
    x0, y0 = max(int(box[0] * kx), 0), max(int(box[1] * ky), 0)
    x1, y1 = min(int(np.ceil(box[2] * kx)), W), min(int(np.ceil(box[3] * ky)), H)
    out = np.zeros((H, W), np.uint8)
    if x1 > x0 and y1 > y0:
        ax, ay = 4 * kx, 4 * ky
        M = np.float32([[ax, 0, (ax - 1) / 2 - x0], [0, ay, (ay - 1) / 2 - y0]])  # pixel centres to pixel centres
        big = cv2.warpAffine(soft, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[y0:y1, x0:x1] = (big > 0) * np.uint8(255)
    return out


def clean(found, tray, min_area_mm2=40, nested=0.6, min_width_mm=5):
    """Drop detections that can't be parts; return (kept, Counter of drops per rule).

    found is [(kind, mask, confidence)], highest confidence first. A detection goes if it
    is smaller than the smallest part (an M4 washer is about 49 mm2; a printed
    cell cross is about 2 mm2 and a cell number about 30), if less than
    ON_TRAY of it lies on the tray and it is mostly on a marker or narrower
    than min_width_mm (the model sometimes takes a marker or one of its white
    squares, the printed footer or the page's edge for a bolt), or if most of
    it lies inside a stronger detection (a bolt's head found again on its
    own). Rules are checked in that order.

    Anything else off the tray is kept: it may be a part lying over the edge,
    which the pipeline flags. Dropping it would leave it out unnoticed.

    Before nuts are sorted, look at min_area_mm2 again: an M5 nut on its side
    shows only about 38 to 41 mm2 (4.7 mm thick, 8 to 8.8 mm wide).
    """
    area, markers = tray_area(tray) > 0, marker_area(tray) > 0
    px = tray["px_per_mm"] ** 2
    kept, dropped = [], Counter()
    for kind, mask, conf in found:
        x, y, w, h = bounds(mask)
        box = np.s_[y:y + h, x:x + w]
        m = mask[box] > 0
        n = m.sum()
        if n < min_area_mm2 * px:
            dropped["smaller than a part"] += 1
        elif (m & area[box]).sum() < ON_TRAY * n and ((m & markers[box]).sum() > 0.5 * n
                                                 or _width(mask[box]) < min_width_mm * tray["px_per_mm"]):
            dropped["off the tray"] += 1
        elif any((m & (k[box] > 0)).sum() > nested * n for _, k, _ in kept):
            dropped["inside a stronger detection"] += 1
        else:
            kept.append((kind, mask, conf))
    return kept, dropped


def _width(mask):
    """Short side in px of the smallest box around the mask's largest piece."""
    cnts, _ = cv2.findContours(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return min(cv2.minAreaRect(max(cnts, key=cv2.contourArea))[1])
