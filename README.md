# VisionGauge

VisionGauge measures bolts and washers on a printed A4 tray from one top-down
phone photo and sorts them into M4, M5, M6 or M8. Parts that fit no size are
flagged. It is the EC-803 Computer Vision project at NUST SMME.

The classical side calibrates the camera, finds the four ArUco markers and
fits the tray homography with our own normalised DLT and RANSAC, then
measures each part with Canny edges and line and circle fits. YOLOv8n-seg
finds and masks the parts.

It has been checked on synthetic trays and on real photos from two phones; see
"Real photos". Only two bolts have been measured by hand so far, so on real parts we know how
consistent the sizes are, not how many hundredths of a mm they are off.

New here? `START_HERE.md` is the short guide to running it with your own phone.

## Setup

Mac with Apple silicon: double-click `setup_mac.command`, then `run_live.command`
(see `START_HERE.md`). It makes its own `.venv_mac` from `requirements-mac.txt`
and runs the model on the Mac's GPU.

Windows, Python 3.12:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m pip install --no-deps -e .

There is no GPU on the laptop. Training runs on Colab; inference runs on the CPU.

On a PC with an NVIDIA GPU, in PowerShell:

    py install 3.12
    py -V:3.12 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements-gpu.txt
    Get-Content requirements.txt | Where-Object { $_ -notmatch '^torch' } | Set-Content "$env:TEMP\req.txt"
    .venv\Scripts\python -m pip install -r "$env:TEMP\req.txt"
    .venv\Scripts\python -m pip install --no-deps -e .

A `.venv` can't be copied between computers; make a new one on each.

## Printing and photos

`python tools/make_printables.py` writes `printables/tray.pdf` and
`printables/checkerboard.pdf`. Print both at 100% and follow
`printables/photo_checklist.md` when taking photos. Caliper readings go in
`printables/caliper_readings.csv`.

The first printout was shrunk to 270 x 183 mm between the outer marker edges
instead of 273 x 186; the sheet in the photos of 28 December came out at full
size, judged by the A4 paper's edges. The spans of the sheet in use are under
`printed:` in `config/tray.yaml`, and `load_tray` scales the markers and cells to them
about the page centre, so the rectified image is in true mm. Synthetic
photos are drawn from the same scaled layout; the week 1 and week 2 checks
below ran before this, on the design size. `make_printables.py` always
draws the design size. The checkerboard square size only sets how far away
the board was; the lens values come out the same either way.

`python tools/capture.py board` and `python tools/capture.py tray` watch
`data/own/inbox` while you shoot. Each photo is checked for lens, size,
markers, height, tilt, blur and an unmoved layout, and good ones are filed.
See `docs/CAPTURE_GUIDE.md`.

## Calibration

    python tools/calibrate_camera.py calib/images --out calib/camera.npz

## Running it

    python -m visiongauge photos\tray_01.jpg --out results\run
    python -m visiongauge photos --out results\run --seg otsu

Input is one photo or a folder, JPEG, PNG or iPhone HEIC. For each photo it writes
`<photo>_annotated.jpg`, the top-down tray with every part outlined (green
sorted, red flagged) and boxed, the fitted lines and circles drawn in blue and
the counts in a strip below, and adds a row per part to `measurements.csv`:
cell, kind, size, nominal length, flag, detection confidence, the measured
diameters and length, and the position on the tray in mm.

It also prints a count table per photo and writes it to `counts.csv`. Parts
flagged for a re-shoot count as "uncertain" and parts that fit no size as
"suspicious", so the total is always the number of parts found. A bolt whose
diameter fits M8 counts as M8 even if its length isn't a standard one. A photo
that couldn't be measured has no counts, only a reason in `measurements.csv`.
Counts aren't added up over photos, since several may show the same parts.

The detection confidence is how sure the network is that a bolt or washer is
there. It is not confidence in the size: the size comes from the measurement,
and a doubtful one is flagged instead.

Options: `--seg yolo|otsu` picks the network or the classical baseline,
`--no-undistort` and `--homography similarity` run the two ablations below,
and `--no-corrections` skips the caliper offsets in `config/corrections.yaml`.

Two corrections run by default, both added after the first real photos:

- **Height** (`height.py`). A bolt lies above the paper, so it looks bigger
  than it is, more so near the edge of the photo. The camera position comes
  from the markers and the focal length (from the calibration, or roughly
  from the photo's EXIF). Synthetic parts are flat, so use `--no-height` on
  synthetic photos, including the dry run below. Washers are corrected for
  the thickness of the nearest standard washer.
- **Shadows** (`shadow.py`). For parts darker than their surroundings, such
  as black bolts on white paper, shadows are cut out of the masks and
  detections that are only a shadow are dropped. `--no-shadows` turns it off.

Two safeguards, both from the second batch of real photos:

- **Lens.** Without a calibration, photos from an ultrawide lens are refused:
  the phone crops them to look like 1x but still writes 13 mm in the file, so
  the height correction went too far and M8 bolts read as M6. With one, photos from a clearly
  different lens are refused. The lens comes from the photo's EXIF, so a file
  without lens data can't be checked and gets a warning. A refused photo has
  one row in the CSV with the reason. If the phone showed 1x and switched lens
  by itself, `--as-1x` measures such photos with 1x's focal length. Don't use
  it for real 0.6x photos: their sizes would be wrong.
- **Tray edge.** A part with less than 97% of its outline inside the marker
  frame is flagged for a re-shoot. It used to be left out without a word when
  more than a tenth of it was outside. Something there that is as bright as the
  paper, such as a pen mark, is ignored.

### Live view

    python -m visiongauge.live

This examines the tray through an iPhone on a Mac, found by itself (its screen
over the USB cable with the Camera app open, Continuity Camera, or an app such
as Camo; see `camera.py`), or a phone or webcam that Windows shows as a camera. `--list` shows
the cameras and `--camera` picks one by number or name. The camera's picture is
on the left, the measured tray with its counts and the frames per second on the
right. Every part carries its name, its size and what was measured in mm. A new
result is saved by itself once everything is decided and nothing has changed for
2.5 seconds, or for 8 seconds if a part gets no size or a hand is in the picture;
space or `s` saves at once. One run takes as many pictures as you like: change the
parts, or put the phone down and hold it over the sheet again. If the phone stops
sending its picture, for example after it was locked, it is connected again. The pictures go to
`results/for_report/1_live_view`, the camera's own picture and both tables to
`details` in there. `r` starts again, `b` calibrates the lens
with the checkerboard, `c` changes camera, `q` quits.

- Hold the phone sideways and fill the picture with the tray. The feed is
  1280 x 720 at most, about 3 px per mm. Upright it is under 2, enough to find
  bolts but not to size them.
- The bar on top shows how many markers are found and whether the tray gets
  enough detail; found markers are outlined in green.
- A bolt gets a size once three frames agree on it and hardly any disagree.
  Frames that are only unsure don't count against it. Allow 20 to 30 seconds.
- Only one program can use the camera at a time.
- On four iPhone photos shrunk to video sizes, with the sheet as high as the
  picture, 24 of 24 bolts were sized right at 1080 and at 720 lines, but about
  half the washers at 1080 and a quarter at 720, in a single frame. None got a
  wrong size. The live view lets several frames vote, which settles more. At 480 lines most
  bolts got no size either. A focal length 25% off changed at most 2 of 24.
- Over the cable the Mac sees the iPhone's screen, so what the Camera app draws on
  it is in the picture. The grid's lines are painted over (`without_grid`), and
  what is found under the zoom buttons is left out: keep parts away from the
  outlined strip. The level's cross isn't removed; turn Level off in Settings >
  Camera.
- Video carries no lens data, so an uncalibrated camera is taken to be at 1x.
- Keep other things off the tray: keys and a watch strap were found as bolts,
  though they stayed "uncertain".

A photo has four times the detail and stays the better choice for results.

### Washers in the live view

A shiny rim melts into the white paper, so live a 24 mm washer read 22.5 mm. With
limits equally wide on both sides it passed for the 22 mm one, M6 instead of M8.
The wide washers' limits now reach further down than up (`washer_d2_wide_low`).
They were set on our own two washers, so they need a check on others.

## Sorting

A bolt whose head, tip or shadow check fails still gets its size if its thread
pitch (`thread.py`) names the size nearest its diameter. Its length is left
out and the flag starts with "length not measured".

`config/sizes.yaml` holds the ISO 4017 bolt dimensions, the washers of ISO 7089
(normal), ISO 7093-1 (large) and ISO 7094 (extra large),
the standard bolt lengths, and our acceptance bands. A bolt is M4, M5, M6 or M8
if its measured crest diameter lies within 0.3 mm of that size's 6g
major-diameter range, and its nominal length is the nearest standard length
if that is within 0.8 mm. A washer needs its hole within 0.4 mm (0.6 mm
in the two large series) and its outside within 0.5 mm of the ISO values. The
band for the large ones is wider because their rounded rims and thickness hide
part of the hole; it was widened from 0.4 on the real washer photos below. Anything else is
"suspicious", flagged with the reason, for the reject bin. The bands are ours, wide enough for the
measurement error, not ISO tolerances.

A part whose outline the fits couldn't find whole gets "separate and
re-shoot" instead of a size, because another part may be lying across it.
Parts that only touch are measured as usual. The fits report how much of
each outline they found, as a share from 0 to 1, and a part goes to re-shoot
when one of these is below its limit:

| check | what it measures | limit |
|---|---|---|
| bolt edges | share of the shank where the weaker crest line has an inlier, per 1.5 mm | 0 (off) |
| bolt thread | depth of the thread's zigzag on the shallower side, as a share of the deeper side; low when a dark shadow hides one side | 0.40 |
| bolt head | share of the weaker shoulder under the head with edge points, per 0.25 mm | 0.60 |
| bolt tip | share of the tip's end face with edge points, per 0.25 mm | 0.30 |
| washer outer | share of the outer circle with inliers, per 5 degrees | 0.65 |
| washer hole | share of the hole's circle with inliers, per 5 degrees | 0.60 |

A bolt with no head found at all, or a washer with no hole, also goes to
re-shoot. The limits come from `tools/pick_outline_limits.py` on synthetic
trays that are not the ones reported below (seed 2, model masks, 8 trays per
scene and background). It picks each limit to minimise wrong sorts plus a
quarter of a wrong sort for every re-shoot, so it only raises a limit while
that turns at least one wrong sort into a flag for every three good sorts it
gives up. On those trays the checks took wrong sorts from 63 of 358 measured
parts to 12, and flagged 85. All 14 wrong sorts of parts that really lay
under another part were flagged.

The edge limit came out at 0. With the head and tip checks on, raising it
only flagged bolts that were sorted right: 11 of them at a limit of 0.7, and
37 at 0.9 to catch 2 wrong ones.

Most flags land on parts that nothing lies on: 63 of the 85, and 37 of those
would have been sorted wrong. Nearly all of them are bolts on white paper
whose head check fails, 39 of the 86 free bolts there, 24 of them wrong
without the check. White paper is where the model's bolt masks are worst
(see the bolt length errors in the week 3 tables). The hole check also flags
12 free washers on white paper, 4 of them wrong without it.

All 12 wrong sorts left are bolts with a complete outline. Ten are off-size
bolts that were given a size. The generator makes those 0.4 to 0.6 mm
thinner or thicker than a size's 6g range, which can put them inside a
neighbouring size's band (M5's ends at 5.28 mm, M6's starts at 5.49 mm), and
the diameters read 0.1 to 0.15 mm thin with no caliper offset in the
synthetic runs. Neither is something an outline check should catch. The
other two are an M6 and an M8 bolt on white paper.

## Training data

The datasets come from Roboflow Universe and need an API key in the
environment:

    $env:ROBOFLOW_API_KEY = [Environment]::GetEnvironmentVariable('ROBOFLOW_API_KEY', 'User')
    python tools/fetch_datasets.py
    python tools/prepare_dataset.py --zip

Upload `data/visiongauge_yolo.zip` to `MyDrive/visiongauge/` and run
`notebooks/train_yolov8n_seg.ipynb` on a Colab GPU.

All three datasets are CC BY 4.0:

- [Factory_Seg](https://universe.roboflow.com/new-workspace-4yair/factory_seg), version 2
- [Seagrass](https://universe.roboflow.com/seagrass-1m5bu/seagrass-w8t7r) (nuts, bolts, washers), version 6
- [Nuts and Bolts](https://universe.roboflow.com/jente-kleinh/nuts-and-bolts) by Jente KleinH, version 2

`prepare_dataset.py` maps every bolt and screw type to `bolt`, washers and
spring washers to `washer`, and keeps `nut`. It ignores the Roboflow splits:
63 groups of copies of one photo sat in more than one of them. Copies are
grouped by source name and thumbnail similarity, each group goes to one
split, and val and test keep one image per group.

Train groups also get a copy on a light paper background. Label polygons are
solid, so washer and nut holes are found from the pixels: a background-coloured
blob near the part's centre, fitted with an ellipse and filled with paper. A
photo where any hole isn't found gets no paper copy, since a dark hole on
white paper would mislead the model. In the 2026-12-13 run, 1681 of 3052
holes were found, 548 photos got a paper copy (212 of them with washers or
nuts) and 629 were skipped.

| split | groups | images | bolt | washer | nut |
|---|---|---|---|---|---|
| train | 1177 | 3636 | 5884 | 4545 | 2889 |
| val | 147 | 147 | 302 | 208 | 194 |
| test | 147 | 147 | 327 | 226 | 193 |

## Week 1 check

    python tools/check_week1.py --trays 20 --boards 15

This renders 15 checkerboard and 20 tray photos from one simulated phone
(2000 x 1500 px, k1 = -0.147, tilt up to 20 degrees), calibrates from the
boards and rectifies the trays. A 5 mm grid of tray points goes through the
true camera into each photo and back through the pipeline; the error is how
far each point lands from where it started.

| setup | mean error | max error |
|---|---|---|
| our DLT and RANSAC, undistorted | 0.0148 mm | 0.0639 mm |
| cv2.findHomography, undistorted | 0.0148 mm | 0.0635 mm |
| our DLT and RANSAC, no undistortion | 1.294 mm | 2.740 mm |

Our homography and OpenCV's never differ by more than 0.026 mm. Calibration
reached 0.028 px RMS, with fx 1659.06 against a true 1659.24 and k1 -0.1469
against -0.1467. Synthetic parts are flat drawings on a perfectly flat, true
to scale page, so real photos will do worse.

## Training

YOLOv8n-seg, starting from the COCO weights, 100 epochs at 640 px on a Colab
T4 (`notebooks/train_yolov8n_seg.ipynb`). The weights are `models/best.pt`;
curves and plots are in `results/training/`. On the held-out splits:

| split | class | box AP50 | mask AP50 | mask AP50-95 |
|---|---|---|---|---|
| val | all | 0.981 | 0.979 | 0.806 |
| val | bolt | 0.983 | 0.978 | 0.804 |
| val | washer | 0.967 | 0.967 | 0.817 |
| val | nut | 0.993 | 0.993 | 0.797 |
| test | all | 0.989 | 0.987 | 0.844 |
| test | bolt | 0.980 | 0.976 | 0.822 |
| test | washer | 0.988 | 0.985 | 0.865 |
| test | nut | 1.000 | 1.000 | 0.846 |

These are public photos, mostly on dark backgrounds, so they say little about
our white tray. `segment.py` also drops detections that can't be parts: markers and print off
the tray, smaller than an M5 washer, or mostly inside a stronger detection.
On a synthetic white tray the model took a marker square, the footer text and
the cell crosses for bolts until these filters went in. The minimum area is
40 mm2 (an M5 washer is about 57). Check it before nuts are sorted: an M5 nut
on its side shows only about 38 to 41 mm2.

## Measurement

Masks only locate a part. `measure.py` takes Canny edges within 0.8 mm of the
mask outline, moves each to the sub-pixel peak of the gradient, and drops soft
edges, which are lamp shadows rather than parts. Bolts: RANSAC lines through
the outermost edge in each 1.5 mm window on both sides give the crest
diameter; the head's underside and the tip's end face give the length.
Washers: RANSAC circles give the outer and hole diameters.

## Week 2 check

    python tools/check_week2.py --trays 15 --boards 15 --model models/best.pt

Synthetic 12 MP photos (4000 x 3000) of trays with M5, M6 and M8 parts and
some off-size ones, with lamp shadows, on white paper and on a dark card
(grey level 50). The same measurement code runs on masks from four sources:
the exact outline, the outline drawn at YOLO's 640 px mask resolution
("rough"), the Otsu baseline and the trained model. Errors are in mm.

| background | masks | measured of | missed | extra | bolt d MAE | bolt L MAE | hole MAE | outer MAE | worst |
|---|---|---|---|---|---|---|---|---|---|
| white paper | exact | 84 of 86 | 0 | 0 | 0.114 | 0.008 | 0.050 | 0.032 | 0.354 |
| white paper | rough | 84 of 86 | 0 | 0 | 0.115 | 0.030 | 0.050 | 0.030 | 0.450 |
| white paper | Otsu | 64 of 86 | 11 | 6 | 0.224 | 0.165 | 0.155 | 0.157 | 4.361 |
| white paper | YOLO | 82 of 86 | 1 | 3 | 0.205 | 0.668 | 0.050 | 0.031 | 16.098 |
| dark card | exact | 95 of 95 | 0 | 0 | 0.144 | 0.002 | 0.011 | 0.002 | 0.187 |
| dark card | rough | 95 of 95 | 0 | 0 | 0.144 | 0.005 | 0.011 | 0.002 | 0.187 |
| dark card | Otsu | 95 of 95 | 0 | 0 | 0.144 | 0.002 | 0.011 | 0.002 | 0.187 |
| dark card | YOLO | 94 of 95 | 1 | 2 | 0.146 | 0.653 | 0.011 | 0.002 | 15.587 |

On the laptop CPU the model takes 1.17 s per tray at 1280 px, Otsu 0.072 s,
and measuring a part 0.029 s. The model returned 463 detections; the filters
removed 234 smaller than a part, 44 off the tray and 1 inside a stronger
detection.

These numbers come from a rerun on 2026-12-14, after the generator gained
the week 3 layouts and the minimum area went from 25 to 40 mm2. The new
generator draws different trays from the same seed, so they differ from the
first week 2 run.

What this shows, with the caveat that synthetic parts are flat grey drawings:

- On the dark card every mask source measures equally well. Shadows barely
  show on it, and the measurement doesn't depend on mask quality.
- The model's masks for long bolts are sometimes partial: the head alone, or
  a shank with gaps, and then length and diameter go wrong. Four bolts on
  white paper and two on the dark card were off by more than 1 mm, the worst
  by 16.1 and 15.6 mm. Whether real bolts do the same is for the real photos
  to settle.
- Otsu on white paper merges shadows into parts.
- Two bolts on white paper weren't measured even with exact masks. Their grey
  matched their own shadow, so one side had no edge at all; the sorter flags
  them as not measured instead of guessing.
- With exact masks on the dark card, every bolt diameter reads small, by
  0.10 to 0.19 mm (0.144 on average): blur rounds the thread crests. On white
  paper they scatter more, from 0.20 mm small to 0.35 mm large. The offset is
  fitted to caliper readings (see Real photos), not to synthetic data.

## Week 3 check: touching parts, shiny parts, ablations

    python tools/evaluate.py --trays 8 --model models/best.pt

This runs the whole pipeline (undistort, rectify, segment, measure, sort) on
synthetic 12 MP photos from one simulated phone, calibrated from 15 synthetic
boards. There are 8 trays per scene and background, each with 6 to 10 parts
and about 15% of them off-size, all with lamp shadows. The scenes:

- apart: parts at least 3 mm from each other
- touching, shiny: most parts laid against another (gap under 0.2 mm), and
  half the parts carry highlights brighter than the paper
- overlapping, shiny: most parts lie 1 to 2 mm onto another, half shiny

The trays were drawn at the first print's size (270 x 183 mm, see Printing
and photos). Each part is counted once as correct (right kind, size and nominal
length, or called a misfit when it is off-size), wrong (a size or misfit
call that is not right), flagged (sent to "separate and re-shoot") or missed.
The last two columns are the same run with the outline check turned off.
Merged counts detections that cover two or more parts. Errors are in mm,
over the parts that were found; seconds per photo include undistortion and
rectification of the 12 MP photo, on the laptop CPU.

| background | scene | setup | parts | correct | wrong | flagged | missed | wrong without the check | flagged without |
|---|---|---|---|---|---|---|---|---|---|
| white paper | apart | YOLO | 65 | 47 (72%) | 2 | 14 | 2 | 5 | 1 |
| white paper | apart | Otsu | 65 | 45 (69%) | 2 | 10 | 8 | 4 | 2 |
| white paper | touching, shiny | YOLO | 64 | 36 (56%) | 5 | 20 | 3 | 15 | 3 |
| white paper | touching, shiny | Otsu | 64 | 8 (12%) | 1 | 8 | 47 | 3 | 3 |
| white paper | overlapping, shiny | YOLO | 62 | 33 (53%) | 2 | 25 | 2 | 13 | 3 |
| white paper | overlapping, shiny | Otsu | 62 | 2 (3%) | 2 | 12 | 46 | 6 | 4 |
| dark card | apart | YOLO | 62 | 59 (95%) | 0 | 3 | 0 | 0 | 1 |
| dark card | apart | Otsu | 62 | 62 (100%) | 0 | 0 | 0 | 0 | 0 |
| dark card | touching, shiny | YOLO | 64 | 49 (77%) | 3 | 12 | 0 | 9 | 2 |
| dark card | touching, shiny | Otsu | 64 | 49 (77%) | 3 | 2 | 10 | 3 | 2 |
| dark card | overlapping, shiny | YOLO | 68 | 49 (72%) | 0 | 19 | 0 | 8 | 6 |
| dark card | overlapping, shiny | Otsu | 68 | 8 (12%) | 1 | 3 | 56 | 1 | 3 |

| background | scene | setup | merged | bolt d MAE | bolt L MAE | hole MAE | outer MAE | s/photo |
|---|---|---|---|---|---|---|---|---|
| white paper | apart | YOLO | 0 | 0.432 | 0.639 | 0.042 | 0.030 | 2.18 |
| white paper | apart | Otsu | 1 | 0.101 | 0.046 | 0.048 | 0.037 | 0.80 |
| white paper | touching, shiny | YOLO | 0 | 0.649 | 2.000 | 0.109 | 0.108 | 1.97 |
| white paper | touching, shiny | Otsu | 14 | 0.452 | 0.777 | 1.488 | 2.163 | 0.97 |
| white paper | overlapping, shiny | YOLO | 0 | 0.556 | 1.342 | 0.182 | 0.079 | 1.82 |
| white paper | overlapping, shiny | Otsu | 10 | 1.262 | 0.430 | 0.692 | 0.787 | 0.96 |
| dark card | apart | YOLO | 0 | 0.151 | 0.004 | 0.012 | 0.002 | 1.55 |
| dark card | apart | Otsu | 0 | 0.149 | 0.003 | 0.012 | 0.002 | 0.76 |
| dark card | touching, shiny | YOLO | 0 | 0.153 | 0.462 | 0.012 | 0.006 | 1.64 |
| dark card | touching, shiny | Otsu | 5 | 0.142 | 0.303 | 0.012 | 0.005 | 0.72 |
| dark card | overlapping, shiny | YOLO | 0 | 0.317 | 1.720 | 0.012 | 0.009 | 1.63 |
| dark card | overlapping, shiny | Otsu | 13 | 0.154 | 0.002 | 0.011 | 0.005 | 0.54 |

Over all 385 parts the outline check took the model's wrong sorts from 50 to
12, and its flags from 16 to 93; correct sorts fell from 312 to 273. Most of
the drop in wrong sorts is in the hard scenes: on white paper from 15 to 5
(touching) and 13 to 2 (overlapping), on the dark card from 8 to 0
(overlapping). With Otsu, wrong sorts went from 17 to 9.

With the parts apart on the dark card, Otsu sorts every part right at about
half the model's time per photo. Once parts touch or overlap, Otsu returns
one blob for a cluster (up to 14 merged detections per scene) and misses
most of them: 56 of 68 parts on the dark overlap trays, 47 of 64 on white
touching. The model misses at most 3 parts per scene. On white paper Otsu
also takes in shadows and the lamp's brightness falloff. The model's own
weak spot is white paper too: long bolts get partial masks, which is where
the bolt length errors of 0.6 to 2 mm come from. On the seed 2 trays the
head check flagged 39 of the 86 white-paper bolts that nothing lay on, 24 of
which would have been sorted wrong (see Sorting). A flagged part costs a second photo; a wrong one goes into the wrong
bin, which is why the check is on.

Ablations, on the apart scene with the model:

| background | setup | correct | wrong | flagged | missed | bolt d MAE | bolt L MAE | hole MAE | outer MAE |
|---|---|---|---|---|---|---|---|---|---|
| white paper | full pipeline | 47 (72%) | 2 | 14 | 2 | 0.432 | 0.639 | 0.042 | 0.030 |
| white paper | no undistortion | 48 (74%) | 4 | 10 | 3 | 0.342 | 1.139 | 0.070 | 0.041 |
| white paper | one px/mm scale, no homography | 16 (25%) | 22 | 24 | 3 | 0.584 | 2.109 | 0.258 | 0.422 |
| dark card | full pipeline | 59 (95%) | 0 | 3 | 0 | 0.151 | 0.004 | 0.012 | 0.002 |
| dark card | no undistortion | 59 (95%) | 1 | 2 | 0 | 0.271 | 0.551 | 0.032 | 0.044 |
| dark card | one px/mm scale, no homography | 27 (44%) | 12 | 23 | 0 | 0.302 | 0.999 | 0.274 | 0.381 |

"One scale" fits a single rotation, offset and px/mm to the 16 marker
corners, which is what a ruler in the photo would give. With the phone
tilted up to 15 degrees the scale differs across the tray: correct sorts
drop to 25% and 44%, and wrong sorts rise to 22 and 12. Skipping
undistortion leaves the counts almost unchanged here but raises the errors
on the dark card (bolt length MAE 0.004 to 0.551 mm, outer diameter 0.002
to 0.044 mm), because this simulated lens is mild (k1 = 0.040 against week
1's -0.147); a real phone's lens decides how much it matters.

Across every model run in this evaluation the model returned 1210
detections. The filters in `segment.py` removed 461 smaller than a part, 98
off the tray and 11 lying inside a stronger detection.

## Real photos

Two phones so far: a Galaxy S23 Ultra (`docs/AUDIT.md` has those results) and
an iPhone 18 Pro Max. Only two bolts were measured by hand (next section), so
"right" below means the size that the part gets in nearly every photo, not a
measured truth.

### Two bolts measured by hand, 2026-12-29

This is a check on two bolts, not an accuracy figure for the whole system. The
hand readings are one per bolt. The bolts are socket head cap screws, and the
hand lengths are taken to include the head, which is nominally as high as the
thread is wide (ISO 4762: 5 mm on M5, 8 mm on M8). VisionGauge measures the
length under the head, so that height is subtracted here.

| bolt | quantity | by hand | VisionGauge | difference |
|---|---|---|---|---|
| M5 x 20, 19 photos | diameter | 4.92 | 4.80 (4.76 to 4.84) | -0.12 |
| | length under the head | 24.8 - 5 = 19.8 | 19.92 (19.82 to 20.01) | +0.12 |
| M8 x 20, one of four | diameter | 7.8 | 7.71, 7.71, 7.94, 8.02 | -0.09 to +0.22 |
| | length under the head | 27.5 - 8 = 19.5 | 19.65, 19.78, 19.93, 20.25 | +0.15 to +0.75 |

All in mm, without caliper offsets. Which of the four M8 bolts was measured
isn't known, so the averages of all four are given (19 to 32 photos each).
The hand readings agree with the sizes that VisionGauge gave, M5 and M8. The
length rows depend on the nominal head height, which wasn't measured. Three
more hand readings (8.9 and 4.2, 14.4 and 7, 10 and 5.2 mm) fit M5, M8 and M6
nuts. VisionGauge now sizes nuts, but these readings aren't matched to photos.

### Fine-tuned model, 2026-12-29

`models/best.pt` is the model from "Training" above, trained 8 more epochs at
960 px with the backbone frozen; the earlier one is `models/best_public.pt`.
The training set (`tools/make_tray_set.py`):

- 390 new layouts of 194 real bolt cut-outs from 35 tray photos, with real
  washers and nuts cut out of checkerboard photos (`tools/cut_from_board.py`)
  and drawn washers, on the real paper; some parts touch a bolt.
- those 35 tray photos themselves, labelled by the earlier model.
- 8 photos of the empty sheet.
- 250 of the public images, so that it doesn't forget them.

It was then tested on photos and parts of the set kept apart:

| test | | earlier model | fine-tuned |
|---|---|---|---|
| 40 made trays with other cut-outs | bolts found of 165, and false ones | 165, 6 | 165, 0 |
| | washers found of 259, and false ones | 255, 12 | 258, 2 |
| | nuts found of 62, and false ones | 54, 4 | 58, 0 |
| public test set | mask mAP50 | 0.987 | 0.988 |
| 32 iPhone photos of the marker sheet | bolts found of 177, and false ones | 177, 0 | 177, 0 |
| | washers found of 16, and false ones | 16, 0 | 16, 0 |
| | nuts found of 50, and false ones | 50, 0 | 50, 0 |
| 5 S23 Ultra photos | bolts sized of 60 | 59 | 59 |

So on the real photos both models are equally good; the gain shows on harder
trays with small and touching parts, which are partly drawn.

### Third model, 2026-12-29

The model above was trained 6 more epochs at 960 px on 840
pictures: 450 new layouts with 1,500 bolts, washers and nuts cut out of the
public images (`tools/cut_from_public.py`; the Roboflow sets listed under
Training data, CC BY 4.0) next to our own cut-outs, the 35 tray photos, 250
public images, about 97 of the earlier layouts and 8 empty sheets. At 960 px:

| test | | second model | third model |
|---|---|---|---|
| 145 M5 nuts on made trays | seen as nuts, as washers | 107, 38 | 125, 20 |
| 129 M6 nuts on made trays | seen as nuts, as washers | 121, 8 | 124, 5 |
| made trays with other cut-outs | washers missed of 271, false ones | 4, 8 | 2, 4 |
| public test set | mask mAP50 | 0.988 | 0.989 |
| 32 iPhone photos | bolts sized right of 177, wrong | 172, 0 | 173, 0 |

### Fourth model: things that are not parts, 2026-12-29

The third model took pens and other dark objects for bolts: it knew three kinds
of part and little else. `models/best.pt` is that model trained 4 more epochs
at 960 px on 723 pictures, 480 of them trays with 1 to 4 other things on them and
no label for those (`tools/add_background.py`): drawn pens and small boxes, and
cut-outs from COCO val2017 (scissors, cutlery, remotes, phones ...; sources and
licences in `docs/background_sources.csv`, some are non-commercial). At 990 px:

| test | | third model | fourth model |
|---|---|---|---|
| 40 made trays with other objects, none used in training | false parts, on how many trays | 56, 29 | 9, 6 |
| | real parts missed of 458 | 0 | 1 |
| 3 live pictures, 2 with a pen and a servo motor | false parts | 3 | 0 |
| 32 iPhone photos | bolts sized right of 177, wrong | 172, 0 | 173, 0 |
| | washers of 16, nuts of 50 found | 16, 50 | 16, 50 |
| 145 M5 nuts on made trays | seen as nuts, as washers | 128, 17 | 130, 15 |
| public test set | mask mAP50 | 0.989 | 0.985 |

The live view also stops naming things it can't measure: until a part has a size
it says "checking".

Other things on the sheet get a purple box that says "object not identified" and
aren't counted as parts. The network isn't used for this: `objects.py` looks for
whatever is darker than the paper, coloured or sharply outlined, and lies on no
part. On 5 live pictures it found the pen and the servo motors (6 of 6) and
nothing else, and on 40 iPhone photos without other things it found none. Its
limits were set on these same pictures. White things on the white paper, and
things smaller than about 7 x 7 mm, can be missed.

The very first model saw 138 of the M5 nuts as nuts, so small nuts are the price
of the fine-tuning on washers, and an M5 nut can still pass for a small washer.
The live view shrinks the tray to 990 px, exactly a third, which is quicker to
make; the results are the same.

### Sizes on the iPhone photos

| | parts | right size | no size | wrong size |
|---|---|---|---|---|
| bolts | 177 | 172 (97%) | 5 | 0 |
| washers | 16 | 16 (100%) | 0 | 0 |
| nuts | 50 | 50 (100%) | 0 | 0 |

- The five bolts without a size had too little of their outline in the clear,
  mostly an M6 bolt that lies against a nut. The program asks for a new photo instead of guessing.
- These are 32 photos of three nearly equal layouts, with one M6 and one M8
  washer in 8 of them. They show that the results repeat, not how it does on
  other washers. Small washers (ISO 7089) have only been tried drawn.
- The hole's limits in `config/sizes.yaml` were widened on these same washer
  photos, so they can't confirm that choice.
- The nuts are all M8: 12.5 mm across the flats on average, against 13 by ISO.
- Holes read 6.1 to 7.7 mm on the M6 washer: from the side, its thickness hides
  part of the hole. The outside, 21.5 to 22.0 mm, is much steadier. Hold the
  phone straight above the sheet for the best holes.
- Of the 188 drawn washers on the made trays 172 were sized right, 13 fitted no
  size, 1 was uncertain and 2 got a wrong size. Mean error 0.15 mm (hole) and
  0.07 mm (outside).
- Nuts get a size from their width across the flats, read from the mask's outline
  (`fit_nut`). That is good enough to tell M5, M6 and M8, not to gauge a nut.

### More of our own photos

Fine-tuning on our own photos:

    python tools/prelabel.py photos\training --out data\own_prelabel
    python tools/prelabel.py photos\evaluation --out data\own_prelabel

`prelabel.py` undistorts and rectifies each photo exactly as the pipeline
does, runs the current model, and writes YOLO polygon labels of the top-down
tray, plus previews with the masks drawn. Import `data/own_prelabel` into
Roboflow or CVAT, fix the masks, and export as YOLOv8 segmentation. Then

    python tools/split_own.py data\own_fixed --zip

splits by photo: each photo lands whole in train, val or test (70/15/15), and
every evaluation photo goes to test. The same physical part appears in
photos on both sides of the split; what is held out is the photo. Upload
`data/own_yolo.zip` and run the fine-tuning cells at the end of the Colab
notebook. They start from `best.pt` with the backbone frozen, and report mask
mAP50 per class on our val and test photos before and after, and on the
public test set after, to show whether anything was forgotten.

Caliper evaluation:

    python -m visiongauge photos\evaluation --out results\evaluation --no-corrections   # add --no-height for the dry run
    python tools/evaluate_real.py results\evaluation\measurements.csv --write-corrections

Each part in `evaluation_layout.csv` is matched to the detection in its cell
and compared with `caliper_readings.csv`. The correction is a fixed offset
per quantity (bolt diameter, bolt length, hole, outside), the median of
measured minus caliper. It is checked by leave-one-part-out: every photo of a
part is corrected with an offset fitted on the other parts only, and the
error after that is what we report. `--write-corrections` then fits the offsets on all parts and saves them to
`config/corrections.yaml` for the command-line tool to use on new photos.

### Dry run on synthetic photos

`python tools/make_dry_run.py` makes a stand-in set: 12 synthetic parts
shuffled through the cells in 5 photos (60 placements), alternating white
paper and dark card, with true sizes in place of caliper readings, and 6
training photos with touching parts. Run through the commands above, it
gave:

| quantity | readings | parts | median error | MAE raw | max raw | MAE leave-one-part-out | median abs after | max after |
|---|---|---|---|---|---|---|---|---|
| bolt L | 27 | 6 | -0.002 | 0.004 | 0.012 | 0.004 | 0.003 | 0.013 |
| bolt d | 27 | 6 | -0.129 | 0.126 | 0.181 | 0.025 | 0.023 | 0.068 |
| washer d1 | 26 | 6 | -0.018 | 0.027 | 0.090 | 0.018 | 0.010 | 0.072 |
| washer d2 | 26 | 6 | +0.003 | 0.015 | 0.064 | 0.015 | 0.007 | 0.061 |

Of the 60 placements, 53 were sorted right, 6 went to re-shoot, 1 was missed
and none was sorted wrong, with or without the correction. These photos are
drawn on the 270 x 183 mm tray, so set `printed: [270, 183]` to repeat this,
or make new ones with `tools/make_dry_run.py`. Bolt diameters read 0.13 mm thin before the
correction, the same thin-crest bias as on the synthetic trays; the
leave-one-part-out offset brings the error to 0.025 mm. The offset is a
median so that one bad mask can't shift every part. Pre-labelling and the
split ran on an earlier version of these photos, drawn on the design-size
tray: 95 masks for the 11 photos, with 4 photos in train, 1 in val and 6 in
test, all 5 evaluation photos among them. This only shows the tools work
end to end; synthetic parts say nothing about how far our calipers and the
camera disagree.

## Tests

    python -m pytest tests
