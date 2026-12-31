# VisionGauge

VisionGauge measures bolts, washers and nuts from a phone photo or live camera view and tells you their size: M4, M5, M6 or M8. It is our EC-803 Computer Vision project at NUST SMME.

![Example result: every part named, measured in mm and counted](docs/example_result.jpg)

## How it works

1. Four ArUco markers on a printed A4 sheet give the scale and correct the camera angle.
2. A YOLOv8n-seg network finds the bolts, washers and nuts.
3. Edge detection with line and circle fits measures each bolt and washer in millimetres. In the live view, the thread spacing also helps decide a bolt's size, because video makes bolts look thinner. Nuts are measured across their flats.
4. The measurements are matched to standard ISO sizes. Parts that can't be measured reliably are marked "uncertain" instead of guessed.

## Run it

**Mac (M1 or later) with an iPhone:** print `printables/tray.pdf` at 100%, double-click `setup_mac.command` once, then `run_live.command`.

**Measure a photo:** after the setup, run this in the project folder:

    .venv_mac/bin/python -m visiongauge sample_photo --out results/sample

[START_HERE.md](START_HERE.md) has the full steps, including Windows with an Android phone, and help when something goes wrong.

## Results

On 32 iPhone photos of three similar layouts:

| Parts | Seen | Right size | No size given | Wrong size |
|---|---|---|---|---|
| Bolts | 177 | 172 | 5 | 0 |
| Washers | 16 | 16 | 0 | 0 |
| Nuts | 50 | 50 | 0 | 0 |

These are the same few parts photographed many times, so they show that results repeat, not how it does on every bolt. Only two bolts have been checked by hand. M4 parts, small washers and M5 nuts haven't been sized on real photos yet.

## What's in the repo

| Folder | Contents |
|---|---|
| `visiongauge/` | the program |
| `models/` | the trained network |
| `config/` | tray layout and size limits |
| `printables/` | the marker sheet and the calibration checkerboard |
| `sample_photo/` | a photo to try it on |
| `tools/`, `notebooks/` | dataset preparation, training and evaluation |
| `tests/` | run with `python -m pytest tests` |

## Credits

- Training photos, all CC BY 4.0: [Factory_Seg](https://universe.roboflow.com/new-workspace-4yair/factory_seg), [Seagrass](https://universe.roboflow.com/seagrass-1m5bu/seagrass-w8t7r) and [Nuts and Bolts](https://universe.roboflow.com/jente-kleinh/nuts-and-bolts) by Jente KleinH.
- Pictures of other objects from COCO val2017, with their sources and licences in [docs/background_sources.csv](docs/background_sources.csv). Some are non-commercial.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics).
- AI tools were used in this project.
