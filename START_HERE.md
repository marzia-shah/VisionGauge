# VisionGauge: start here

VisionGauge looks at bolts and washers on a printed sheet through your phone's camera, and
tells you how many are M4, M5, M6 and M8. Parts that fit no size are called
"suspicious".

**Using Claude Code?** Open this folder in it and say: *"Read START_HERE.md, set
this up and run the live view."*

## How it works

1. The sheet has four square markers whose real size is known. They give the
   scale, so you don't have to measure how far away the phone is.
2. A small neural network finds the parts. It does not decide their size.
3. The program measures each bolt's thickness and each washer's hole and outside
   in mm and looks up the size. If
   the head is unclear, it checks the spacing of the threads as well.
4. If it isn't sure, it says "uncertain" instead of guessing.

## On a Mac with an iPhone

You need a Mac with Apple silicon (M1 or later), an iPhone, the USB cable, and
`printables/tray.pdf` printed on A4 at **100% / actual size**.

1. **Set up, once.** In Finder, double-click `setup_mac.command` in this folder.
   It downloads about 1 GB and says "Done" at the end. If macOS refuses to open
   it, go to System Settings > Privacy & Security and click **Open Anyway**.
2. **Prepare the iPhone.** Plug it into the Mac, unlock it and tap **Trust** if it
   asks. Open **Camo** or its own **Camera** app at 1x, and leave it open.
   For the Camera app, turn off Grid and Level in Settings > Camera. Keep parts
   away from the outlined strip on the Mac: the app's buttons cover them there.
3. **Start the camera.** Double-click `run_live.command` and click **Allow** when
   macOS asks. The Mac reads the picture from the iPhone's screen through the
   cable, so the two can use different Apple Accounts.
4. Hold the iPhone **sideways** above the sheet until the bar says 4 of 4
   markers. Hold still while the sizes fill in.
5. Every new result is saved by itself in `results/for_report/1_live_view`, with
   the names, millimetres and counts. To save at once, click the picture's window
   and press **space**. For the next picture just change the parts, without a restart.
   Anything that is no bolt, washer or nut gets a purple box, "object not identified".

| Key | What it does |
|---|---|
| space or s | save the result now |
| r | start again, after moving the parts |
| b | calibrate the lens: show the printed checkerboard from 14 different angles |
| c | next camera, if the Mac's own camera opened instead of the iPhone |
| q | quit |

Calibrate once with **b** for the best sizes. The iPhone keeps its own
calibration in `calib/`.

Other ways to get the picture, also found by themselves: **Continuity Camera**, if
the iPhone and the Mac use the same Apple Account, and apps such as **Camo** or
**Iriun**. Set an app to the back camera, 1x and 1080p if it can: at 720p bolts
are still sized, but most washers aren't. Camo's free version stops at 720p.

**From photos instead (more accurate):** put iPhone photos (HEIC or JPEG) in the
`photos` folder and double-click `measure_photos.command`. Take them at 1x with
all four markers in view and a little space around them, and turn off Macro
Control in Settings > Camera.

If something goes wrong, the messages are in the `logs` folder.

## On Windows with an Android phone

### What you need

- A Windows 11 PC with Python 3.12. An NVIDIA card makes it faster but isn't required.
- This folder, unzipped. It should contain `models\best.pt` (7 MB), the trained
  model; if not, ask whoever sent you the zip.
- `printables\tray.pdf`, printed on A4 at **100% / actual size**, not "fit to page".
- An Android phone.

### Set up, once

In PowerShell, in this folder:

```powershell
py install 3.12
py -V:3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install --no-deps -e .
```

If `py install` isn't recognised, install Python 3.12 from python.org and go on
with the second line. For an NVIDIA card, use the GPU steps under "Setup" in
`README.md` instead. If the zip came with a `.venv` folder,
delete it first: it only works on the PC it was made on.

**Check your print.** Measure from the outer edge of the top-left black square to
the outer edge of the top-right one, then from the top-left one down to the
bottom-left one. It should be 273 and 186 mm. If not, put your numbers in
`config\tray.yaml`, on the line `printed: [273, 186]`.

### Connect your phone's camera

1. In Windows, open Settings > Bluetooth & devices > Mobile devices, and allow
   this PC to access your phone. Follow the steps to link it.
2. Under "Manage devices", turn on using the phone as a **connected camera**.
3. The phone asks for permission when a program opens the camera. Allow it.

Names can differ between Windows versions. Any app that makes a phone show up as
a webcam should also work.

### Run it live

```powershell
.venv\Scripts\python -m visiongauge.live
```

- Hold the phone **sideways** above the sheet, at 1x, until the bar says 4 of 4
  markers and "Detail" is green.
- Keep the bolts apart and inside the markers, with nothing else on the sheet.
- Hold still for 20 to 30 seconds while the sizes fill in.
- Keys: **s** saves to `results\live`, **r** starts again, **q** quits.

### Run it on photos (more accurate)

Take the photo at 1x, 12 MP, 4:3, with all four markers in view. Don't crop or edit it.

```powershell
.venv\Scripts\python -m visiongauge "C:\path\to\photo_or_folder" --out results\run
```

You get a marked-up picture, `counts.csv` and `measurements.csv` in `results\run`.

## If something goes wrong

| Message or problem | What to do |
|---|---|
| can't open camera | Close other programs using it, or try `--camera 1` |
| The picture is black | Allow the camera on the phone and uncover the lens |
| Fewer than 4 markers | Move back until the whole sheet shows |
| Many bolts "uncertain" | Turn the phone sideways, move closer, use soft light |
| Mac: No iPhone found | Check step 2 above, then unplug the iPhone and plug it in again |
| Mac: no camera access | System Settings > Privacy & Security > Camera > switch on Terminal |
| Photo refused: ultrawide lens | Turn off Macro Control (iPhone), Focus enhancer (Samsung) or Macro Focus (Pixel), or move back |
| Every size a bit off | Check your print's size, see above |

## What has been tested

- Black socket-head M5, M6 and M8 bolts, 20 mm long, on photos from a Galaxy S23
  Ultra and an iPhone 18 Pro Max. Nearly every bolt was sized right and none got
  a wrong size.
- Two large washers, one M6 and one M8, on 8 iPhone photos.
- The Mac setup and live window have run on one Mac.
- Not tested on real parts: M4, other bolt types, small washers, M5
  nuts. M6 and M8 nuts were sized right on the photos we have.

## Notes for Claude

- On a Mac use `.venv_mac/bin/python`, and read `logs/` first when something failed.
- Work from this folder and use `.venv\Scripts\python` on Windows. Check first that
  `models\best.pt` exists; don't download a replacement.
- The live view opens a window and runs until the user presses q, so start it in
  the background. To check the camera without a window, run
  `.venv\Scripts\python -m visiongauge.live --seconds 30`: it prints the counts,
  or what is wrong with the picture, and saves the result.
- Only one program can use the camera at a time.
- Tests: `.venv\Scripts\python -m pytest tests -q`, about a minute.
- Ask the user for the two print measurements. Never invent them.
- More detail: `README.md` for everything, `docs\AUDIT.md` for results and known gaps.
