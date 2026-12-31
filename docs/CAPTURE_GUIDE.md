# Photo capture guide

Where this differs from `printables/photo_checklist.md`, follow this guide.

**Do the pilot (step 5) first and stop there.** It is 20 calibration shots and 12 tray photos. If something is wrong with the setup, it shows up before you take 200.

**Updated for the actual bolts:** black socket-head cap screws, shot handheld. They go on the plain white tray; the dark card is only for bright steel or zinc parts, so you don't need it now.

## Are 150 to 250 photos enough?

Yes, for a prototype. The network is already trained on public photos and only has to find bolts, nuts and washers. Size comes from measurement, not from learned examples. It is not enough to promise a production error rate. More different physical bolts help more than more photos of the same ones.

## 1. Equipment

- S23 Ultra, and the Pixel 7 Pro for the cross-camera test
- Optional: a stand or arm. Handheld works, because the markers correct for small tilts and height changes in every photo
- `printables/tray.pdf` and `printables/checkerboard.pdf`, printed on matte paper
- Digital caliper reading to 0.01 mm, and a steel ruler of 30 cm or more
- Only for bright parts: matte dark card, cut to 198 x 180 mm
- Bright, even room light. Turn off any single strong lamp or phone torch: the first sample photos showed that hard shadows get detected as extra bolts and washers
- Small bags or an egg box, and labels for part IDs

## 2. Print and measure the tray

1. Print both PDFs at 100% ("Actual size"), never "Fit to page".
2. Measure the tray between the outer edges of the markers, across (0 to 1) and down (0 to 3), to 0.5 mm or better.
3. Put both numbers under `printed:` in `config/tray.yaml`. The 273 and 186 there now are for the sheet in the photos of 28 December. No ruler? Take three photos from about 30 cm with the whole sheet and some table showing on every side; the size can be worked out from the A4 paper.
4. Tape the page flat at its very corners. Don't cover a marker or its white border.
5. Tape the checkerboard to something stiff and flat.

The four 30 mm ArUco markers are the scale reference. You don't need a ruler or coin in the photo.

**Dark card:** lay it centred between the left and right marker columns, leaving all four markers and their white borders visible. Use it for bright steel or zinc bolts. For black bolts, white paper gives the better contrast.

## 3. Choose, split and measure the parts

Aim for 10 bolts and 4 nuts of each size (M4, M5, M6, M8), with mixed lengths and finishes. Washers are optional. Before any photo, split them into two groups that never mix:

| group | per size | used for |
|---|---|---|
| A | 6 bolts, 2 nuts | training, validation, fitting the caliper offset |
| B | 4 bolts, 2 nuts | testing only |

With fewer parts, keep at least 2 bolts per size in group B.

Give every part an ID (`A-M6-03`, `B-M8-01`) and enter it in `printables/caliper_readings.csv`:

- Bolt diameter: across the thread crests at mid-length, twice at 90 degrees, averaged.
- Head diameter: across the outside of the round head. Write it in `notes` as `dk=9.95`.
- Bolt length: from under the head to the tip. For a countersunk head, tell me first, because its length is defined differently.
- Nut: across the flats, on all three pairs, averaged. The file has no column for this yet; write it in `notes` as `af=9.87`.

## 4. Phone settings

Both phones:

- Main 1x camera. No zoom, portrait mode, filters or flash.
- **Turn off automatic macro**: "Focus enhancer" on Samsung, "Macro Focus" on Pixel. Close up, it silently switches to the ultra-wide lens and ruins the calibration.
- 12 MP, **4:3** (not "Full" or 16:9), JPEG. Not 50 or 200 MP, and not HEIF ("High efficiency pictures" off).
- Check that the resolution button says 12M. The first sample photos were 200 MP.
- Scene optimiser off.
- Tap and hold on the tray to lock focus and exposure. Lower the exposure if the metal has large white patches.
- Hold the phone in landscape, turned the same way every time. Use both hands, and the volume button or a voice command.
- **No burst mode.** Take one sharp photo per arrangement. Near-identical shots count as one and can leak between training and test.
- Copy photos by USB cable. Messaging apps shrink them.

## 5. Pilot: do this first

**Let the PC check each photo.** In the project folder, run `.venv\Scripts\python tools\capture.py board` for the checkerboard, then `.venv\Scripts\python tools\capture.py tray --set pilot` for the tray. Take photos in the phone's own camera app and get the original files into `data/own/inbox`. One high beep means kept. Two low beeps mean take it again, and the screen says why. It names and files the good photos, and shows the height and tilt of each one. Don't use the phone as a webcam: video is smaller and cropped differently, which breaks the calibration.

1. **20 checkerboard photos** with the S23 Ultra on 1x, at about 30 cm. Tilt the board up to 40 degrees in different directions and reach every corner of the frame. The whole board must be visible and sharp.
2. **12 tray photos** on the plain white tray, straight down, one bolt per numbered cell, all from group A. Leave cells empty if you have fewer than 12. Move the bolts to other cells and turn them between photos, and use the outer cells too:
   - 8 at about 35 cm
   - 2 at about 25 cm
   - 2 at about 45 cm
3. For each tray photo, note which part is in which cell in `printables/evaluation_layout.csv`. Cells are numbered 1 to 12, row by row from the top left. A cell is the space between four small crosses, with its number in its top-left corner. Put the bolt in the middle of that space, not on a cross.

Then stop and tell me. I will check sharpness, calibration, height error and how well black bolts show on white before you go on.

## 6. Main set: 200 photos

Mix all sizes in every photo. Photos of a single bolt, or a separate set per size, are not needed.

| set | phone | parts | photos | what |
|---|---|---|---|---|
| train | S23 | A | 80 | 8 to 15 parts, random positions |
| val | S23 | A | 30 | same, in separate sessions |
| test: cells | S23 | B | 24 | one part per cell, shuffled every photo |
| test: distance | S23 | B | 12 | 3 each at 25, 30, 40 and 50 cm |
| test: light | S23 | B | 12 | 4 each: two soft lamps, one side lamp, daylight |
| test: touching and overlapping | S23 | B | 12 | 6 touching, 6 with a bolt partly covered |
| test: other phone | Pixel | B | 30 | 12 in cells, then 6 each of distance, light and touching |

The Pixel also needs its own 20 checkerboard photos. That is a lens calibration, not retraining.

If every bolt lies flat and visible, this gives roughly 50 or more test placements per size. Zero errors in 50 would still only mean the true error rate is probably below 6%.

Vary these across the train and val sets:

- **Height:** about half at 35 cm, the rest between 25 and 45 cm
- **Tilt:** about two thirds straight down, the rest tilted up to 15 degrees
- **Background:** white tray for black bolts. Add the dark card only if you include bright parts. The background has to be on the tray; the table around it can be anything.
- **Light:** at least three setups. Avoid one bare lamp overhead, and keep the phone's shadow off the tray.
- **Rotation:** turn the parts to every angle, and push some towards the tray's edges
- **Rearrange the parts between photos.** Two shots of one layout count as one.

All four markers must be visible in every photo.

## 7. Names and folders

    data/own/
      calib_s23u/    calib_pixel7p/
      pilot/
      train/  val/
      test_cells/  test_distance/  test_light/  test_touching/  test_pixel/

`data/` is not committed to git, so keep a second copy of the originals.

Name: `phone_session_layout_height_background.jpg`, for example `s23u_s03_l07_h35_white.jpg`.

- A **session** is one sitting with one lamp setup. A session goes entirely into train, val or test, which is what prevents leakage.
- A **layout** is one arrangement of parts.

For every photo outside the cell sets, add a row to `data/own/counts.csv`. This is the truth for the counting test:

    photo,bolt_M4,bolt_M5,bolt_M6,bolt_M8,nut_M4,nut_M5,nut_M6,nut_M8
    s23u_s03_l07_h35_white.jpg,3,2,4,1,0,1,1,0

## 8. Labelling

You label the kind of part, not its size: `bolt`, `nut` or `washer`, as an outline.

1. `tools/prelabel.py` draws first-guess outlines with the current model.
2. You correct them in CVAT or Roboflow. CVAT can run locally; Roboflow uploads your photos to its service.
3. Outline only what is visible, and label every part. Trace touching parts separately.

Train and val photos need outlines, and so do the test photos if we report mAP. Sizes come from `counts.csv` and the caliper file. I'll give you the exact commands once the pilot is in.
