# Photo checklist

## Print and check

- Print `tray.pdf` and `checkerboard.pdf` at 100% ("Actual size"), not "Fit to page".
- Measure all four sides of the tray with a steel ruler, from the outer edge of one marker to the outer edge of the next, reading from the ruler's 0 mark. Marker 0 to 1 and 3 to 2 should be 273 mm; marker 0 to 3 and 1 to 2 should be 186 mm. If the print is off by more than 0.5 mm, keep it and put the measured spans under `printed:` in `config/tray.yaml`. Take every photo on that one printout; a new print needs its own measurement.
- Measure across a full row of 10 checkerboard squares. It should be 250 mm. The square size doesn't change the lens calibration, so a small error here does no harm, but you can pass the measured square size to the calibration script with `--square`.
- Tape the checkerboard to stiff card so it stays flat when you tilt it.
- Put a small piece of tape on each corner of the tray sheet so it lies flat on the table. Keep the tape at the very edge of the paper, never over a marker or the white border around it. A corner that lifts moves its marker in the photo, and that stretches every measurement.

## Phone settings

- Use the main 1x camera. No zoom, wide-angle lens, portrait mode or filters.
- Shoot in landscape at the same resolution every time.
- Tap and hold on the tray to lock focus and exposure.
- Copy photos off the phone by cable or Google Drive. WhatsApp shrinks and recompresses them.

## Calibration (once per phone)

- Put the phone on the stand at the tray's height and lock focus on the board there. Phone lenses shift slightly when they refocus, so keep it locked for the whole set.
- Take 15 to 20 photos of the checkerboard at roughly the tray's distance. Tilt it up to about 40 degrees in different directions and move it into every corner of the frame.
- The whole board must be in frame and sharp in every photo.
- Put them in `calib/images/`.

## Stand and light

- Mount the phone looking straight down, 25 to 35 cm above the tray, with all four markers in frame and a small border around them.
- Light from two sides at about 45 degrees. A single lamp straight overhead puts glare on the metal.
- Keep the phone's shadow off the tray.

## Training photos

- Put 3 to 10 parts on the tray in random positions and angles.
- Mix bolts and washers. Leave nuts out for now.
- Change the light a little between batches.
- Don't cover any marker.
- The proposal plans 150 to 250 photos. Name them by batch, for example `train_b03_017.jpg`.

## Hard-case photos

These test the claim that the network handles what thresholding can't. Take about 30 of each and keep them in their own folders, `photos/touching/` and `photos/overlapping/`, so their results can be reported apart.

- Touching: lay most parts against another one. A bolt alongside a bolt, a washer against a bolt's head, a washer against a washer, and a bolt's tip touching another bolt's shank.
- Overlapping: lay a washer partly on a bolt's shank, or a bolt's tip across another bolt. One or two millimetres of overlap is enough. Don't stack whole parts.
- Shiny: put the shiniest bolts under the lamp so the shank shows a bright highlight, in both of the layouts above.
- Shoot each layout on white paper and on the dark card.
- Write down which parts are in each photo in `hard_cases.csv`: photo name, `touching` or `overlapping`, and the part IDs separated by spaces. It is only needed for counting how many parts each method finds.

## Evaluation photos

- Put one part in each numbered cell (1 to 12), lying flat, not touching the cell's border.
- Shuffle the parts between cells and shoot again, so every part is photographed 3 to 5 times in different cells and at different angles.
- For every photo, add one row per cell to `evaluation_layout.csv`: the photo's file name, the cell number and the part ID.
- Keep these photos out of training. The fine-tuning split keeps them in the test set on purpose.

## Caliper readings

- Give every part an ID and keep it in a labelled bag or egg-box slot so the ID stays with the part.
- Bolts: length from under the head to the tip, and diameter across the thread crests at mid-length.
- Washers: inner and outer diameter, each measured twice at 90 degrees and averaged.
- Enter the numbers in `caliper_readings.csv`.
