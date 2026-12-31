# Audit, 2026-12-27

State of the code at commit `fe43448`. No pipeline code was changed for this audit.

## What exists

One photo goes through these steps (`visiongauge/pipeline.py`):

1. `calibrate.py` removes lens distortion, using a checkerboard calibration.
2. `rectify.py` finds four ArUco markers on the printed A4 tray and warps the photo to a top-down view at 10 px/mm. This is the automatic per-image scale.
3. `segment.py` (YOLOv8n-seg) finds bolts, washers and nuts. `baseline.py` (Otsu) is the classical alternative.
4. `measure.py` fits lines and circles to sub-pixel edges and gives sizes in mm.
5. `sort.py` turns mm into M5, M6 or M8 using `config/sizes.yaml`, or flags the part.

The network never decides the size. It only says "bolt, here"; the size comes from the mm measurement. That is why a new size or a new phone should not need retraining.

Data: 3636 training, 147 validation and 147 test images from three public Roboflow sets, grouped so copies of one photo stay in one split. Weights are in `models/best.pt`. **There are no real tray photos, no phone calibration and no caliper readings yet.** Every accuracy figure below is synthetic or from public photos.

## What was run today

| check | result |
|---|---|
| unit tests | 39 of 39 pass |
| dry run on 5 synthetic photos | all 59 rows match the saved size, length and flag |
| M4 added in memory, dark card, 4 photos | 32 of 32 bolts and 16 of 16 washers sized right |
| M4 added in memory, white paper, 4 photos | 24 of 32 bolts and 12 of 16 washers sized right, 1 bolt sized wrong, 11 parts flagged |

The M4 test is small and uses flat synthetic drawings and the exact synthetic lens. It shows the design extends to M4, not how accurate it will be on real bolts.

## First real photos

**First real photo:** the current model was tried on one desk photo of the real bolts, black socket-head cap screws in a pile, at 1280 px. It outlined the separate bolts well, merged or missed some in the pile, and called a rubber band a washer. Sizes can't be judged without the tray.

**First real tray photos (33, S23 Ultra, handheld, 200 MP).** One layout of six black socket-head bolts, shrunk to 12 MP for this test, with no lens calibration, an unconfirmed print size and no caliper readings. So this shows how consistent the results are, not how accurate.

- 13 photos show all four markers and 2 show three. The other 18 are cropped too tightly to measure.
- The model found all six bolts in 14 of those 15 photos. **Hard shadows are the main problem:** with one strong lamp, shadows were outlined as extra bolts and washers. Two of the photos in soft room light gave exactly six bolts and nothing else.
- Almost every bolt was flagged for a re-shoot, mostly because the head check failed. Only 5 bolt readings got a size, all M8. The check was tuned on synthetic hex bolts and needs retuning for these heads.
- **Risk 1 below is real.** The bolts look alike, about 20 mm long. In photo `20261227_234514` their diameters read 8.33 to 9.53 mm. A trial height correction narrowed that to 8.00 to 8.34 mm. In `20261227_234541`, leaving out shadows, 7.80 to 8.44 mm became 7.37 to 7.60 mm.
- The two photos still disagree by about 0.7 mm after the correction. Shadow edges, the missing calibration and the print size are possible causes.

**After the height and shadow fix (same 15 usable photos, 90 bolt placements).**

| | before | after |
|---|---|---|
| photos with exactly the right number of parts | 2 | 14 |
| detections sized M8 with nothing flagged | 5 | 33 |
| sized as another size | 0 | 0 |

- Of the 89 bolts found after the fix, 40 are sized M8 (7 of them with an odd length), 41 are flagged for a re-shoot and 8 fit no size. Of the re-shoots, 19 are hard shadows as dark as the bolt.
- On the 48 readings it trusts, the height correction halved the spread in diameter: standard deviation 0.25 mm without it, 0.12 mm with it.
- Diameters average 7.56 mm. A real M8 thread measures 7.76 to 7.97 mm, so they probably read about 0.3 mm thin. The caliper offset, the lens calibration and the measured print size should account for this; none exist yet. A trial offset of 0.1 mm cut the misfits from 8 to 2.
- The limits were tuned on these photos, all of one layout and apparently one size. Only new photos can confirm them. Hex bolts, bright bolts and other sizes have not been tried on real photos.

**Second batch (2026-12-27/28, soft light, 12 MP, no limits changed).** 319 photos of the same six bolts in two or three layouts; 287 of them are near-identical burst frames. Every single photo and every eighth burst frame was run, 70 in all; 50 had enough markers to measure.

| | main lens (23 mm) | ultrawide (13 mm) |
|---|---|---|
| photos measured | 19 | 31 |
| all six bolts found, nothing extra | 19 | 23 |
| bolts found | 114 | 178 |
| M8 x 20 | 61 | 5 |
| M8, length not standard (mostly 18.8 to 19.2 mm) | 36 | 4 |
| fits no size | 8 | 130 |
| flagged for a re-shoot | 9 | 35 |
| wrong size (M6) | 0 | 4 |
| diameter spread (sd) of unflagged bolts | about 0.07 mm | about 0.4 mm |

- On the main lens the shadow and height fix holds on photos it was not tuned on. They show the same bolts, so other sizes are still untested.
- The ultrawide photos can't be used with the focal length in their file; see "Labelled photos" below for why. The command line now refuses them (`capture.lens_problem`).
- In the eight ultrawide photos with five bolts, the sixth was found by the model but dropped as "off the tray": its head starts 10.5 mm from the page edge, outside the marker rectangle. It was left out of the results without a warning, which would make a count wrong. Fixed: parts less than 97 % inside the marker frame are now kept and flagged. All 50 photos then give six bolts. The limit was set from this layout (well-placed bolts 98.5 % or more, edge bolts 96.5 % or less).
- `config/tray.yaml` said 270 x 183 mm at the time, from an earlier print. If this sheet measures 273 x 186, sizes grow by 1.1 %: all 105 unflagged main-lens bolts would then fit M8, and 97 of them a 20 mm length (69 now). It has to be measured, not assumed.
- **Print size found without a ruler (2026-12-28).** In the nine main-lens photos that show the whole sheet with room to spare (camera 264 to 322 mm up), the A4 paper's edges put the marker spans at 272.7 x 186.3 mm, agreeing within about 0.1 %. That is the design size, so `printed` is now [273, 186]. A4 itself may be up to 2 mm off by standard, so this is good to about 0.7 % at worst.
- **Size confirmed by the thread.** The thread spacing measured along the 114 bolts has a median of 1.24 mm at the old scale and 1.25 mm at the new one. M8 coarse is 1.25 mm, M6 is 1.00 and M10 is 1.50. Single bolts vary from about 1.20 to 1.30, so this tells sizes apart but does not check accuracy.
- With the new print size: 97 of 114 bolts are M8 x 20 (61 before), 9 have a length that isn't standard, 8 are flagged, none misfit. Unflagged diameters average 7.69 mm, still under M8's 7.76 to 7.97.
- Synthetic trays, old code against new (181 parts): correct 137 and 136, wrong 6 and 5, flagged 36 and 38, missed 2 and 2. No real change.

**Counts (2026-12-28, after adding M4).** 19 main-lens photos of six M8 bolts, print size 273 x 186: all 114 bolts found, 106 counted as M8, 8 as uncertain, none as another size. 12 synthetic trays with M4 to M8 mixed (96 bolts, 24 washers; flat parts, not the user's bolts): 105 counted under the right size, 15 as uncertain, none wrong or missed, and one false detection. M4, M5 and M6 have not been seen in a real photo.

**Labelled photos (2026-12-28): `M5-Image`, `M6-Image`, `M8-Image`.** 35 photos in four layouts: 7 M5, 6 M6 and 6 M8 bolts, all about 20 mm long. All four markers show and all are sharp, but all were taken through the ultrawide lens, so the command line refuses them unless `--as-1x` is given.

- **The cause is the focal length, not distortion.** This corrects the earlier explanation. Lens distortion fitted to the markers and printed crosses of 30 earlier ultrawide photos came out as nothing: residuals on these 35 are 0.19 mm with and without it. The file says 13 mm, but M8 bolts then read 7.2 mm and change with position. The spread on the earlier ultrawide photos is smallest at 25 to 34 mm. The phone evidently crops the ultrawide picture to the 1x view (Focus enhancer) without recording it. True camera height was about 21 cm, not 12.
- **With 23 mm (1x) in place of 13**, a value not tuned on these photos:

| folder | bolts | right size | uncertain | misfit | wrong size | mean diameter |
|---|---|---|---|---|---|---|
| M5 | 84 | 69 | 15 | 0 | 0 | 4.76 mm |
| M6 | 66 | 54 | 12 | 0 | 0 | 5.83 mm |
| M8 | 72 | 71 | 0 | 1 | 0 | 7.68 mm |

- All 222 bolts were found, with nothing extra. With the 13 mm from the file, 33 would have got a wrong size, so the refusal is needed as long as that value is used.
- `M5-Image-withoutUW`: two photos of 7 M5 bolts from the main lens, about 20 cm up. Six are sized M5 and one is uncertain in each, with no wrong size. A pen arc beside a marker was first counted as an uncertain washer; marks as bright as the paper are now ignored at the edge.
- 11 of the 12 uncertain M6 are one bolt lying over the edge of the marker frame. These are 19 bolts seen many times, not 222 independent ones. No M4, no mixed sizes and no other phone yet.

**First mixed tray (2026-12-28, `Real Exam`).** Five main-lens photos of one layout, not used for any tuning: 3 M5, 3 M6 and 6 M8 bolts. No count was given in advance; the sizes were confirmed by thread spacing (about 0.80, 1.00 and 1.24 mm), which the program doesn't use.

- All 12 bolts found in all five photos, nothing extra, no wrong size. Of the 60: 53 sized right, 6 uncertain (all the head check) and 1 misfit. Every uncertain bolt's diameter fits its true size.
- The misfit (7.42 mm) is in a photo that was cropped after shooting. Cropping makes the focal length worked out from EXIF too short. With the uncropped value, all 12 in that photo are right. The command line doesn't notice a cropped photo yet.

**Thread pitch as a second opinion (2026-12-28).** A bolt that fails only an outline check is sized if the pitch, read from the light on the thread crests, agrees with the diameter. The pitch named no wrong size in 542 bolt sightings. Its threshold was not fitted, but these are the same photos and the same few bolts as above.

| photos | bolts | right before | right now | uncertain | misfit | wrong |
|---|---:|---:|---:|---:|---:|---:|
| M5 (both folders) | 98 | 81 | 97 | 1 | 0 | 0 |
| M6 | 66 | 54 | 55 | 11 | 0 | 0 |
| M8 | 72 | 71 | 71 | 0 | 1 | 0 |
| Real Exam | 60 | 53 | 59 | 0 | 1 | 0 |
| older main-lens, six M8 | 114 | 106 | 114 | 0 | 0 | 0 |

The 11 uncertain M6 are the bolt lying over the marker frame. Synthetic bolts have no lit threads, so the check never applies to them.

**Live view (2026-12-28).** `visiongauge/live.py` reads the phone as a Windows camera.

- The same photos shrunk to 720p, one frame each: 201 of 272 bolts right, 0 wrong. At 1080p: 246 right, 0 wrong.
- A 720p video made from a Real Exam photo with shake and noise: 3 M5, 3 M6, 6 M8, all right after voting, about 0.7 s per frame.
- The real phone feed, held upright (506 px wide, about 1.7 px per mm): all 19 bolts found, none sized.
- The real feed held sideways (1280 px, 1.9 to 2.9 px per mm), one tray of 7 M5, 6 M6 and 6 M8, sizes judged by eye: before tuning, no wrong size in 570 readings, but most were unsure. The edge sharpness limit for photos (1.15) dropped soft video edges; at 0.92, used for video only, right readings rose from 88 to 160 of 266, with 2 wrong.
- Replaying that 40-frame recording with the new votes ends at 7, 6 and 6, with no wrong size shown at any point. The limit and the votes were tuned on it.
- A new feed of the same tray, not used for tuning: 18 of 19 sized at best (6, 6, 6), 17 at the end. Only the counts were checked there, not each bolt. Other layouts and light are untested.

## Gaps against the brief

| wanted | now |
|---|---|
| M4 | added on 2026-12-28; no real photo yet |
| Nuts sorted by size | detected, but never measured; they come out as "re-shoot: not measured" |
| Count table per size | added on 2026-12-28: printed, in `counts.csv` and on the annotated photo |
| Confidence scores and boxes | added on 2026-12-28; the confidence is for detection, not size |
| Several phones | one calibration file, with no link to the phone that took the photo |
| Local GPU training | only a Colab notebook |

## Risks and bugs, most important first

1. **Part height is not corrected, and it can break sizing.** *(Corrected after Sol's review, `docs/reviews/sol_math.md`. The first version said sizing should survive this; that was wrong.)* The homography is true for the paper surface, but a bolt sits above it, so it looks larger. Directly under the camera the effect on diameter is small: 0.04 mm for M4 and 0.14 mm for M8 at 30 cm. Off to the side the camera sees the bolt at an angle and its outline widens much more. This is how far a bolt can lie from the point under the camera, measured across its axis, before a good bolt can fall outside its size's band:

   | camera height | M4 | M5 | M6 | M8 |
   |---|---|---|---|---|
   | 25 cm | 89 mm | 76 mm | 64 mm | 43 mm |
   | 30 cm | 109 mm | 93 mm | 80 mm | 58 mm |
   | 35 cm | 129 mm | 111 mm | 96 mm | 72 mm |
   | 45 cm | 168 mm | 146 mm | 128 mm | 101 mm |

   The tray reaches about 135 mm to each side, and tilting the phone 15 degrees at 30 cm moves the point under the camera by another 80 mm. Beyond the limit a bolt is first rejected as a misfit, then taken for the next size up. These limits leave no room for other errors. Length suffers too: an M8 x 50 near the edge can read about 1.7 mm long, against an accepted 0.8 mm. A fixed caliper offset can't fix either. The camera position can be worked out from the markers and the calibration, so this can be corrected, and must be before results on real photos mean anything. The synthetic photos can't show the problem because their parts are flat.
2. **Size is discarded when length is unreadable** (solved for bolts whose thread shows, see "Thread pitch" above)**.** If the head or tip check fails, the whole bolt is flagged, although a count by size needs only the diameter. This needs care: of the 7 bolts flagged in the white-paper test, the diameter alone was right for 4 and not for 3. Size needs its own reliability check.
3. **White paper is weak.** Bolt masks are often partial there. In the week 3 evaluation, parts lying apart were sorted right 72% of the time on white paper and 95% on a dark card.
4. **Photo rotation can break calibration.** A phone pointing straight down often records the wrong orientation. A 90 degree turn is rejected as a size mismatch. A 180 degree turn is accepted silently with slightly wrong lens values.
5. **Near-identical photos can leak between splits.** `tools/split_own.py` shuffles single photos, so two shots of one layout can land in train and test. It also shares physical parts between splits on purpose. Your brief asks for stricter separation.
6. **The minimum-area filter is too high for M4 nuts.** The limit is 40 mm2; an M4 nut lying flat covers about 42 mm2, and about 22 mm2 on its side.
7. **The tray size belongs to one printout.** `config/tray.yaml` said 270 x 183 mm for the first print and now says 273 x 186 for the second. A different print needs its own measurement or every result is off by about 1%.

8. **Short bolts can't be measured.** The diameter fit needs a shank of about 9.25 mm or more, so 8 mm bolts always fail.

## Not supported, by design

- Photos without the tray. One photo with no scale reference cannot give mm, so the system should refuse to size those parts.
- Bolts standing on their heads.
- Telling a coarse from a fine thread, or an off-size part that falls inside a valid size's band.
