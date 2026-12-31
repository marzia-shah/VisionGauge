# R1: maths review by GPT-6.2 Sol, 2026-12-27

Run read-only through the Codex command line; no project files were changed. The report below is unedited.

**Checked by Claude.** A brute-force ray calculation that doesn't use Sol's formula gives the same diameters: 4.54 mm for M4 and 5.70 mm for M5 at 25 cm, 8.33 mm for M8 at 50 cm, all 130 mm off to the side. Bolts with a shank under about 9.25 mm can't be measured, as Sol says: 9 mm gives 4 edge windows and the code needs 5. The residual error of the correction and the RANSAC trial counts were not checked separately.

**Changed since.** The bolts turned out to be socket-head cap screws. The head is round, so it lies at half the head diameter (`dk/2`) instead of `s/2`, and it can't rest on a corner.

---

**Verdict.** The tray homography is sound for planar measurements. The audit’s +1.7 mm length example checks out, but its diameter estimates apply near the camera’s perpendicular projection onto the tray. Off-axis silhouette widening can move M4 and M5 into the next size’s band at 25 cm. M4 is absent from the shipped configuration, and real-tray reliability across 25–50 cm remains unverified. [Audit, risk 1](H:/VisionGauge/VisionGauge/docs/AUDIT.md:58) · [Size configuration](H:/VisionGauge/VisionGauge/config/sizes.yaml:3)

## Projection and risk 1

**Verified — projection.** In tray coordinates let the camera center be \(C=(c,Z)\), with \(Z\) the perpendicular height. The image ray through a point \((p,h)\) intersects the tray at
\[
q=c+\frac{Z}{Z-h}(p-c).
\]
If the optical axis hits the tray at \(o\), with tilt \(\theta\) from the normal and horizontal direction \(g\), then \(c=o-Z\tan\theta\,g\). At fixed \(C\), camera rotation cancels under ideal rectification. Tilt changes the result when it changes \(c\) relative to the part. [Image-to-tray homography](H:/VisionGauge/VisionGauge/visiongauge/rectify.py:35)

**Verified — length.** Set \(h_H=s/2,\ h_T=d/2,\ \Delta=h_T-h_H,\ \bar h=(h_H+h_T)/2\). Let \(U=p_T-p_H\) be the horizontal head-to-tip vector and \(m=(p_T+p_H)/2\). Subtracting the two ray intersections gives the error for projected **axis endpoints**:
\[
\Delta L=
\frac{Z\left\|(Z-\bar h)U+\Delta(m-c)\right\|}
     {(Z-h_H)(Z-h_T)}
-\sqrt{\|U\|^2+\Delta^2}.
\]
At \(Z=300\) mm, an M8×50 with its midpoint 100 mm from \(c\) and tip pointing toward \(c\) reads **+1.69 mm**. At the same position, reversing it gives **−0.04 mm**. The centered result is **+0.83 mm**. The +1.69 mm example becomes +2.05 mm at 25 cm and +0.98 mm at 50 cm. The code locates shoulder and tip **edges**, so these calculations isolate the axis geometry. [Audit example](H:/VisionGauge/VisionGauge/docs/AUDIT.md:58) · [Endpoint estimator](H:/VisionGauge/VisionGauge/visiongauge/measure.py:193)

**Verified — diameter.** Let \(n\) be the unit tray-plane normal to the projected bolt axis. At a shank station \((p,h)\), differentiate the ray equation along \(n\). The resulting gradient is \(\frac{Z}{Z-h}(n,(p-c)\cdot n/(Z-h))\). It is perpendicular to the 3D axis, so its norm times \(d\) gives the local silhouette width to first order in cylinder radius:
\[
d_{\rm app}\simeq d\frac{Z}{Z-h}
 \sqrt{1+\left(\frac{(p-c)\cdot n}{Z-h}\right)^2}.
\]
Subtract \(d\) for the bias. With nominal diameters and midpoint height \(h=(s+d)/4\), the centered biases at 30 cm are **+0.037, +0.055, +0.081, +0.142 mm** for M4/M5/M6/M8, close to the audit’s values. Using \(d/2\) alone gives +0.027/+0.042/+0.061/+0.108 mm. At 25 cm and 130 mm cross-axis offset, the upper-limit M4 and M5 measure about **4.54 and 5.70 mm** in this model. Both enter the next size’s band if M4 is added. At 50 cm the same placement takes an upper-limit M8 to **8.33 mm**, above its 8.272 mm cutoff. These are geometric examples, not measured sorting rates. [Audit estimates](H:/VisionGauge/VisionGauge/docs/AUDIT.md:58) · [Crest-line estimator](H:/VisionGauge/VisionGauge/visiongauge/measure.py:171)

## Pose correction

**Verified — ideal correction.** For the stored image-to-mm \(H\), form \(B=K^{-1}H^{-1}\). Scale all columns by the reciprocal of the mean norm of the first two, choose the sign for positive marker depth, form the third rotation column by cross product, and project the rotation onto \(SO(3)\). Then \(C=-R^\top t\). Lift projected axis endpoints using \(p=c+(1-h/Z)(q-c)\) and take their 3D separation. For diameter, each fitted crest line and \(C\) define a tangent plane. With the recovered axis between the planes, the sum of its perpendicular distances to the planes gives \(d\) for a circular cylinder. Fit the projected shoulder and end geometry to recover the axis endpoints from the visible edges. [Stored homography](H:/VisionGauge/VisionGauge/visiongauge/pipeline.py:19) · [OpenCV pose derivation](https://docs.opencv.org/3.4.20/d9/dab/tutorial_homography.html)

**Likely — residual in practice.** The model assumes a known hex head resting on a flat with tip support, a straight shank, and a known support plane. A raised card, a head resting on a corner, or a chamfer changes feature heights. The ideal model leaves zero geometric bias. At 150 mm offset, a 1 mm height mistake leaves **0.30–0.62 mm per endpoint** over 25–50 cm, potentially **0.60–1.24 mm** in length. A 1 mm error in centered M8 shank height leaves about **0.016–0.033 mm** in diameter scale. Real residuals are unknown. [Measured edge locations](H:/VisionGauge/VisionGauge/visiongauge/measure.py:193) · [Available validation](H:/VisionGauge/VisionGauge/docs/AUDIT.md:17)

## Implementation and acceptance

- **Verified — DLT and RANSAC.** Mean-distance normalization to \(\sqrt2\), full-SVD nullspace for four pairs, and \(T_d^{-1}H_nT_s\) are correct. Degenerate samples lack an explicit rank check, and division by \(H_{33}\) can fail. The 99.9% stopping formula uses \(w^n\) while drawing distinct points. For 12/16 inliers and four draws it gives 19 trials versus 22 using \(\binom{12}{4}/\binom{16}{4}\). Degeneracy and the 2,000-trial cap further limit confidence. The returned mask precedes the refit. [DLT](H:/VisionGauge/VisionGauge/visiongauge/geometry.py:20) · [RANSAC](H:/VisionGauge/VisionGauge/visiongauge/geometry.py:57)
- **Verified — crest and endpoint checks.** Outermost edges in 1.5 mm windows feed two independent 0.15 mm RANSAC fits. Their average perpendicular separation at the mask-derived midpoint estimates diameter. Five windows per side require a mask-derived face-to-tip span over 9.25 mm, so an ideal 8 mm span cannot pass. Shank coverage is disabled. A failed head or tip outline check suppresses size, while a length outside its band can retain size. [Crest fits](H:/VisionGauge/VisionGauge/visiongauge/measure.py:114) · [Outline settings](H:/VisionGauge/VisionGauge/config/sizes.yaml:38) · [Classification](H:/VisionGauge/VisionGauge/visiongauge/sort.py:37)
- **Verified — bands.** Adding ±0.300 mm to the 6g limits gives M4 **3.538–4.278** (proposed, from **3.838–3.978**), M5 **4.526–5.276**, M6 **5.494–6.274**, M8 **7.460–8.272**. Raw adjacent gaps are **0.848/0.818/1.786 mm**, versus the audit’s claimed minimum of 0.85 mm. Expanded gaps are **0.248/0.218/1.186 mm**. Length uses one shared list and ±0.8 mm from the nearest entry. Washers require both diameter checks, at ±0.4 and ±0.5 mm. [Configuration](H:/VisionGauge/VisionGauge/config/sizes.yaml:6) · [Bossard 6g table](https://www.bossard.com/-/media/bossard-group/website/documents/technical-resources/en/f-079-en.pdf#page=2)

## Remaining error budget

| Status and source | Size in mm and evidence |
|---|---|
| **Verified** — print scale | Design versus configured print spans differ by 1.1–1.6%, about **0.04–0.13 diameter** and **0.55–0.82 at 50 mm**. [Tray dimensions](H:/VisionGauge/VisionGauge/config/tray.yaml:12) |
| **Uncertain** — marker localization, local print warp, lens residuals, wrong orientation or intrinsics | The marker gate is **1 mm per corner**, with no dimensional error bound. For scale, one source pixel at \(f=1600\) px near nadir is **0.16–0.31 mm** over 25–50 cm. Actual residuals are unmeasured. [Rectification](H:/VisionGauge/VisionGauge/visiongauge/rectify.py:9) · [Undistortion](H:/VisionGauge/VisionGauge/visiongauge/calibrate.py:59) · [Synthetic camera](H:/VisionGauge/VisionGauge/tests/test_measure.py:11) |
| **Likely** — resampling, blur, glare, shadows, masks, occlusion and feature selection | One rectified pixel is **0.10 mm**, so one pixel per edge can shift either dimension by **0.20 mm**. The mask search band is **0.8 mm**, and tip/shoulder search windows extend **2/1 mm**. Wrong edges, partial masks, thread roots, runout and chamfers can produce millimetre-scale errors or missing results. A root picked as a crest costs **0.38–0.68 mm per flank** in the synthetic profile. [Edges](H:/VisionGauge/VisionGauge/visiongauge/measure.py:32) · [Endpoints](H:/VisionGauge/VisionGauge/visiongauge/measure.py:193) · [Synthetic profile](H:/VisionGauge/VisionGauge/visiongauge/synth.py:53) |
| **Verified / uncertain** — part and reference variation | 6g diameters span **0.140–0.212 mm** by size. Grade-A 50 mm length permits **±0.50 mm**, leaving **0.30 mm** worst-case margin in the nominal gate. The planned caliper has **0.01 mm** resolution. Its accuracy and repeatability are unmeasured. Median offsets cannot remove position-dependent bias, and the residual calculation excludes re-shoots. [Length tolerance](https://www.westfieldfasteners.co.uk/Standards/ScrewBolt-HexHd4017-M-THRfull.html) · [Capture guide](H:/VisionGauge/VisionGauge/docs/CAPTURE_GUIDE.md:13) · [Caliper evaluation](H:/VisionGauge/VisionGauge/visiongauge/caliper.py:59) |

**Uncertain — achieved reliability.** Centered, clean bolts have geometric room for diameter sorting, but the current pipeline cannot reliably separate all four sizes across the tray throughout 25–50 cm. The audit reports synthetic results only, and the caliper sheet has no readings. This read-only review used source inspection and geometric calculations. I did not rerun the pipeline. [Audit validation](H:/VisionGauge/VisionGauge/docs/AUDIT.md:17) · [Caliper sheet](H:/VisionGauge/VisionGauge/printables/caliper_readings.csv:1)
