# CV-102 | Stereo depth with block matching

**Jafar Younis Razzaq Shaboot Al-Rikabi** — COM404

## Objective

Recover a left-view disparity map from a rectified stereo pair, use the supplied stereo calibration to estimate metric depth, and compare local matching against a semi-global reference. This project studies how increasing the matching window affects depth boundaries and smooth regions.

## Dataset and provenance

Five scenes from the 2014 Middlebury Stereo benchmark are used at the official quarter resolution: Adirondack, Jadeplant, Motorcycle, Piano and Recycle. The inputs and ground truth come directly from the official Eval3 archives:

- [2014 stereo scenes](https://vision.middlebury.edu/stereo/data/scenes2014/)
- [Quarter-resolution evaluation data](https://vision.middlebury.edu/stereo/submit3/)
- [Image pairs and calibration](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-data-Q.zip)
- [Ground truth and non-occlusion masks](https://vision.middlebury.edu/stereo/submit3/zip/MiddEval3-GT0-Q.zip)

The archives are downloaded by the included script. The raw images are not redistributed in the project. The selected scenes have both left ground-truth disparity and valid non-occlusion masks. GT PFM floats are already in pixel units; only the sign of the header scale controls endianness, as documented by Middlebury.

## How to run

Python 3.11 or 3.12 is recommended. From the project directory:

```bash
python -m pip install -r requirements.txt
python download_scenes.py
python stereo.py
```

The program calculates all three methods for the five scenes and three window sizes, saves the tables and images, and makes the two-page report. For a quick demonstration after downloading the data, run:

```bash
python stereo.py --scene Recycle --out demo_results
```

This writes demo outputs separately so the five-scene experiment is preserved.

## Algorithm

- **SAD:** For each integer disparity d, shift the right grayscale image so left pixel x is compared to right pixel x-d. Sum absolute differences across a window, and select the lowest-cost displacement.
- **Census:** Encode the 24 comparisons in a 5x5 neighborhood into a 24-bit integer. Compare shifted descriptors with XOR and Hamming distance, aggregate across the window and select the minimum-cost disparity.
- **SGBM:** OpenCV StereoSGBM reference with P1=8w² and P2=32w², uniqueness ratio 10, and a disparity range rounded to a multiple of 16 as required by OpenCV. Estimates outside the supplied disparity range are marked invalid. The reference has an invalid left margin due to its search geometry.
- Windows: 5, 9, 15 pixels for each method. All methods share the same known scene disparity bounds and all are evaluated on the same pixels.
- Depth in metres is f × baseline_mm / (d + doffs) / 1000, using the input camera calibration.

## Evaluation

For every scene, compute bad2 (%): the percentage of finite, non-occluded, valid GT pixels whose absolute disparity error exceeds 2 quarter-resolution pixels, including invalid predictions as failures. No post-hoc method-specific borders are excluded. Aggregate by pooling bad and valid pixel counts across scenes. Evaluate the edge and flat regions on the same GT-defined masks: the maximum absolute disparity difference to the four valid neighbors is greater than 1 pixel for edges or at most 0.25 pixel for flat regions.

## Results (5 scenes, 9×9 window)

| Method | Pooled bad2 (%) |
|---|---:|
| SAD | 38.01 |
| Census | 14.66 |
| SGBM | 22.14 |

Census produces the lowest pooled error here. Its 15×15 window improves flat areas but worsens edge error relative to 9×9. The SGBM reference marks a larger left margin invalid under its rounded search range, which contributes to the measured error. Results reflect this configuration, not a full official leaderboard evaluation.

## Output files

- report.pdf — two-page English report
- results/bad_pixels.csv — 135 measurements (scene, method, window, region, bad count and valid count)
- results/window_summary.csv and summary.json — pooled all/edge/flat error
- results/window_effect.png — window-size comparison
- results/*_maps.jpg — full-resolution visual comparisons, ground truth and depth
- results/*_w9.png — 16-bit primary disparity maps, decoded as (pixel_value - 1)/16 for nonzero pixels; zero is invalid.

## References and disclosure

- Middlebury Stereo 2014, Daniel Scharstein and collaborators: links above.
- [Middlebury PFM format instructions](https://vision.middlebury.edu/stereo/submit3/upload-format.html).
- [OpenCV StereoSGBM documentation](https://docs.opencv.org/4.x/d2/d85/classcv_1_1StereoSGBM.html).
- AI disclosure: ChatGPT assisted with writing and testing code, documenting the experiments and preparing the report. The reported measurements were computed from the supplied real ground-truth images.
