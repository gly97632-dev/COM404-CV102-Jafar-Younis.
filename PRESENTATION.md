# Five-minute presentation plan

1. Show a left and right image from Middlebury. Explain horizontal disparity and why nearby objects generally have larger disparity.
2. Start the quick demonstration: python stereo.py --scene Recycle --out demo_results
3. Explain SAD: shift the right image horizontally, sum grayscale intensity differences, choose the disparity with the smallest sum. Census uses the sign of neighbor comparisons and Hamming distance instead.
4. Explain the reference: StereoSGBM combines matching costs with penalties for disparity changes across image paths. Describe the formula Z = fB/(d + doffs) for metric depth.
5. Open report.pdf and the visual maps. Compare bad2 for the three methods with the 9×9 window. Explain pooled evaluation and why invalid predictions are counted as failures.
6. Discuss 5×5 versus 9×9 versus 15×15. Explain why large windows can reduce random ambiguity in flat regions and blur object boundaries. Mention the limits of rectification, low-texture regions, occlusions and the five-scene evaluation. Disclose the use of ChatGPT.

## Questions

- What is disparity? The horizontal difference between corresponding coordinates in the left and right images.
- Why use a census descriptor? Neighbor intensity comparisons can remain stable under some exposure changes.
- Why are all methods evaluated using the same GT mask? To compare on identical labeled pixels.
- What is bad2? The percentage of non-occluded valid ground-truth pixels with error larger than two quarter-resolution pixels, including invalid predictions.
- Why can different window sizes perform differently at edges? A larger support window may include pixels from objects at different depths.
