# What changed when the local score saw a darker image?

The minus-20 stress test has already shown 25 local rank flips. The plus-20 test is still running. This explanation was proposed after seeing the minus-20 result. Hold the original 95 calibration scores, original rank formula and all primary results fixed.

For each of the 207 test images with both offsets, recompute the original local score S, transformed score T, and white points W and V (the respective 95th percentiles floored at 1). Write A = S W² and B = T V². Away from clipping and integer resampling effects, adding a constant shifts local means and their grayscale closings equally, so A should stay fixed. Observe whether A changes at machine precision in a synthetic floating-point shift. Also check the predicted score S W² / max(1, W + offset)² for ideal shifts on the resized images. No clipping is simulated in this mathematical control.

Count actual decisions, and compare each decision with two isolated calculations on the same image.

1. Change only the normalization using A / V².
2. Change only the residual energy using B / W².

These are sensitivity calculations on one score. They are not alternative classifiers or proposed deployment thresholds. Classify actual flips by whether each isolated change reproduces them. The two effects need not be additive. Record clipped pixel counts in the original field, departure of resized intensities from the ideal offset, white-point changes and agreement with the archived experimental scores. Do not apply an offset to the source bank. Report both signs, including non-flips and difficult cases, without changing any classification.
