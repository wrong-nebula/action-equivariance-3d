# Textured bore reconstruction protocol

Use 128 new parts from the textured reconstruction panel. In each of 64 pairs, the upper goal and registered, uncut stock reference share their upper camera, finish, surface appearance and illumination. Both members of a pair receive the same rendering parameters. Only the goal renderer and the offline evaluation receive target CAD states.

Use the original eight rounds of 24 upper-view proposals. Freeze the previous bounds, actions, starting state, seeds, camera calibration, absolute RGB residual and stock-relative first/second spatial moments, including the original 0.09 and 0.025 coefficients. Each estimator pays for 192 proposal renderings per part. All four image classifiers receive the same two target views. Their only input into the search is a blind/through decision. The baseline leaves this decision free.

Before loading predictions, solve the always-blind, always-through and unconstrained paths for every individual. Verify the first pair via independent non-batched invocations, audit every target and final mesh for volume and topology and recompute the removed-bore overlaps with native 3D Boolean intersections. Save all edit paths so additional method decisions can be evaluated without repeating the search.

Primary summary is mean removed-bore IoU. Compare trained patch with seed-99 random patch, trained CLS and unconstrained across the same parts. Report random CLS, correct blind and through counts, whole-solid IoU and continuous errors. Compute 95% percentile intervals using 10,000 bootstrap draws of whole paired geometry groups with seed 93017.

A second budget, specified before classifier outputs, charges for both target images and one per-part upper stock reference. Reuse the same first seven rounds and their 168 proposals. Round eight keeps the first 21 of the same 24 proposals, for 189 proposal images and 192 total charged images per individual. Recompute the final choice and native checks for every branch. Give the unconstrained control the same two observations and budget. Rescore the frozen classifier decisions without refitting.
