# SKIPPABLE.md — deferred issues

Non-critical failures live here so the pipeline can continue. A row in this file is **DEFERRED**, never **VERIFIED**. Gate numbers in `STEPS.md` are unchanged. No `step-NN-pass` tag is created for a deferred gate.

Revisit these after the primary pipeline, in order of effect on correctness and clinical reliability.

## D-01 — Phantom 12 mm localization

- **Status:** DEFERRED
- **Severity:** medium. It does not corrupt data, the checkpoint, or the training loss. It does block `step-09-pass` until the 3 mm gate is actually met.
- **Step:** 09, Gate D
- **Evidence:** Colab L4 session `ls-step09f`, 2026-11-20. Pretrained `lung_nodule_ct_detection` weights, strict load, production image `(1, 1, 255, 255, 160)`, peak GPU memory 10342.5 MiB. Printed `STEP09_PHANTOM`.
- **Expected:** the 8 mm and 12 mm spheres within 3 mm of truth. A missed 6 mm calcified sphere is recorded and does not fail.
- **Actual:** 8 mm at 2.72 mm (score 0.989, hit); 6 mm at 2.65 mm (score 0.999, hit); 12 mm nearest detection at 4.88 mm (miss). Three detections total.
- **Potential cause:** the ground-glass sphere is only 250 HU above the lung background, so the box centre is pulled off the geometric centre. The 8 mm and 6 mm hits show the RAS-to-LPS conversion is not an axis swap. This was not re-run.
- **Downstream:** detector training and later models can proceed. Published-detector claims, phantom `load_weights` equality, and the step 13 phantom position gate (2 mm) still depend on this.
- **Why deferred:** one more identical forward will miss by the same 4.88 mm. GPU time goes to training instead.
- **Revisit when:** the primary train/val path has a checkpoint, or before any clinical-reliability claim. Do not mark the 3 mm criterion passed unless a new run measures both required spheres inside 3 mm.
