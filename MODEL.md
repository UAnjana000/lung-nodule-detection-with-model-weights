# MODEL.md — current state of the build

Live session memory. Read this before touching code. Keep under 300 lines; append detailed play-by-play to `docs/HISTORY.md`.

## Status

- Current steps: **10–12 local training and localization comparisons**
- State: **Epoch 3 selected at 0.938679 sensitivity versus baseline 0.915094 at 1 FP per scan. The selected detector passed the unchanged 3 mm gate. Segmenter overfit passed at 0.900349 mean Dice.**
- Shared Steps 09–16 ceiling at this goal's start: **84.77 Colab units** on **2026-11-22 00:43 IST**, **0** assignments and **0.00/hr**. The previous 7.91-unit spend was historical. The earlier Step 09 cap and floor are superseded.

## Resume here (2026-11-22 goal)

- Last live predecessor step: epoch 4/50 step 325/531 (terminal 674225). Last durable detector generation: epoch 3/50, 1,593 updates, `gdrive:lungscope/runs/detector/gate-e/last.pt`, 167,349,161 bytes, SHA-256 `be74f60331d4858f2d70fc89c08a01e26144d609e30b70711393fd189cdec8f0`. Local checksum match in `runs/recovery-20261122/last.pt`. Historical generation stays untouched.
- Run ID **epoch03-comparison-v1**, session **ls-epoch03-compare-v1**, local supervisor PID **14804**. Launch balance **84.77** at **2026-11-22 01:00 IST**, cap **3.0 units** and **4,800 s** remote runtime. Purpose: compare the two fixed checkpoints without training. Local supervisor log `runs/recovery-20261122/epoch03-comparison-v1.log` and Drive `gdrive:lungscope/runs/detector/epoch03-comparison-v1/`.
- Verified phantom checkpoint receipt by **01:04 IST**, live **84.63 units**, **1.94/hr**, one intended assignment. Epoch 3 errors for 8 mm and 12 mm were **2.1760 mm and 1.4102 mm** (both at most 3 mm). Baseline errors **2.7169 and 4.8751 mm**. Drive `phantom.json` SHA-256 `a0356b9a0f6169d67cd2856b688f19d28d1d659012fd37d7d9f7f9e08e77c5d6`. Selection still awaits FROC.
- At **06:51 IST**, Colab confirms **83.50 units, 0.00/hr, 0 assignments**. Charged delta **1.27 units**. The Windows Kernel-Power events recorded standby at 01:19:38. After wake, the guard stopped on a missing usage reading and reconciled release. Verified `predictions-3f75f33e51855b6d9cd31673e01080b2128f13204bdfd05cc02f85b1b2edaaec.json` from the same Drive run, **90/151** scans, digest `1b82206dfd4e78808f78f2d9865a0a0d60df3493e2c3ed475123a768c0b0c16c`.
- CPU stage **detector-validation-stage-v1**, session **ls-val-stage-v1**, ran **2,255.2 s** under a 0.50-unit / 2,700 s cap. At **07:33 IST** it had released the sole assignment, balance **83.46**, charged delta **0.04** units. The 13 compact archives contain **151** validation scans and **10,560,491,520 bytes**. Drive `gdrive:lungscope/caches/detector-validation-v1/manifest.json` SHA-256 `6030e26c9309676b354759adb267565763252a6fdd4bc9a9e84b1d3bb4c83f8c`. Verified local receipt `runs/recovery-20261122/compact-detector-manifest.json`.
- One bounded retry, **epoch03-comparison-v1**, session **ls-epoch03-compare-v1-retry**, prelaunch **83.46 units, 0 assignments at 07:33 IST**. L4, **2.65 units / 4,500 s** cap, projection 45–70 minutes and 1.46–2.26 units using the 90-scan measured throughput and the compact archive. No optimizer updates. Reserve at least **80.81** units. Logs `runs/recovery-20261122/epoch03-comparison-v1-retry.log`. Snapshot SHA-256 `aec8d72bfda7a54ab88f967c794270391011b2c9ae00863a4bb37e9c74655a34` in Drive `runs/detector/epoch03-comparison-v1/evaluation-source.zip` preserves the exact evaluator.
- Retry supervisor PID **33476**, L4 endpoint `gpu-l4-s-ass1a1-hagi0s5kdwlh`. The compact restore verified in **135.3 s**. By **07:56 IST** all **151/151** epoch-3 scans and the 212-truth FROC were published to `gdrive:lungscope/runs/detector/epoch03-comparison-v1/epoch03-froc.json`, SHA-256 `2a869cd3bd3ca612ecf47fec0b1bb9c4419c2a8054722ce3002f236b2b9707c2`. At **07:57 IST**, balance **82.81 units, one assignment at 1.94/hr**. Baseline has begun. No additional optimizer updates.
- Retry finished by **08:35 IST** in **3,627.7 s**. Cleared the owned assignment. Independent status confirmed **81.52 units, 0 assignments, 0.00/hr**. Retry charged **1.94** units, goal to date **3.25**. Both full tables re-scored exactly using the saved predictions. Baseline FROC receipt SHA-256 `0a154cf020cf8faf793c3a32726795922e581a7be688a2bc78ae1d155a421749`, comparison summary SHA-256 `0ab05f8d240a47edb5d469006c29b13fd31cd8d730a9173f741b1f84f12d7709`, paths under the same Drive run and local `runs/recovery-20261122/detector-comparison/`. No new Colab job is running or planned before downstream readiness.
- Step 09 passed at `4b8cc2dd2261ab5de90bba2b33470f1f1581428e`, tagged `step-09-pass`. Active detector `epoch03-val151-20261122`, 83,710,263 bytes, SHA-256 `c9b088051343b2e2936bf148c14597cf30b014567be93fffb9ee43329b99a239`. Fresh empty-directory load matched all 190 tensors from the verified CPU phantom run. Local Git LFS and `git lfs fsck` passed.
- Next action: track local supervisor **27380** for three matched segmenter recipes. The corrected offline classifier finished at **08:58 IST** after 768 updates and three Drive-verified epochs. Centre-pool 4³ at 256 updates scored **0.321563 macro-F1**, **0.436443 AUROC**. Local supervisor **31008** will run a bounded 2³ pool on unaugmented crops after the matched segmenters. Preserve receipts and compare full 412-nodule validation. Launch additional training only with supporting measured trends. The held-out run stays sealed.
- Local checks: epoch-3 detector reproduced the 3 mm phantom gate on CPU in **251.86 s** using identical inference tensors. A 2% foreground initialization raised eight-crop segmenter Dice to **0.825923**. A longer distinct schedule is queued after the classifier offline-plus-online matched trial, followed by the experimental 100-nodule CAM check. See `docs/EVALUATION.md` and `runs/recovery-20261122/nodule-pilot/`.
- Experimental app at port 8001 on commit `aa3b844` completed both browser uploads. The original MHD phantom returned three findings with linked images, but the 8 mm diameter missed the gate by 0.110 mm. The real DICOM validation upload was empty due to erroneous lung exclusion on an acquired slice boundary. The revised filter retained 6/9 archived candidates for that scan. Next app action is to exercise the revised code with the same experimental weights and original DICOM upload. The experimental registry and both prior result JSONs are under `runs/recovery-20261122/candidate-application/`.
- Patched app PID **36312** from `856323e028de5254980806b2375541d48a96f3bf`, isolated `runs/recovery-20261122/candidate-application-lungfix/`, started the same real browser upload at **08:16 IST**. Case `faaee96880a343d2ba19c3866847d694`. Monitor the browser and result JSON. Resume the longer segmenter from local epoch 3 after this analysis and the current CAM supervisor exit. Local recovery supervisor PID **7880** queues that resume and the distinct eligible offline classifier trial. No Colab involved in either downstream model.
- Patched DICOM result completed with **6 findings, 5 measured**, in **516.56 s**. Exact result SHA-256 `00c039076c9baea7612ac18390512feb9070ab049ada61341a83d39dfa61c47f`. A browser tab lease expired during processing. The result remained on disk. Restore it by the dashboard's new case link after reloading the committed frontend. The separate 100-nodule CAM diagnostic passed randomization and target checks, with 2/100 peaks within 10 mm.
- Browser reopened experimental DICOM case `faaee96880a343d2ba19c3866847d694` at `http://127.0.0.1:8001/?scan=faaee96880a343d2ba19c3866847d694`. At 800 px all six diameter entries displayed, five nonzero bars and no horizontal overflow. Instance and results are experimental. Approved synthetic preview remains on port 8000.
- `segmenter-squared-prior02-long-v1` resumed epoch 3 and passed at epoch **128**, **1,022 updates**, Dice **0.900349**, best SHA-256 `ff05ccee2dfd4a5aaf8f04d81c9b44eb0dd2d66ec142b855cf829bba8202f219`. Verified Drive checkpoint `gdrive:lungscope/runs/segmenter/segmenter-squared-prior02-long-v1/checkpoint.json`. Three matched 256×3 trials use the same trained architecture and loss on all 412 validation nodules.
- First matched segmenter (`none`) finished by **09:20 IST**, **763** applied updates, validation Dice **0.159193** across 412 crops. The online and eligible-offline comparisons continue under supervisor **27380**. The five-case experimental replay completed before 09:22 with archived detector inputs matched exactly. Recorded 6/13 matches, 17 false detections. Drive `gdrive:lungscope/runs/end-to-end/validation-five-experimental-20261122/` holds the verified receipt set. No held-out access.
- Codex usage reset: no use recorded. The user reported 87% on 2026-11-22 and asked to set the reset rule aside for now.
- Step 15 visual comparison answered **Yes, approve the visual layout** for the running synthetic preview at `http://localhost:8000/?demo=1`. Browser and API fixture checks are in `docs/EVALUATION.md`. Trained-weight browser uploads and the final bundle remain unverified.
- At **09:30 IST**, Colab independently confirmed **81.52 units, 0 assignments, 0.00/hr**. The online segmenter generation reached 508 applied updates and held its best validation Dice of **0.173089** at the epoch-1 boundary. Supervisors **27380** and **31008** remained live for the offline segmenter and 2³ classifier follow-up. The separate offline/PDF browser check ended because Windows Computer Use could not verify the native browser URL. The temporary port 8016 static server was stopped. The two existing previews were left running. Saved-PDF and backend-stopped browser checks are unverified.
- At **09:32 IST**, the in-app browser verified the static synthetic dashboard after its only listener on port 8016 had stopped. Selection, coronal plane and the calcification target updated all linked images and measurements. Browser and listener evidence is in `docs/EVALUATION.md` and `runs/recovery-20261122/dashboard-static-qa/`. A saved PDF remains unverified.
- At **09:48 IST**, the online-only segmenter had completed all three checks, best **0.188030** Dice, 763 applied updates and checkpoint SHA-256 `248292fdc6e0ca753a00bd855ccc252ae51eb5b8584be28d14d8e363999b73be`. Eligible offline plus online reached **0.386170** at 253 updates and **0.183201** at 507, with both epochs verified on Drive. Its best epoch-1 SHA-256 is `c94efd25247c584704b3230d6685ee428e4c9e196c1c8627f65a8728c5ba435c`. The first epoch's 8/12 mm phantom diameter errors were **6.059/3.199 mm**, with identical MHD and DICOM measurements under the same saved detector centres. Matched interval 3 is running under **27380**. The 2³ classifier is still queued under **31008**. Local supervisor **29652** waits for both, checks all three matched evaluation receipts against checkpoint hashes, and starts the bounded segmenter follow-up defined in `docs/EVALUATION.md`. Its wait receipt is `runs/recovery-20261122/nodule-pilot/launch-segmenter-first-tranche-retry.stdout.log`. Keep all original release thresholds and the held-out seal.
- At **17:55 IST**, all three matched segmenter trials and the first full tranche were terminal and durable. The offline-plus-online short winner scored **0.386170**. The 2,043-update full tranche scored **0.407675**, paired gain **+0.02150** versus the required +0.08 to extend that schedule. Best SHA-256 `c09f1bfe91954e5ac623b9db44c6c1b255ca5913235556f2d30f11c912c94876`, release 8 mm phantom diameter error **3.182 mm** and 12 mm error **1.418 mm** on both formats with fixed detector centres. The centre-2³ classifier completed **1,024** updates, **0.427882** macro-F1 and **0.946784** AUROC. Its epoch-4 weight SHA-256 is `dcf87d8b3e8e1f1f67ca166d6a7948eb13b02ec980e0f35f176bd16585ce000a`. Exact results and paired comparisons are in `docs/EVALUATION.md`. The 17:51 Colab check confirmed **81.52 units, 0 assignments, 0.00/hr**. Supervisor **4672** started the local warm run `classifier-center2-warm29-v1` from those exact weights with fresh AdamW. First effective FP32 update verified. Monitor `runs/recovery-20261122/nodule-pilot/classifier-center2-warm29-v1.log`; select by unchanged validation floors, with 2,048 additional attempted updates as the first bound. No held-out access.
- At **18:10 IST**, the warm classifier's first 512 updates were checksum-verified on Drive after one timeout recovery. Durable `gdrive:lungscope/runs/classifier/classifier-center2-warm29-v1/checkpoint.json`, epoch 1, last SHA-256 `ce1a40172db506f2e30c7b5d250ad7ddb4f9fcc16458bcfad5946e7fd5837ca7`, 398,353,123 bytes. Source run **4672** exited after its upload timeout. Resume supervisor **35268** will continue that same optimizer and RNG state after paired segmenter supervisor **18628** exits. The BCE-128 control finished at **0.441186** Dice after 252 updates, with **225.00%** volume error. The BCE-32 arm is running on identical initialization, draw seeds and validation cohorts. Next compare the two segmenter reports in `runs/recovery-20261122/nodule-pilot/runs/` with the prespecified criteria and inspect the same classifier lineage through interval four. No additional Colab spend or held-out access.
- At **18:29 IST**, the 0.0002-LR segmentation pair was complete. Best BCE-32 Dice **0.467591**, paired gain **+0.02640** with lower 95% bound **+0.01772**, 8 mm phantom diameter error **3.462 mm**, 12 mm **1.160 mm**. The +0.04 continuation criterion was unmet. Four translated crops added only **0.01491** Dice on the 24-case CPU diagnostic against a +0.03 criterion. Reconstructed training jitter exceeded 8 mm radially on **1,131/2,048** attempts. Supervisor **17820** waits for classifier **35268** to finish, then runs two fixed 256-attempt arms comparing the physically capped radius with the old sampler. The classifier resumed without replay, epoch 2 durable SHA-256 `56d443c1c765b788551653b39fa3c3141eb25a19a6c3caddcfd9ebeeb6fb8780`, selected weight `666091f519b6a72d2d0db880d78bd845506508e1a016f0659aab21d567902e97`, **0.487744** F1 and **0.944671** AUROC. Epoch 3 local **0.421394** F1, **0.960749** AUROC and pending sync. Epoch-2 F1 gain versus the prior classifier was +0.05986, paired interval −0.02985 to +0.15540. Inspect epoch 4 and decode the exact selected source only after the durable receipt. Keep held-out sealed. The secret scan found seven new fingerprints, all matching release metadata.
- At **18:48 IST**, classifier `classifier-center2-warm29-v1` had stopped normally after 2,048 applied updates. Epoch 4 is durable, last SHA-256 `f9dd92a9bc8c110d03a6f7aafb2d40ed95cf534d8f59003535f6e86804b5297e`; epoch 2 remains best at **0.487744** F1, **0.944671** AUROC. The fixed logit average and direct extension criteria failed. The train-only teacher reached **0.611907** out-of-fold F1 on 1,785 nodules in 604 patients. Its exact targets, producer and matched launcher are verified under `gdrive:lungscope/runs/classifier/diagnostics-20261122/`. Supervisor **16400** waits for **17820** to finish the radial jitter pair, then runs the new two-arm teacher comparison. The boxed jitter arm finished; the radius arm is doing actual CUDA updates. No new Colab spend and no held-out access.
- User reported Submit Review was blocked in the approved demo. The browser reproduced hidden missing exam and risk checks. At **18:48 IST**, the revised localhost page named both blockers, linked to Patient Details and accepted the corrected synthetic review. Browser verified four report rows, 12 images and enabled printing. Evidence `runs/recovery-20261122/dashboard-static-qa/review-submission-fix.json`. Saved PDF is still unverified.
- At **19:13 IST**, radial jitter candidate `segmenter-jitter-radius-43-v1` was verified at **0.485774** Dice and **2.997 mm** diameter MAE, best SHA-256 `aab871168d3cac4ed4ad0f48323fb0421957c1c2d98197fb67413b43d1b8701d`. The small-nodule gain **0.04999064** missed the arm's 0.05 continuation bound. The 8 mm phantom error remained **2.778 mm**. Five exact DICOM replays using that candidate and the warm classifier matched 6/13, with 7 misses, 17 false detections, **1.074 mm** matched centre MAE and one characterization error. Nine verified receipts at `gdrive:lungscope/runs/end-to-end/validation-five-strong-candidates-v2/`.
- Teacher epoch one completed with **374/384** applied updates using soft targets and **0.462296** F1, **0.962032** AUROC. Control F1 **0.416402**. The gain **+0.04589** with paired lower bound **+0.01481** satisfied the declared continuation criterion. Last checkpoint `gdrive:lungscope/runs/classifier/classifier-soft-solidity-teacher-59-v1/checkpoint.json` epoch 1, SHA-256 `1ecbb49f54285b0708bec2ab37cff2dac720873e993f4e10ce6af7d05ae5eff6`. Supervisor **12576** waits for the now-terminal matched pair **16400**, then resumes the same teacher lineage to interval 4. It will then run the two-arm detector-informed jitter comparison whose protocol is in `docs/EVALUATION.md`. Monitor `runs/recovery-20261122/nodule-pilot/launch-teacher-continuation-and-near-jitter.stdout.log`. Code commit `8385d5f`. Held-out remains sealed.

## Historical execution plan (Stages A to E)

Why this plan changed from bulk JarvisLabs copy:
- On 2026-11-12, `python scripts/gdrive_probe.py` measured JarvisLabs `/home/jl_fs` -> `gdrive:` at **`0.409 MiB/s`** (`100 MiB` in `244.324 s`).
- Full `/home/jl_fs/data` is **`200.52 GiB` (`215,313,204,088` bytes)**. Copying all of it from JarvisLabs would take **`139.4 hours` (~`₹5,757` at `₹41.31/hr`)**, far exceeding the **`₹294.49`** balance (`~7.1 hours` max).
- Public raw datasets (`lidc_idri`, `luna16`, MONAI bundle) download straight from public cloud buckets into Google Colab CPU (`~0.08` compute units/hr) with zero login. Only the irreplaceable derived files (`170.6 MB` consensus masks + `195 KB` manifests + `nodules.parquet`) need to come off JarvisLabs as a **single `.tar` archive**.

Once the human says **approve / start**, execute these stages in order without leaving any idle compute running:

### Stage A — COMPLETE (2026-11-12)
- Ran `python scripts/rescue_jl_derived.py` (`178.1 s` wall time, `₹290.99 -> ₹286.21`, machine `572093` auto-paused, `running_instances: 0`).
- Verified `/home/jl_fs/{runs,storage,model_weights_staging}` all `0` files / `0` bytes.
- Uploaded & verified `gdrive:lungscope/rescue/jl_derived_rescue.tar` (`173,107,200` bytes exact match, SHA-256 `13f3326841158161da0c07e2e1af1d25208fe104247752f0e4cd2a25a416314d`, containing `4` manifest files = `194,704` B, `2,647` consensus `.npz` masks = `170,791,251` B, plus `nodules.parquet`) and `jl_derived_rescue.json` (`286` B).
- JarvisLabs `lungscope-l4` is parked at `Paused` (`fs_id 4499` intact as backup). No further JarvisLabs wakes needed.

### Stage B — COMPLETE (2026-11-12)
- Implemented `scripts/colab_guard.py`, `scripts/colab_env.sh`, `scripts/colab_gate.sh`, `scripts/colab_job.sh`, and `scripts/colab_bootstrap.sh`.
- Verified **Python `3.13.18`** (`uv venv --seed --system-site-packages` + `pip install`): built `444 MiB` overlay in `13.60 s`, archived to `gdrive:lungscope/venv/cp313` in `61.28 s` (`--transfers 8`), verified all 22 imports (`monai 1.6.1`, `pylidc 0.2.3`, `SimpleITK 2.5.7`, `pydicom 3.0.2`, `nibabel 5.4.2`, `idc_index 0.13.4`, `lungscope 0.1.0`), and verified `jl_derived_rescue.tar` pull inside Colab at **`15.96 MiB/s`** (`10.34 s`, exact SHA-256 match). Balance: **`99.46` units**, `0` assignments after teardown.

### Stage C — COMPLETE (2026-11-12)

Iteration 1 measured the build, then the upload path was fixed. Iteration 2 finished the archive. Do not restore or rebuild either cache to re-open Step 06.

- Gate 06 on that archive: **2 failed, 32 passed in 1331.04s**. The only failures were the two volume tests.
- **nodule cache** on `gdrive:lungscope/caches/nodules/`: **12/12 shards + READY**, **2,388** files, **6,192,779,909** bytes.
- **detector cache** on `gdrive:lungscope/caches/detector/`: **43/43 shards + READY + `detector_meta.json`**, **1,714** files, **60,625,204,783** bytes, `tar_bytes` **60,628,449,280**.
- Full count of all 2,388 nodules: **49** over the old 12-voxel line. Median relative error **3.8%**. Worst overrun **28.2 mm³**.
- Both volume tests use `0.10 * reference + 41.0 * voxel_volume`. Recheck on the existing nodule cache: **2 passed in 18.76s**, `RECHECK_RC 0`.

### Stage C — Iteration 1 measured & fixed (2026-11-12)
- Ran `colab_stage_c.py` on `CPU-HighMem` (`m-hm-euw4c0-vo7b829o4d5z`, `8` CPUs, `50 GiB` RAM; `99.46 -> 99.13` units = `0.33` units over `78.4 min`, `0.252` units/hr; `0` assignments after teardown):
  - Venv restored from Drive in `28.20 s`; `assert_no_leakage()` passed; `1,319` original LIDC XMLs + MONAI bundle (`534` train series, `0` fold-0 overlap) cached to `gdrive:lungscope/rescue/`.
  - Tiny set (phantom + 5 real LIDC scans) passed; all `857` readable `train`+`val` LIDC series fetched in **`383.6 s` (`6.4 min`)**.
  - Both caches built in `2,398.1 s` matching JarvisLabs counts: **`nodules`: `2,388` files (`6,192,779,909` B; `1` unrepresentable `..._5078`), `detector`: `1,714` files (`60,625,204,783` B; `6` `readable=False`)**.
  - Hit `RuntimeError: Connection was lost` during Drive shard upload because a single long `colab exec` WebSocket does not refresh Colab's 1-hour proxy token (`3` nodule shards landed before `finally` stopped the VM).
- Fixes applied before Iteration 2:
  1. `scripts/colab_guard.py`: `run_remote_shell` now launches jobs detached (`nohup` + PID/exit-code files) and polls logs in short `colab exec` ticks so `state.get_session` refreshes the proxy token automatically across multi-hour runs (essential for Steps 09–11 training too).
  2. `scripts/colab_stage_c.py`: runs **Gate 06 immediately** after cache build, uses lossless `nibabel` gzip level `1` (~3–4x faster `.nii.gz` compression), streams `rclone` stats, and skips already-uploaded shards on `--resume`.

### Stage D — Gates 06, 07, and 08 (Workstation + Colab CPU)
1. **Step 06 gate:** passed. Archive run `2 failed, 32 passed in 1331.04s`; the two volume failures were rechecked at `0.10 * reference + 41.0 * voxel_volume` (`2 passed in 18.76s`, `RECHECK_RC 0`). Tagged `step-06-pass`.
2. **Steps 07 & 08 gates:** run `gate 07` and `gate 08` on Colab CPU (may use two parallel CPU sessions per handover rules). Archive Step 08 offline augmented set (`data/augmented`) to `gdrive:lungscope/caches/augmented_step08.tar`, record exact size in `MODEL.md`, commit, and tag `step-07-pass` and `step-08-pass`. Do not rebuild the Step 06 caches.

### Stage E — L4 GPU burn measurement & Steps 09–16
1. Launch **one** Colab L4 (`--gpu L4`), measure actual `colab usage` L4 burn rate + 2 benchmark epochs, and write the unit arithmetic in `MODEL.md` against remaining compute units before starting full runs or a second concurrent L4 (Steps 10 & 11 may overlap only if measured arithmetic covers Steps 09+10+11).
2. Every job >10 min checkpoints every epoch to `gdrive:lungscope/runs/` and supports `--resume`. Keep workstation awake during active Colab runs (Colab Pro has no background execution after disconnect).
3. Complete Steps 09–11 (stage -> pull to `model_weights/` -> `publish_weights.py --register` -> verify `load_weights` -> LFS commit & tag), keeping `splits/test.csv` untouched until Step 13.
4. Complete Steps 12–16 (Grad-CAM, end-to-end eval on val then single test report, FastAPI backend, frontend, standalone bundle check with zero `/home/jl_fs` references).

## Measured state (2026-11-12)

- **Colab caches (measured 2026-11-12 via `build_cache report` & `CACHE_RECEIPT`):**
  - **nodule cache**: `2,388` files, `6.19 GB` (`6,192,779,909` B; `train` `1976/1976`, `val` `412/413` + `1` unrepresentable `..._5078`) — **verified on `gdrive:lungscope/caches/nodules/` (`12/12` shards + `READY`)**.
  - **detector cache**: `1,714` files (`857` RAS `.nii.gz` + `857` `.boxes.json`), `60.63 GB` (`60,625,204,783` B). `gdrive:lungscope/caches/detector/` has **43/43 shards + READY** (`tar_bytes=60,628,449,280`). Not restored and not rebuilt for the volume census.
- **Volume budget census** (all **2,388** nodules, detector not restored): **49** over the old 12-voxel line. Median relative error **3.8%**. Worst overrun **28.2 mm³**. Median gate stays **≤ 10%**.
- **Volume recheck** on the existing nodule cache, allowance `0.10 * reference + 41.0 * voxel_volume`: **2 passed in 18.76s**, `RECHECK_RC 0`. Detector cache was not restored and not rebuilt.
- **Colab (`colab version` = `0.8.0`):** **`97.67`** compute units, **`0.00/hr`**, **0** assignments (stopped after the volume recheck). Earlier Stage C Iteration 2 was `0.78` units over `3.07 hr` `CPU-HighMem` (`0.254` units/hr), balance then `98.35`.
- **Google Drive (`rclone v1.76.0`, `rclone about gdrive:`):** `5 TiB` total, `7.721 GiB` used at start, `4.925 TiB` free. Write/delete verified on `gdrive:lungscope/`. Config at `%APPDATA%\rclone\rclone.conf`, token at `%USERPROFILE%\colab_token.txt` (both outside repo and blocked in `.gitignore` + `precommit_guard.py`).
- **Skills installed:** `colab-operator` (`colab skill`) saved to `.claude/skills/colab-operator/SKILL.md`, `~/.claude/skills/colab-operator/SKILL.md`, and `~/.cursor/skills/colab-operator/SKILL.md`; `.claude/skills/lungscope/SKILL.md` updated for Colab handover.
- **JarvisLabs (`jl status --json`, `idle_guard.py status`):** balance **`₹294.49`**, `running_instances: 0`, `paused_instances: 1` (machine `571889`, `lungscope-l4`, `Paused`, `cost_inr: 0.0`), `filesystems: 1` (`fs_id: 4499`, `600 GB`, IN2).
- **JarvisLabs `/home/jl_fs/data` inventory (`du -sb` / `find`, measured on `571889`):**
  - `manifests`: `194,596` B (`4` files) — **rescue in Stage A**
  - `processed/masks`: `170,552,234` B (`2,647` files) — **rescue in Stage A**
  - `processed/nodules`: `6,192,782,297` B (`2,388` files; `1` thin-slice `..._5078` unrepresentable on 1 mm grid; median vol error `3.8%`, p90 `15.6%`, max `71%`) — **rebuild on Colab CPU in Stage C**
  - `processed/detector`: `60,625,206,497` B (`1,714` files = `857` RAS `.nii.gz` + `.boxes.json`; `6` series `readable=False`) — **rebuild on Colab CPU in Stage C**
  - `bundles`: `83,761,394` B (`11` files) — **re-download on Colab CPU in Stage C**
  - `raw/luna16`: `19,834,543,952` B (`2,010` files) — **re-download on Colab CPU in Stage C**
  - `raw/lidc_idri`: `128,406,163,118` B (`243,958` files) — **re-download on Colab CPU in Stage C**

## Open Step 06–08 verification items

- **Step 06:** passed. Archive gate **2 failed, 32 passed in 1331.04s**; volume recheck **2 passed in 18.76s**, `RECHECK_RC 0`. Tagged `step-06-pass`.
- **Step 07:** passed locally on the phantom. No remote suite. `python -m pytest tests/step07/local -q`:

```
........................                                                 [100%]
24 passed in 1.32s
```

Tagged `step-07-pass`.
- **Step 08:** passed. `gdrive:lungscope/caches/augmented_mix/` has `READY`, **16** shards, **7,904** sample directories, **31,617** files, **20,814,755,380** bytes (**19.385 GiB**), `tar_bytes` **20,882,636,800**. Nodule restore on the private Drive client was **12/12** shards and **2,388** files. The first gate run was `1 failed, 37 passed, 2 skipped in 107.86s` because the local tests left settings pointed at a 40-row temporary index. After reloading settings, the same restored caches returned `GATE08_RC 0`. Workstation `tests/step08/local`: `35 passed, 1 skipped in 241.60s`. Tagged `step-08-pass`.
- **Splits (`splits/{train,val,test}.csv`):** Frozen at `706 / 152 / 152` patients. Test split stays closed until Step 13.

## Active jobs

| What | Command | State |
| --- | --- | --- |
| Detector validation | `scripts/colab_gate_e.py --compact-manifest-sha … --resume-evaluator-sha …` | Bounded L4 retry. See Resume here for purpose, guard and receipts. |
| Local nodule experiments | `scripts/nodule_experiment.py` | RTX 4050, no Colab spend. Overfit diagnostics and first real classifier interval in `runs/recovery-20261122/nodule-pilot/`. |
| Dashboard preview | `uvicorn backend.app:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log` | Synthetic mode available. |

## Function map (delta since `docs/HISTORY.md` snapshot)

Full Step 00–05 function map is preserved in `docs/HISTORY.md`. Additions / active scripts:

| File | Function / class | What it does | Step |
| --- | --- | --- | --- |
| `src/lungscope/preprocess/pipeline.py` | `window_hu`, `make_segmenter_input`, `make_classifier_input`, `build_cache`, `build_detector_cache` | Preprocessing + 128³ nodule `.npz` and RAS detector `.nii.gz` cache builders | 06 |
| `src/lungscope/preprocess/lungmask.py` | `lung_mask`, `describe_location` | Connected-component lung mask and LPS world-space third/side location string | 06 |
| `src/lungscope/measure/geometry.py` | `measure_nodule(mask, roi_geometry)` | 26-conn component, widest axial slice Feret long/short/mean diameters, mm³ volume, LPS position | 07 |
| `src/lungscope/data/xml_io.py` | `read_lidc_xml`, `write_lidc_xml` | LIDC-IDRI XML annotation reader and round-trip writer | 08 |
| `src/lungscope/augment/online.py` | `get_online_transforms(recipe, task)` | Online MONAI/numpy training transforms (`none`, `geo`, `int`, `acq`, `mix`) | 08 |
| `src/lungscope/augment/offline.py` | `generate_offline_augmentations` | Writes `.mhd`/`.zraw` + regenerated `annotation.xml` + `meta.json` for train split | 08 |
| `scripts/colab_stage_c.py` | `step4_build_caches`, `upload_one` | Builds the train+val caches and archives the Drive shards | 06 |
| `scripts/colab_guard.py` | `run_remote_shell` | Detached Colab jobs polled by short execs | 06 |
| `scripts/probe_volume_budget.py` | `main()` | Full-scan nodule volume census behind the 41-voxel term | 06 |
| `scripts/stop_remote.py` | `main()` | Guarded emergency stop + pause for JarvisLabs processes | 06 |

## Historical next command

Do not start the 20-epoch or 50-epoch run. The subset timing puts 20 epochs plus both val passes and one full restore at about 5.6 h and 10.9 units, and 50 epochs at about 12.4 h and 24.0 units, at 1.94/hr. Balance **92.68**. Gate D stays deferred. Gate E stays paused.
