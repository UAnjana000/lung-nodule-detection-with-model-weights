# DATA_LICENSES.md — licences and attribution for every dataset used

Step 03.3 asks for the licence text of each dataset to be recorded here. The texts below are
the licence statements published on each source page, quoted rather than paraphrased. Nothing
in this project redistributes the images: they stay on the Jarvis filesystem, and only derived
tables and trained weights are published.

## LIDC-IDRI

- **Source**: The Cancer Imaging Archive (TCIA) collection `LIDC-IDRI`, also mirrored on
  Imaging Data Commons (IDC) as collection `lidc_idri`.
- **DOI**: 10.7937/K9/TCIA.2015.LO9QL9SX
- **Licence**: Creative Commons Attribution 3.0 Unported (CC BY 3.0).
- **Attribution:** "Armato III, S. G., McLennan, G., Bidaut, L., McNitt-Gray, M. F., Meyer,
  C. R., Reeves, A. P., Zhao, B., Aberle, D. R., Henschke, C. I., Hoffman, E. A., Kazerooni,
  E. A., MacMahon, H., Van Beek, E. J. R., Yankelevitz, D., Biancardi, A. M., Bland, P. H.,
  Brown, M. S., Engelmann, R. M., Laderach, G. E., Max, D., ... Clarke, L. P. (2011). The
  Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): A
  completed reference database of lung nodules on CT scans (LIDC-IDRI) [Data set]. The Cancer
  Imaging Archive. https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX"
- **Notes**: the XML annotations are distributed with the same collection and the same licence.
  pylidc ships a copy of them; this project reads the XML directly rather than relying on the
  pylidc database (see `MODEL.md`, step 04).
- **Retrieved via**: `idc-index` 0.13.4 against the public AWS bucket, IDC data version v25,
  2026-11-10. 1,018 CT series, 125.4 GB.

## LUNA16

- **Source**: LUNA16 grand challenge, files hosted on Zenodo (records 3723295 "LUNA16 Part
  1/2" and 4121926 "LUNA16 Part 2/2").
- **Licence**: Creative Commons Attribution 3.0 Unported (CC BY 3.0), inherited from
  LIDC-IDRI: LUNA16 is a curated subset of the LIDC-IDRI scans, re-released as MetaImage
  volumes, and the challenge asks users to cite the LIDC-IDRI paper above.
- **Attribution:** "Luna16: LUNA16 challenge data (2017). Grand Challenge.
  https://luna16.grand-challenge.org/ — derived from the LIDC-IDRI collection."
- **Notes**: only the CSV annotation files, `subset0` (the fold-0 validation images) and the
  lung-segmentation masks are downloaded, per `JARVIS.md` "Data downloads". Folds 1-9 are the
  same patients as the LIDC-IDRI DICOM already fetched, so they are not duplicated.
- **Retrieved via**: direct HTTPS from Zenodo, verified against the MD5 each record publishes,
  2026-11-10.

## MONAI `lung_nodule_ct_detection` bundle

- **Source**: MONAI Model Zoo, `models/lung_nodule_ct_detection`.
- **Licence**: Apache License 2.0 (the bundle's `LICENSE` file, downloaded with the bundle).
- **Attribution:** "MONAI Consortium. lung_nodule_ct_detection bundle. MONAI Model Zoo.
  https://github.com/Project-MONAI/model-zoo"
- **Notes**: the bundle is the pretrained detector starting point. Its weight file
  (`model.pt`) is downloaded from the NVIDIA URL declared in the bundle's own
  `large_files.yml` and verified against the MD5 that file publishes.
- **Data-split files**: the ten-fold LUNA16 split JSONs linked from the bundle README, from
  `Project-MONAI/MONAI-extra-test-data` release 0.8.1.

## Not used (recorded so the decision is visible)

| Dataset | Why not used |
| --- | --- |
| LNDb | Optional external test only; `STEPS.md` never requires it. Not downloaded. |
| NODE21, LUNA22, LUNA16-DP2D | Third-party re-releases found on Zenodo while probing sources. Not the official challenge data, so not used. |

## Rules this project follows

1. No dataset file is committed to git. `data/` is gitignored and `scripts/precommit_guard.py`
   fails the commit if a `.dcm`, `.mhd`, `.raw`, `.npz` or other data file is staged outside
   `frontend/`.
2. Only derived artefacts are published: the manifest tables, masks the project computes, and
   model weights. Each carries the attribution above in `model_weights/MANIFEST.json`.
3. No source requires a login, a form or a licence click. If one starts to, the build stops and
   asks (`START.md` rule 5).
