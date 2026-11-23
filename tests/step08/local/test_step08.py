"""Step 08 gate: augmentation, and an LIDC XML for every augmented sample.

Two halves, and the tests mirror them. The XML half needs no augmentation at all: a mask must
survive being written as LIDC edge points and read back, because the whole reason augmented
samples carry an ``annotation.xml`` is that the same reader loads real and synthetic data. The
augmentation half then checks the three properties that make the on-disk set trustworthy -- the
XML mask matches the mask the transform produced, the image is not the source image, and the
image loads through the ordinary `load_scan` path.

Where the real data is not present locally (no step 06 nodule cache, where the 20-sample gate
line runs on the instance), the same code paths are exercised on synthetic crops written into a
temporary data directory with the exact cache keys. That is deliberate: a test that skips
whenever the instance is asleep proves nothing, and the properties being checked -- the XML
round trip, the register between image and mask, reproducibility, the HU budget, the on-disk
format -- do not depend on whose lung the voxels came from.

Two gate lines cannot be answered without the instance and skip with a reason:

* the pylidc comparison, which needs the original LIDC XML archive and a working pylidc;
* the zoom line's ``measure_nodule``, which step 07 owns. When that module exists locally the
  test runs against it; until then it skips rather than reimplementing the measurement engine
  here, because a second implementation would not be the thing step 08 is supposed to be
  checked against.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
PHANTOM = REPO_ROOT / "data" / "fixtures" / "phantom"
NODULE_TABLE = REPO_ROOT / "data" / "nodules.parquet"
TRAIN_CSV = REPO_ROOT / "splits" / "train.csv"
VAL_CSV = REPO_ROOT / "splits" / "val.csv"

#: `STEPS.md` step 08 numbers, so a changed gate fails here rather than silently drifting.
MAX_ROUND_TRIP_DICE_DROP = 0.10  # mean Dice >= 0.90
MAX_CENTROID_SHIFT_VOX = 1.0
MIN_AUGMENTED_DICE = 0.90
ZOOM_LOW, ZOOM_HIGH = 1.05, 1.15
HU_BUDGET = 30.0
N_ROUND_TRIP = 50
N_AUGMENTED = 20

#: Smallest mask, in voxels, on which a 1.1 zoom is measurable at all.
#:
#: A linear-interpolated warp cannot grow a lesion whose boundary stays inside the same voxels:
#: below this size the resampling reproduces the source mask exactly and the equivalent
#: diameter does not move (measured ratio 1.0000). Measured through `apply_parameters` -- the
#: same `affine_transform` path the gate uses -- on centred spheres of growing radius:
#:
#:     r=3.0  136 vox   1.0000    r=5.0  552 vox   1.0803
#:     r=4.0  280 vox   1.0094    r=6.0  912 vox   1.1054
#:     r=4.5  360 vox   1.0627    r=8.0  2176 vox  1.1030
#:
#: So 360 voxels is the first size that clears the gate's 1.05 floor, and anything smaller
#: would fail for a reason that is about voxelisation, not about the augmentation being wrong.
#: An area-weighted (supersampled) warp was measured too and does not give a usable cutoff: at
#: r=4 it is unstable in both directions (1.0874 at 2x, 1.0367 at 3x), because below this size
#: the sampling choice dominates the answer rather than the requested zoom. Note that the Dice
#: in those measurements is against the *un-zoomed* source, so a faithful 1.1 zoom necessarily
#: scores ~0.87-0.89 there; a Dice near 1.0 would mean the zoom did not happen.
ZOOM_RESOLVABLE_VOXELS = 360


# --------------------------------------------------------------------- layout


def _settings():
    from lungscope.settings import get_settings

    return get_settings()


def _optional_import_missing(module: str) -> bool:
    """Whether an optional dependency is absent, without importing its heavy dependencies.

    ``importorskip`` is not used here because the gate needs to report *which* of its two
    inputs is missing, and a single skip reason hides that.
    """
    import importlib.util

    return importlib.util.find_spec(module) is None


@pytest.fixture(scope="module")
def synthetic_data(tmp_path_factory):
    """A data directory holding 20 nodule caches, so the set generator runs offline.

    The caches use the real training patients and the real diameters from
    `data/nodules.parquet`, and carry exactly the keys `load_nodule_cache` promises. Only the
    voxels are invented, because the DICOM series live on the instance.
    """
    return tmp_path_factory.mktemp("step08_data")


@pytest.fixture(scope="module")
def config(synthetic_data, monkeypatch_module):
    """The augment config, pointed at the temporary data directory."""
    monkeypatch_module.setenv("LUNGSCOPE_DATA_DIR", str(synthetic_data))
    from lungscope import settings as settings_module

    settings_module.reload_settings()

    from lungscope.augment import reload_augment_config

    return reload_augment_config()


@pytest.fixture(scope="module")
def monkeypatch_module():
    """A `monkeypatch` that lives as long as the module-scoped fixture that needs it."""
    from _pytest.monkeypatch import MonkeyPatch

    patcher = MonkeyPatch()
    yield patcher
    patcher.undo()
    # The env var is restored, but settings and the augment config are cached. Without a
    # reload the next test file keeps reading this module's temporary data directory.
    from lungscope.augment import reload_augment_config
    from lungscope.settings import reload_settings

    reload_settings()
    reload_augment_config()


# ------------------------------------------------------------------ shapes


def _sphere_field(shape, center, radius):
    z, y, x = np.indices(shape, dtype=np.float64)
    return np.sqrt(
        (z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2
    ) <= radius


def realistic_nodule(seed: int, shape=(128, 128, 128)) -> np.ndarray:
    """A lobulated, optionally spiculated mask of 4-30 mm, centred in the cube.

    Real LIDC consensus masks are not spheres, and a sphere is the easiest possible input for a
    contour round trip. Two or three overlapping spheres plus a thin spicule give concave
    boundaries and a one-voxel-wide protrusion, which is where an outline reader is most likely
    to lose or gain voxels.
    """
    rng = np.random.default_rng(seed)
    center = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
    radius = rng.uniform(2.0, 15.0)

    mask = np.zeros(shape, dtype=bool)
    for _ in range(int(rng.integers(2, 4))):
        offset = rng.uniform(-radius * 0.4, radius * 0.4, 3)
        lobe = radius * rng.uniform(0.55, 1.0)
        mask |= _sphere_field(shape, center + offset, lobe)

    if rng.random() < 0.4:
        angle = rng.uniform(0.0, np.pi)
        for step in np.linspace(radius * 0.9, radius * 1.35, 6):
            i = int(round(center[0] + step * np.cos(angle)))
            j = int(round(center[1] + step * np.sin(angle)))
            k = int(round(center[2]))
            if 0 <= i < shape[0] and 0 <= j < shape[1] and 0 <= k < shape[2]:
                mask[i, j, k] = True
    return mask


def dice(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left).astype(bool)
    b = np.asarray(right).astype(bool)
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else float(2.0 * (a & b).sum() / total)


def centroid(mask: np.ndarray) -> np.ndarray:
    occupied = np.argwhere(np.asarray(mask).astype(bool))
    return occupied.mean(axis=0)


def cube_roi(array, spacing=(1.0, 1.0, 1.0), origin=(-64.0, -64.0, -120.0)):
    """A `Roi` over a cube, so XML writing has real slice positions to use."""
    from lungscope.io.geometry import Roi

    shape = np.asarray(array).shape
    return Roi(
        array=np.asarray(array),
        spacing_xyz=spacing,
        origin_xyz=origin,
        direction=np.eye(3),
        center_zyx=tuple(float(v) for v in (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0),
    )


# ============================================================ the config file


def test_the_recipes_and_k_come_from_the_config_file(config) -> None:
    """`STEPS.md` step 08: the recipes and K live in configs/augment.yaml."""
    from lungscope.augment import RECIPE_NAMES

    assert config.k >= 1, "K must be at least 1"
    assert config.seed >= 0
    for name in RECIPE_NAMES:
        assert name in config.raw["recipes"], f"augment.yaml has no {name!r} recipe"

    # `geo` acts on geometry, `int` on intensities, `acq` on acquisition, `mix` on all three.
    assert "rotation" in config.recipe_transforms("geo")
    assert "hu_shift" in config.recipe_transforms("int")
    assert "thick_slice" in config.recipe_transforms("acq")
    mixed = set(config.recipe_transforms("mix"))
    assert {"rotation", "noise", "thick_slice"} <= mixed, (
        f"`mix` should draw from all three groups, got {sorted(mixed)}"
    )
    assert config.recipe_transforms("none") == ()


def test_the_geometric_bounds_are_the_ones_architecture_fixes(config) -> None:
    """`ARCHITECTURE.md` 5.5: rotation <= 15 deg, zoom 0.9-1.1, translation small."""
    rotation = config.transform("rotation")
    assert rotation["max_deg"] <= 15.0, f"rotation {rotation['max_deg']} exceeds 15 deg"

    zoom = config.transform("zoom")
    assert 0.9 - 1e-9 <= zoom["min"] and zoom["max"] <= 1.1 + 1e-9, (
        f"zoom {zoom['min']}..{zoom['max']} leaves 0.9..1.1"
    )

    # "Small" relative to a 128 voxel cube: 5 voxels is under 4 % of the edge.
    assert config.transform("translation")["max_vox"] <= 0.05 * config.size_vox


def test_the_hu_shift_stays_within_twenty(config) -> None:
    """`ARCHITECTURE.md` 5.5: HU shift <= +/-20, and the classifier's is milder still."""
    default = config.transform("hu_shift")
    assert default["max_hu"] <= 20.0, f"HU shift {default['max_hu']} exceeds 20"

    mild = config.transform("hu_shift", "classifier")
    assert mild["max_hu"] < default["max_hu"], (
        "the classifier's HU shift must be milder than the default: absolute HU carries the "
        "solidity and calcification signal"
    )


def test_the_classifier_intensity_profile_is_mild_everywhere(config) -> None:
    """Not just the HU shift: noise, blur and contrast are all gentler for the classifier."""
    for name in ("noise", "blur", "contrast"):
        default = config.transform(name)
        mild = config.transform(name, "classifier")
        assert mild != default, f"the classifier profile does not override {name}"
        if name == "noise":
            assert mild["std_hu"] < default["std_hu"]
            assert mild["prob"] <= default["prob"]
        elif name == "blur":
            assert mild["sigma_vox_max"] < default["sigma_vox_max"]
        else:
            assert (mild["max_factor"] - mild["min_factor"]) < (
                default["max_factor"] - default["min_factor"]
            )


def test_every_number_in_the_config_is_used_once(config) -> None:
    """A probability outside its own group is a sign the YAML and the code disagree."""
    transforms = set(config.raw["transforms"])
    grouped = {name for group in config.raw["groups"].values() for name in group}
    assert grouped <= transforms, f"groups name unknown transforms: {sorted(grouped - transforms)}"
    for recipe in config.raw["recipes"]:
        for name in config.recipe_transforms(recipe):
            assert name in transforms, f"recipe {recipe} names unknown transform {name!r}"


def test_the_mechanism_numbers_come_from_the_config_file(config) -> None:
    """The warp threshold and the re-anchoring are numbers too, so they live in the YAML.

    They are not augmentation parameters -- they are how the transform is implemented -- but a
    copy of them in Python would let the offline set and the online pipeline drift apart, which
    is the failure `STEPS.md` step 08 is trying to make impossible.
    """
    assert 0.0 < config.mask_threshold < 1.0
    assert config.reanchor_sigma_vox > 0
    assert config.reanchor_iterations >= 1

    # The loader must refuse a config that forgot the block rather than defaulting silently.
    import yaml

    from lungscope.augment import AugmentConfig, config_path

    raw = yaml.safe_load(config_path().read_text(encoding="utf-8"))
    del raw["mechanism"]
    incomplete = AugmentConfig(raw=raw)
    with pytest.raises(KeyError):
        _ = incomplete.mask_threshold


# ================================================================ online plan


def test_the_online_plan_matches_the_model_and_recipe(config) -> None:
    """`get_train_transforms` must build what ARCHITECTURE.md 5.5 lists, and nothing else."""
    from lungscope.augment import MODEL_NAMES
    from lungscope.augment.online import transform_plan

    for model_name in MODEL_NAMES:
        assert transform_plan(model_name, "none") == ()
        # `geo` online is the geometric list, with elastic left offline because MONAI's
        # elastic is expensive per sample.
        assert transform_plan(model_name, "geo") == (
            "flip",
            "rotation",
            "zoom",
            "translation",
        )
        assert transform_plan(model_name, "int") == ("noise", "blur", "hu_shift")
        # The acquisition simulation is offline only.
        assert transform_plan(model_name, "acq") == ()

    mixed = transform_plan("segmenter", "mix")
    assert "flip" in mixed and "noise" in mixed, mixed


def test_unknown_models_and_recipes_are_refused(config) -> None:
    """A silently defaulted pipeline is discovered only after a training run."""
    from lungscope.augment.online import transform_plan

    with pytest.raises(ValueError):
        transform_plan("classifier_v2", "geo")
    with pytest.raises(ValueError):
        transform_plan("segmenter", "geometric")
    with pytest.raises(KeyError):
        config.transform("gaussian_soup")


def test_the_classifier_and_segmenter_use_different_intensity_numbers(config) -> None:
    assert config.profile_for("classifier") == "classifier"
    assert config.profile_for("segmenter") is None
    assert config.profile_for("detector") is None


def test_get_train_transforms_returns_a_monai_compose() -> None:
    """Needs MONAI, which the remote venv has and the local uvx set does not."""
    pytest.importorskip("monai")
    from lungscope.augment.online import get_train_transforms

    pipeline = get_train_transforms("segmenter", "mix")
    assert pipeline is not None
    assert len(pipeline.transforms) > 0
    empty = get_train_transforms("segmenter", "none")
    assert len(empty.transforms) == 0


def test_online_translation_cap_preserves_image_mask_alignment(config, monkeypatch) -> None:
    from copy import deepcopy

    pytest.importorskip("monai")
    from lungscope.augment import AugmentConfig
    from lungscope.augment import online

    values = deepcopy(config.raw)
    values["online"]["transforms"] = ["translation"]
    values["transforms"]["translation"]["prob"] = 1.0
    monkeypatch.setattr(online, "get_augment_config", lambda: AugmentConfig(raw=values))
    mask = np.zeros((1, 21, 21, 21), dtype=np.float32)
    mask[:, 8:13, 8:13, 8:13] = 1.0
    default = online.get_train_transforms("segmenter", "mix")
    stopped = online.get_train_transforms("segmenter", "mix", translation_max_vox=0.0)
    default.set_random_state(seed=17)
    stopped.set_random_state(seed=17)
    default_result = default({"image": mask.copy(), "mask": mask.copy()})
    stopped_result = stopped({"image": mask.copy(), "mask": mask.copy()})
    assert not np.array_equal(default_result["mask"], mask)
    assert np.array_equal(stopped_result["mask"], mask)
    np.testing.assert_allclose(stopped_result["image"], mask, atol=1e-5)


# ============================================== one draw, applied to both arrays


def test_a_draw_applies_to_image_and_mask_together(config) -> None:
    """A geometric transform that moved only the image would silently mislabel every voxel."""
    from lungscope.augment.online import apply_parameters

    mask = realistic_nodule(0).astype(np.uint8)
    image = np.where(mask > 0, 40.0, -850.0).astype(np.float32)

    parameters = {
        "recipe": "geo",
        "geometric": {
            "flip_axes": [1],
            "rotation": {"deg": 12.0},
            "zoom": {"factor": 1.08},
            "translation": {"vox": [2.0, -1.0, 1.5]},
            "elastic": None,
        },
        "intensity": None,
        "acquisition": None,
    }
    rng = np.random.default_rng(0)
    warped_image, warped_mask = apply_parameters(
        image, mask, parameters, rng=rng, pad_hu=-1000.0, config=config
    )
    assert warped_mask.shape == mask.shape
    assert set(np.unique(warped_mask)) <= {0, 1}, "the mask must stay binary"
    assert int(warped_mask.sum()) > 0, "the transform erased the nodule"

    # The lesion is still the bright thing: wherever the new mask says tissue, the new image
    # must be tissue. That is the register the gate line is about.
    inside = warped_mask.astype(bool)
    assert float(warped_image[inside].mean()) > -100.0, (
        "the mask no longer sits on the lesion: "
        f"mean HU inside it is {float(warped_image[inside].mean()):.0f}"
    )
    outside = ~inside
    assert float(warped_image[outside].mean()) < float(warped_image[inside].mean())


def test_a_flip_is_exact_and_moves_both_arrays(config) -> None:
    """A flip needs no interpolation, so it is the one check with an exact expected array."""
    from lungscope.augment.online import apply_parameters

    mask = realistic_nodule(1).astype(np.uint8)
    image = np.where(mask > 0, 40.0, -850.0).astype(np.float32)
    parameters = {
        "recipe": "geo",
        "geometric": {"flip_axes": [0, 2], "rotation": None, "zoom": None,
                      "translation": None, "elastic": None},
        "intensity": None,
        "acquisition": None,
    }
    warped_image, warped_mask = apply_parameters(
        image, mask, parameters, rng=np.random.default_rng(0), pad_hu=-1000.0, config=config
    )
    assert np.array_equal(warped_mask, np.flip(mask, axis=(0, 2)))
    assert np.array_equal(warped_image, np.flip(image, axis=(0, 2)))


def test_a_zoom_of_one_point_one_grows_the_mask_by_about_ten_percent(config) -> None:
    """The volume ratios the zoom gate depends on, measured on this project's warp."""
    from lungscope.augment.online import apply_parameters

    ratios = []
    for seed in range(6):
        mask = realistic_nodule(seed).astype(np.uint8)
        if mask.sum() < 200:
            continue
        image = np.where(mask > 0, 40.0, -850.0).astype(np.float32)
        parameters = {
            "recipe": "geo",
            "geometric": {"flip_axes": [], "rotation": None, "zoom": {"factor": 1.1},
                          "translation": None, "elastic": None},
            "intensity": None,
            "acquisition": None,
        }
        _, warped = apply_parameters(
            image, mask, parameters, rng=np.random.default_rng(seed), pad_hu=-1000.0,
            config=config,
        )

        def _diameter(count):
            return 2.0 * (3.0 * float(count) / (4.0 * np.pi)) ** (1.0 / 3.0)

        ratios.append(_diameter(warped.sum()) / _diameter(mask.sum()))

    assert ratios, "no sample was large enough to zoom"
    mean_ratio = float(np.mean(ratios))
    assert 1.03 <= mean_ratio <= 1.20, (
        f"a 1.1 zoom moved the equivalent diameter by {mean_ratio:.3f}x, not ~1.1x"
    )


def test_the_sample_parameters_are_reported_per_component(config) -> None:
    """`meta.json` promises the exact transform parameters, so they must be separable."""
    from lungscope.augment.online import sample_parameters

    for seed in range(6):
        parameters = sample_parameters(
            "mix",
            np.random.default_rng(seed),
            config=config,
        )
        assert set(parameters) == {"recipe", "geometric", "intensity", "acquisition"}
        geometric = parameters["geometric"]
        assert geometric is not None
        for key in ("flip_axes", "rotation", "zoom", "translation", "elastic"):
            assert key in geometric, f"a geometric draw does not report {key}"


def test_a_recipe_leaves_the_groups_it_does_not_use_empty(config) -> None:
    """An `int` sample must not carry a rotation field that a later reader might apply."""
    from lungscope.augment.online import sample_parameters

    parameters = sample_parameters("int", np.random.default_rng(0), config=config)
    assert parameters["geometric"] is None
    assert parameters["acquisition"] is None
    assert parameters["intensity"] is not None

    parameters = sample_parameters("geo", np.random.default_rng(0), config=config)
    assert parameters["intensity"] is None
    assert parameters["geometric"] is not None


# =================================================== gate: the XML round trip


def test_the_xml_round_trip_holds_over_fifty_nodules(config) -> None:
    """Gate 1: `read_lidc_xml(write_lidc_xml(mask))` vs the mask, 50 nodules, Dice >= 0.90."""
    from lungscope.io.xml_io import read_lidc_xml, write_mask_xml

    scores, shifts = [], []
    for seed in range(N_ROUND_TRIP):
        mask = realistic_nodule(seed).astype(np.uint8)
        geometry = cube_roi(np.zeros_like(mask, dtype=np.int16))

        path = write_mask_xml(
            Path(config.augmented_dir("test-roundtrip")) / f"mask_{seed}.xml",
            mask,
            geometry,
            patient_id="LIDC-IDRI-0001",
            ratings={"texture": 5, "calcification": 6},
        )
        document = read_lidc_xml(path, geometry=geometry)
        assert document.n_nodules == 1, f"nodule {seed}: {document.n_nodules} nodules written"
        restored = np.asarray(document.nodules[0].mask, dtype=np.uint8)

        scores.append(dice(mask, restored))
        shifts.append(float(np.abs(centroid(mask) - centroid(restored)).max()))
        path.unlink(missing_ok=True)

    mean_score = float(np.mean(scores))
    assert mean_score >= 1.0 - MAX_ROUND_TRIP_DICE_DROP, (
        f"mean Dice {mean_score:.3f} over {N_ROUND_TRIP} nodules; the gate needs >= 0.90"
    )
    assert max(shifts) <= MAX_CENTROID_SHIFT_VOX, (
        f"worst centroid shift {max(shifts):.2f} voxels; the gate allows 1"
    )


def test_the_xml_records_world_slice_positions_not_indices(config) -> None:
    """A reader that wrote the slice index would put every outline on the wrong plane."""
    from lungscope.io.xml_io import read_lidc_xml, write_mask_xml

    mask = np.zeros((5, 32, 32), dtype=np.uint8)
    mask[2, 14:18, 14:18] = 1
    geometry = cube_roi(np.zeros((5, 32, 32), dtype=np.int16), origin=(-16.0, -16.0, 100.0))

    path = write_mask_xml(
        Path(config.augmented_dir("test-roundtrip")) / "positions.xml",
        mask,
        geometry,
        patient_id="LIDC-IDRI-0001",
    )
    try:
        document = read_lidc_xml(path)
        assert document.n_nodules == 1
        rois = document.nodules[0].rois
        assert len(rois) == 1, f"only slice 2 is occupied, {len(rois)} ROIs were written"
        # origin z 100, spacing 1: slice 2 sits at 102 mm, never at the index 2.
        assert abs(rois[0].z_position - 102.0) < 0.01, (
            f"z_position {rois[0].z_position} is not the world position of slice 2"
        )
        restored = read_lidc_xml(path, geometry=geometry).nodules[0].mask
        assert np.array_equal(np.asarray(restored), mask)
    finally:
        path.unlink(missing_ok=True)


def test_the_xml_keeps_a_missing_rating_missing(config) -> None:
    """`ARCHITECTURE.md` 5.3: a missing label is never a negative; it must not become a value."""
    from lungscope.io.xml_io import read_lidc_xml, write_mask_xml

    mask = realistic_nodule(3).astype(np.uint8)
    geometry = cube_roi(np.zeros_like(mask, dtype=np.int16))
    path = write_mask_xml(
        Path(config.augmented_dir("test-roundtrip")) / "ratings.xml",
        mask,
        geometry,
        patient_id="LIDC-IDRI-0001",
        ratings={"texture": 5},  # calcification and the rest deliberately absent
    )
    try:
        document = read_lidc_xml(path, geometry=geometry)
        ratings = document.nodules[0].ratings
        assert ratings["texture"] == 5, "the rating that was given must survive"
        assert ratings["calcification"] is None, (
            f"a missing rating came back as {ratings['calcification']!r}"
        )
    finally:
        path.unlink(missing_ok=True)


def test_the_xml_round_trip_on_original_lidc_files() -> None:
    """Gate 2: our reader against pylidc on 20 **original** LIDC XML files.

    This line needs two things a workstation does not have: the published LIDC XML archive and
    the annotation data it is compared against. It is implemented once, in
    `tests/step08/remote/test_step08_remote.py`, which reads the archive and the annotations
    shipped inside `pylidc` and compares contour by contour.

    It is deliberately not reimplemented here. A second version would need its own copy of the
    matching and rasterising logic, and the two would drift; worse, it would not be the thing
    the gate is supposed to check -- the reader against *someone else's* annotations. So this
    skips with that reason rather than passing on a weakened substitute.
    """
    pylidc_missing = _optional_import_missing("pylidc")
    xml_root = _settings().raw_dir / "lidc_idri_xml"
    archive_missing = not xml_root.is_dir() or not any(xml_root.rglob("*.xml"))

    if not pylidc_missing and not archive_missing:
        pytest.skip(
            f"both inputs are present ({xml_root}), so this line can run -- but its single "
            "implementation is in tests/step08/remote/test_step08_remote.py; run that module "
            "on the instance so the gate is checked against one comparison, not two"
        )
    missing = []
    if pylidc_missing:
        missing.append("pylidc is not installed")
    if archive_missing:
        missing.append(f"{xml_root} holds no XML files")
    pytest.skip(
        "the pylidc comparison needs the original LIDC XML archive and the annotation data: "
        + "; ".join(missing)
        + ". The remote half owns it (tests/step08/remote/test_step08_remote.py)"
    )


# ==================================================== gate: augmented samples


@pytest.fixture(scope="module")
def augmented_set(config):
    """20 augmented samples from the training split, plus the in-memory masks they came from.

    Built through `generate_augmented_set`, not by writing samples one at a time, so the gate
    exercises the same function the detached full-set job will run.
    """
    from lungscope.augment import offline

    table = offline.training_nodules(config)
    if not len(table):
        pytest.skip("data/nodules.parquet holds no training patients")

    chosen = table.head(N_AUGMENTED)
    _write_synthetic_caches(chosen, config)

    # `int` for the HU line and `mix` for the register line; one sample each is enough to
    # check the format, and both recipes are generated so a recipe-specific bug shows up.
    frame = offline.generate_augmented_set("int", 1, limit=N_AUGMENTED, verbose=False, config=config)
    assert len(frame) == N_AUGMENTED, (
        f"the generator wrote {len(frame)} samples for {N_AUGMENTED} nodules; it probably "
        "skipped the nodules whose cache was missing"
    )
    return frame


def _write_synthetic_caches(table, config) -> None:
    """One step 06 cache per nodule, with the exact keys the loader promises.

    The nodule is drawn at the diameter the real table records, so a 4 mm and a 30 mm lesion are
    both represented and the zoom and HU checks are not run on a single convenient size.
    """
    from lungscope.config import get_config
    from lungscope.preprocess.pipeline import NODULE_CACHE_KEYS

    out = get_config().cache_dir("nodule")
    out.mkdir(parents=True, exist_ok=True)

    for row in table.itertuples():
        nodule_uid = str(row.nodule_uid)
        path = out / f"{nodule_uid}.npz"
        if path.is_file():
            continue

        diameter_mm = float(getattr(row, "diameter_mm", 8.0) or 8.0)
        radius = float(np.clip(diameter_mm / 2.0, 2.0, 60.0))
        shape = (128, 128, 128)
        center = (np.asarray(shape, dtype=np.float64) - 1.0) / 2.0
        mask = _sphere_field(shape, center, radius)

        solidity = str(getattr(row, "solidity", "") or "")
        tissue_hu = {"ggo": -600.0, "part_solid": -300.0, "solid": 40.0}.get(solidity, 40.0)
        # A stable per-nodule seed: `hash()` of a string is salted per process, so two runs
        # would write different noise and the reproducibility check would be meaningless.
        seed = int(np.frombuffer(nodule_uid.encode("utf-8")[:8].ljust(8, b"\0"), dtype=np.uint64)[0])
        rng = np.random.default_rng(seed % (2**32))
        image = np.where(mask, tissue_hu, -850.0) + rng.normal(0.0, 15.0, shape)
        image = np.rint(image).astype(np.int16)

        payload = {
            "image": image,
            "mask": mask.astype(np.uint8),
            "spacing_xyz": np.asarray([1.0, 1.0, 1.0]),
            "origin_xyz": np.asarray([-64.0, -64.0, -120.0]),
            "direction": np.eye(3),
            "mask_spacing_xyz": np.asarray([1.0, 1.0, 1.0]),
            "mask_origin_xyz": np.asarray([-64.0, -64.0, -120.0]),
            "center_xyz_mm": np.asarray([0.0, 0.0, -56.0]),
            "nodule_uid": np.asarray(nodule_uid),
            "series_uid": np.asarray(str(row.series_uid)),
            "patient_id": np.asarray(str(row.patient_id)),
            "split": np.asarray("train"),
            "solidity": np.asarray(solidity),
            "calcification": np.asarray(str(getattr(row, "calcification", ""))),
            "diameter_mm": np.asarray(diameter_mm),
            "volume_mm3": np.asarray(float(getattr(row, "volume_mm3", 0.0) or 0.0)),
            "n_readers": np.asarray(int(getattr(row, "n_readers", 1) or 1)),
            "compress_level": np.asarray(4),
        }
        missing = [key for key in NODULE_CACHE_KEYS if key not in payload]
        assert not missing, f"the synthetic cache would miss {missing}"
        np.savez_compressed(path, **payload)



def test_the_generated_index_covers_twenty_samples(augmented_set) -> None:
    """A cheap smoke test: an empty set must not pass the others by skipping."""
    assert len(augmented_set) == N_AUGMENTED
    dirs = [Path(p) for p in augmented_set["sample_dir"]]
    for directory in dirs:
        assert directory.is_dir(), f"{directory} is in the index but not on disk"


def test_the_xml_mask_matches_the_transformed_mask(augmented_set, config) -> None:
    """Gate 3: `annotation.xml` against the mask the transform produced, Dice >= 0.90."""
    from lungscope.augment.offline import load_augmented, sample_seeds
    from lungscope.augment.online import apply_parameters, sample_parameters
    from lungscope.preprocess.pipeline import load_nodule_cache

    scores = []
    for row in augmented_set.head(N_AUGMENTED).itertuples():
        payload = load_nodule_cache(str(row.nodule_uid))
        image = np.asarray(payload["image"], dtype=np.float32)
        mask = np.asarray(payload["mask"]).astype(np.uint8)

        # Reproduce exactly what `augment_nodule` did: the same two seeds, the same recipe.
        # The draw and the application get separate generators, so both are needed.
        draw_seed, apply_seed = sample_seeds(int(row.seed), str(row.nodule_uid), int(row.k))
        parameters = sample_parameters(
            str(row.recipe),
            np.random.default_rng(draw_seed),
            config=config,
        )
        _, expected = apply_parameters(
            image,
            mask,
            parameters,
            rng=np.random.default_rng(apply_seed),
            pad_hu=config.pad_hu,
            spacing_zyx=tuple(float(v) for v in payload["spacing_xyz"]),
            config=config,
        )

        _, stored, _ = load_augmented(Path(row.sample_dir))
        score = dice(expected, stored)
        scores.append(score)
        assert score >= MIN_AUGMENTED_DICE, (
            f"{row.sample_uid}: the XML mask has Dice {score:.3f} against the mask the "
            f"transform produced, the gate needs {MIN_AUGMENTED_DICE}"
        )

    assert len(scores) == N_AUGMENTED
    print(f"augmented XML vs in-memory mask: mean Dice {float(np.mean(scores)):.4f}")


def test_the_augmented_image_is_not_the_source_image(augmented_set) -> None:
    """Gate 3: a sample that came out identical to its source would teach nothing."""
    from lungscope.augment.offline import load_augmented
    from lungscope.preprocess.pipeline import load_nodule_cache

    identical = 0
    for row in augmented_set.head(N_AUGMENTED).itertuples():
        source = np.asarray(load_nodule_cache(str(row.nodule_uid))["image"])
        roi, _, _ = load_augmented(Path(row.sample_dir))
        if np.array_equal(np.asarray(roi.array), source):
            identical += 1
    assert identical == 0, f"{identical} of {N_AUGMENTED} augmented images equal their source"


def test_the_augmented_image_loads_through_load_scan(augmented_set, config) -> None:
    """Gate 3: `image.mhd` must be readable by the ordinary loader, with its geometry."""
    from lungscope.io.load import load_scan

    for row in augmented_set.head(N_AUGMENTED).itertuples():
        scan = load_scan(Path(row.image_path))
        assert scan.array.ndim == 3
        assert scan.array.dtype == np.int16, f"{row.sample_uid} is {scan.array.dtype}"
        assert scan.shape_zyx == (config.size_vox, config.size_vox, config.size_vox), (
            f"{row.sample_uid} is {scan.shape_zyx}, expected the configured crop"
        )
        assert scan.source_format == "mhd"
        # A MetaImage without geometry would load with spacing 1 and origin 0, which is not
        # what the crop was taken at.
        assert all(float(v) > 0 for v in scan.spacing_xyz)
        assert any(abs(float(v)) > 0 for v in scan.origin_xyz), (
            f"{row.sample_uid} lost its origin"
        )


def test_the_images_are_compressed_metaimage(augmented_set, config) -> None:
    """Gate 8: `image.mhd` + `image.zraw`, not an uncompressed `.raw`."""
    for row in augmented_set.head(N_AUGMENTED).itertuples():
        directory = Path(row.sample_dir)
        header = directory / config.output("image_name")
        payload = directory / "image.zraw"
        assert header.is_file(), f"{row.sample_uid} has no {header.name}"
        assert payload.is_file(), (
            f"{row.sample_uid} has no image.zraw; the MetaImage is not compressed"
        )
        text = header.read_text(encoding="utf-8", errors="replace")
        assert "CompressedData = True" in text, (
            f"{row.sample_uid}: the header does not declare compression"
        )
        assert "ElementDataFile = image.zraw" in text, (
            f"{row.sample_uid}: the header does not point at the compressed payload"
        )
        assert not (directory / "image.raw").exists(), (
            f"{row.sample_uid} also wrote an uncompressed image.raw"
        )


def test_meta_json_records_the_seed_and_the_parameters(augmented_set, config) -> None:
    """Gate 6: `meta.json` holds the seed and the exact transform parameters."""
    for row in augmented_set.head(N_AUGMENTED).itertuples():
        meta = json.loads((Path(row.sample_dir) / config.output("meta_name")).read_text("utf-8"))
        assert meta["seed"] == int(row.seed), f"{row.sample_uid} does not record its seed"
        assert meta["recipe"] == str(row.recipe)
        assert meta["nodule_uid"] == str(row.nodule_uid)
        assert meta["k"] == int(row.k)
        assert isinstance(meta["parameters"], dict) and meta["parameters"], (
            f"{row.sample_uid} records no transform parameters"
        )
        assert meta["parameters"]["recipe"] == str(row.recipe)
        assert "spacing_xyz" in meta["geometry"] and "shape_zyx" in meta["geometry"]


def test_the_same_seed_reproduces_the_same_array(config) -> None:
    """Gate 6: rerunning with the same seed must reproduce the array exactly."""
    from lungscope.augment.offline import augment_nodule, load_augmented
    from lungscope.preprocess.pipeline import load_nodule_cache

    table = __import__(
        "lungscope.augment.offline", fromlist=["training_nodules"]
    ).training_nodules(config)
    if not len(table):
        pytest.skip("no training patients in the nodule table")

    nodule_uid = str(table.iloc[0].nodule_uid)
    payload = load_nodule_cache(nodule_uid)

    first = augment_nodule(nodule_uid, "mix", 0, config.seed, payload=payload, overwrite=True,
                           config=config)
    original = np.asarray(load_augmented(first)[0].array, dtype=np.int16)

    again = augment_nodule(nodule_uid, "mix", 0, config.seed, payload=payload, overwrite=True,
                           config=config)
    repeated = np.asarray(load_augmented(again)[0].array, dtype=np.int16)
    assert np.array_equal(original, repeated), "the same seed produced a different array"

    other = augment_nodule(nodule_uid, "mix", 0, config.seed + 1, payload=payload,
                           overwrite=True, config=config)
    different = np.asarray(load_augmented(other)[0].array, dtype=np.int16)
    assert not np.array_equal(original, different), (
        "a different seed produced the same array; the generator is not seeded"
    )


def test_the_recorded_parameters_replay_the_sample(config) -> None:
    """`meta.json` is only useful if its parameters can reproduce the sample on their own.

    Run for every recipe that draws a random field -- `mix` can draw elastic, `acq`/`int` draw
    noise -- because the replay skips the parameter draw. A single shared generator would start
    the application from a different state here and reproduce a different noise field, which is
    the bug this line exists to catch, so one recipe is not enough to trust.
    """
    from lungscope.augment.offline import augment_nodule, load_augmented, training_nodules
    from lungscope.preprocess.pipeline import load_nodule_cache

    table = training_nodules(config)
    if not len(table):
        pytest.skip("no training patients in the nodule table")

    nodule_uid = str(table.iloc[0].nodule_uid)
    payload = load_nodule_cache(nodule_uid)

    checked = 0
    consuming = 0
    for recipe in ("geo", "int", "acq", "mix"):
        for k in range(min(config.k, 3)):
            first = augment_nodule(nodule_uid, recipe, k, config.seed, payload=payload,
                                   overwrite=True, config=config)
            recorded = json.loads(
                (first / config.output("meta_name")).read_text(encoding="utf-8")
            )
            expected = np.asarray(load_augmented(first)[0].array, dtype=np.int16)

            replayed = augment_nodule(
                nodule_uid,
                recipe,
                k,
                int(recorded["seed"]),
                payload=payload,
                parameters=recorded["parameters"],
                overwrite=True,
                config=config,
            )
            got = np.asarray(load_augmented(replayed)[0].array, dtype=np.int16)
            assert np.array_equal(expected, got), (
                f"{recipe} k={k}: replaying the parameters stored in meta.json gave a "
                "different array; the application generator is not a pure function of the seed"
            )
            geometric = recorded["parameters"].get("geometric") or {}
            intensity = recorded["parameters"].get("intensity") or {}
            if geometric.get("elastic") or intensity.get("noise"):
                consuming += 1
            checked += 1

    assert checked >= 4, f"only {checked} samples were replayed"
    # A replay of a draw that consumes no randomness during application passes even under a
    # single shared generator, so the test has to know it covered at least one that does.
    # `test_one_generator_would_not_replay` below pins that case deterministically.
    assert consuming >= 1, (
        f"none of the {checked} replayed samples drew elastic or noise, so this test cannot "
        "distinguish a shared generator from two; run it on a nodule whose draw does"
    )


def test_one_generator_would_not_replay(config) -> None:
    """The two-generator design is load-bearing, and this proves the gate can see the bug.

    Applying a drawn parameter set with the generator that produced the draw reproduces the
    array only if the draw consumed no randomness. Replaying ``meta.json`` skips the draw, so a
    shared generator would land in a different state and produce a different noise field. Doing
    both here -- shared versus derived -- makes that difference a test result rather than a
    claim in a comment.
    """
    from lungscope.augment.offline import sample_seeds
    from lungscope.augment.online import apply_parameters, sample_parameters

    mask = realistic_nodule(11, shape=(64, 64, 64)).astype(np.uint8)
    image = np.where(mask > 0, 40.0, -850.0).astype(np.float32)

    draw_seed, apply_seed = sample_seeds(config.seed, "synthetic-nodule", 0)
    assert draw_seed != apply_seed

    # Force the randomness-consuming transforms so the comparison is not at the mercy of a coin.
    parameters = {
        "recipe": "int",
        "geometric": {"flip_axes": [], "rotation": None, "zoom": None, "translation": None,
                      "elastic": None},
        "intensity": {"noise": {"std_hu": 12.0}, "blur": None, "contrast": None,
                      "hu_shift": None},
        "acquisition": None,
    }

    with_derived_seed, _ = apply_parameters(
        image, mask, parameters, rng=np.random.default_rng(apply_seed), pad_hu=-1000.0,
        config=config,
    )
    # A shared generator: the same object the draw would have used, after one draw's worth of
    # coin flips, which is exactly what `augment_nodule` used to do.
    shared = np.random.default_rng(draw_seed)
    sample_parameters("int", shared, config=config)
    with_shared_seed, _ = apply_parameters(
        image, mask, parameters, rng=shared, pad_hu=-1000.0, config=config
    )

    assert not np.array_equal(with_derived_seed, with_shared_seed), (
        "the derived apply seed produced the same array as the shared generator; this test "
        "cannot detect the bug it exists for"
    )

    # And the derived seed is what makes a replay deterministic: twice is the same array.
    repeated, _ = apply_parameters(
        image, mask, parameters, rng=np.random.default_rng(apply_seed), pad_hu=-1000.0,
        config=config,
    )
    assert np.array_equal(with_derived_seed, repeated)


def test_a_recipe_never_writes_a_copy_of_the_source(config) -> None:
    """A draw where every coin came up "no" would write the source back as an augmented sample.

    The recipes have independent probabilities below 1, so silence is reachable; `mix` fires at
    least one transform by construction, and `int` used to produce a bit-identical sample about
    once in twenty nodules, which is what this line pins.
    """
    from lungscope.augment.online import sample_parameters

    for recipe in ("geo", "int", "acq", "mix"):
        silent = 0
        for seed in range(60):
            parameters = sample_parameters(
                recipe,
                np.random.default_rng(seed),
                config=config,
            )
            geometric = parameters["geometric"] or {}
            intensity = parameters["intensity"] or {}
            acquisition = parameters["acquisition"] or {}
            fired = (
                bool(geometric.get("flip_axes"))
                or any(geometric.get(key) for key in ("rotation", "zoom", "translation", "elastic"))
                or any(intensity.get(key) for key in ("noise", "blur", "contrast", "hu_shift"))
                or bool(acquisition.get("thick_slice") or acquisition.get("kernel"))
            )
            if not fired:
                silent += 1
        assert silent == 0, (
            f"{recipe} drew an empty set of transforms {silent} times in 60; those samples "
            "would be copies of the source image"
        )

    # `none` is the baseline and must keep its empty draw rather than being redrawn forever.
    empty = sample_parameters("none", np.random.default_rng(0), config=config)
    assert empty["geometric"] is None and empty["intensity"] is None


def test_int_and_acq_samples_keep_the_mean_hu(augmented_set, config) -> None:
    """Gate 7: `int` and `acq` keep the mean HU inside the mask within 30 HU of the source."""
    from lungscope.augment.offline import generate_augmented_set, load_augmented
    from lungscope.augment.online import mean_inside
    from lungscope.preprocess.pipeline import load_nodule_cache

    frame = generate_augmented_set("acq", 1, limit=N_AUGMENTED, verbose=False, config=config)
    combined = [augmented_set, frame]

    for subset in combined:
        recipe = str(subset.iloc[0]["recipe"])
        worst = 0.0
        for row in subset.itertuples():
            payload = load_nodule_cache(str(row.nodule_uid))
            source = mean_inside(
                np.asarray(payload["image"], dtype=np.float32),
                np.asarray(payload["mask"]),
            )
            roi, mask, _ = load_augmented(Path(row.sample_dir))
            got = mean_inside(np.asarray(roi.array, dtype=np.float32), mask)

            delta = abs(got - source)
            worst = max(worst, delta)
            assert delta <= HU_BUDGET, (
                f"{recipe} {row.sample_uid}: mean HU {got:.1f} against source {source:.1f}, "
                f"a {delta:.1f} HU move over the {HU_BUDGET:.0f} HU budget"
            )
        print(f"{recipe}: worst mean-HU move {worst:.2f} HU over {len(subset)} samples")


def test_a_geometric_only_sample_keeps_the_source_intensities(config) -> None:
    """`geo` changes where the lesion is, never how bright it is: no re-anchoring needed."""
    from lungscope.augment.offline import augment_nodule, load_augmented, training_nodules
    from lungscope.augment.online import mean_inside
    from lungscope.preprocess.pipeline import load_nodule_cache

    table = training_nodules(config)
    if not len(table):
        pytest.skip("no training patients in the nodule table")

    nodule_uid = str(table.iloc[0].nodule_uid)
    payload = load_nodule_cache(nodule_uid)
    directory = augment_nodule(nodule_uid, "geo", 0, config.seed, payload=payload,
                               overwrite=True, config=config)
    roi, mask, _ = load_augmented(directory)
    source = mean_inside(np.asarray(payload["image"], dtype=np.float32), np.asarray(payload["mask"]))
    got = mean_inside(np.asarray(roi.array, dtype=np.float32), mask)
    # An affine resamples the boundary, so a few HU of drift is expected; a darkening is not.
    assert abs(got - source) <= HU_BUDGET, (
        f"a geometric-only sample moved the mean HU by {got - source:+.1f}"
    )


def test_every_indexed_patient_is_a_training_patient(augmented_set, config) -> None:
    """Gate 5: every patient in every `index.parquet` is in the training split."""
    from lungscope.data.splits import load_split

    training = set(load_split("train")["patient_id"].astype(str))
    validation = set(load_split("val")["patient_id"].astype(str))
    # Test is not read here on purpose: step 13 owns that read, and `load_split` refuses it.

    index_files = sorted(config.augmented_dir().glob(f"*/{config.output('index_name')}"))
    assert index_files, f"no index.parquet under {config.augmented_dir()}"

    checked = 0
    for path in index_files:
        import pandas as pd

        frame = pd.read_parquet(path)
        if not len(frame):
            continue
        patients = set(frame["patient_id"].astype(str))
        outsiders = patients - training
        assert not outsiders, f"{path.parent.name}: {sorted(outsiders)[:5]} are not training patients"
        assert not (patients & validation), (
            f"{path.parent.name}: validation patients leaked into the augmented set"
        )
        assert set(frame["split"]) == {"train"}, (
            f"{path.parent.name}: rows are labelled {sorted(set(frame['split']))}"
        )
        checked += len(frame)

    assert checked >= N_AUGMENTED, f"only {checked} rows were checked"


def test_the_generator_refuses_the_recipe_that_writes_nothing(config) -> None:
    """`none` is the no-augmentation baseline and must not silently write an empty set."""
    from lungscope.augment.offline import generate_augmented_set

    with pytest.raises(ValueError):
        generate_augmented_set("none", 1, limit=1, verbose=False, config=config)


def test_the_training_filter_returns_no_validation_patient(config) -> None:
    """The filter `generate_augmented_set` uses, checked on its own."""
    from lungscope.augment.offline import training_nodules
    from lungscope.data.splits import load_split

    table = training_nodules(config)
    if not len(table):
        pytest.skip("data/nodules.parquet holds no training patients")

    training = set(load_split("train")["patient_id"].astype(str))
    validation = set(load_split("val")["patient_id"].astype(str))
    patients = set(table["patient_id"].astype(str))
    assert patients <= training, f"{sorted(patients - training)[:5]} are not training patients"
    assert not (patients & validation)


# ============================================================ gate: the zoom line


def test_a_zoom_sample_grows_the_measured_diameter_by_ten_percent(config) -> None:
    """Gate 4: a sample made with zoom 1.1 measures 1.05x-1.15x the source diameter.

    The measurement comes from `lungscope.measure.geometry.measure_nodule`, which step 07 owns.
    Reimplementing it here would test a second implementation against itself, so if it is
    absent the test skips with that reason; when step 07 lands it runs unmodified.
    """
    try:
        from lungscope.measure.geometry import measure_nodule
    except ImportError:
        pytest.skip(
            "lungscope.measure.geometry.measure_nodule is not present yet (step 07 owns it); "
            "the zoom line needs the real measurement engine rather than a second one here"
        )

    from lungscope.augment.offline import (
        augment_nodule,
        augmented_geometry,
        load_augmented,
        training_nodules,
    )
    from lungscope.preprocess.pipeline import load_nodule_cache

    table = training_nodules(config)
    if not len(table):
        pytest.skip("no training patients in the nodule table")

    # This test writes its own crops rather than relying on another test's fixture: it is the
    # only test that needs a cache for the *first* training rows, and a dependency on ordering
    # would make it pass or fail depending on which test ran before it.
    _write_synthetic_caches(table.head(N_AUGMENTED), config)

    parameters = {
        "recipe": "geo",
        "geometric": {
            "flip_axes": [],
            "rotation": None,
            "zoom": {"factor": 1.1},
            "translation": None,
            "elastic": None,
        },
        "intensity": None,
        "acquisition": None,
    }

    checked = 0
    ratios: list[float] = []
    for row in table.itertuples():
        nodule_uid = str(row.nodule_uid)
        payload = load_nodule_cache(nodule_uid)
        source_mask = np.asarray(payload["mask"])
        # Below this size the warp cannot move the boundary at all, so the gate would be
        # measuring voxelisation rather than the zoom (see ZOOM_RESOLVABLE_VOXELS for the
        # measurements). Skipping those nodules is what makes this test about the zoom.
        if int(source_mask.sum()) < ZOOM_RESOLVABLE_VOXELS:
            continue
        geometry = augmented_geometry(payload)
        before = measure_nodule(source_mask, geometry)
        if before is None:
            continue

        directory = augment_nodule(
            nodule_uid, "geo", 0, config.seed, payload=payload, parameters=parameters,
            overwrite=True, config=config,
        )
        roi, mask, _ = load_augmented(directory)
        after = measure_nodule(mask, roi)
        if after is None:
            continue

        ratio = float(after["diameter_mean_mm"]) / float(before["diameter_mean_mm"])
        assert ZOOM_LOW <= ratio <= ZOOM_HIGH, (
            f"{nodule_uid}: a 1.1 zoom measured {ratio:.3f}x "
            f"({before['diameter_mean_mm']:.2f} -> {after['diameter_mean_mm']:.2f} mm)"
        )
        ratios.append(ratio)
        checked += 1
        if checked >= 5:
            break

    assert checked, (
        "no nodule was large enough to run the zoom check: every mask in the first "
        f"{N_AUGMENTED} training rows is under {ZOOM_RESOLVABLE_VOXELS} voxels, the size below "
        "which a linear warp cannot move the boundary at all"
    )
    print(
        f"zoom 1.1 through measure_nodule: {checked} nodules, mean {np.mean(ratios):.3f}x "
        f"({min(ratios):.3f}..{max(ratios):.3f})"
    )


def test_the_zoom_gate_only_uses_masks_that_can_resolve_it(config) -> None:
    """The cutoff the zoom line relies on, measured on this project's own warp.

    Gate 4 asks for 1.05x-1.15x from a 1.1 zoom. Below a few hundred voxels a linear
    interpolation reproduces the source mask exactly -- the boundary never leaves its voxels --
    so the measured diameter does not move and the gate would fail for a reason that has
    nothing to do with the augmentation. This pins the cutoff with a measurement rather than
    trusting the number in the comment, and it fails loudly if a future warp change moves it.
    """
    from lungscope.augment.online import apply_parameters

    parameters = {
        "recipe": "geo",
        "geometric": {"flip_axes": [], "rotation": None, "zoom": {"factor": 1.1},
                      "translation": None, "elastic": None},
        "intensity": None,
        "acquisition": None,
    }

    size = config.size_vox
    centre = (size - 1) / 2.0
    zz, yy, xx = np.indices((size, size, size), dtype=np.float64)

    def _sphere(radius):
        return (
            np.sqrt((zz - centre) ** 2 + (yy - centre) ** 2 + (xx - centre) ** 2) <= radius
        )

    def _diameter(count):
        return 2.0 * (3.0 * float(count) / (4.0 * np.pi)) ** (1.0 / 3.0)

    def _ratio(radius):
        mask = _sphere(radius).astype(np.uint8)
        image = np.where(mask > 0, 40.0, -850.0).astype(np.float32)
        _, warped = apply_parameters(
            image, mask, parameters, rng=np.random.default_rng(0), pad_hu=config.pad_hu,
            config=config,
        )
        return _diameter(int(warped.sum())) / _diameter(int(mask.sum()))

    # Just under the cutoff the zoom is invisible; just over it, it clears the gate's floor.
    below = _ratio(4.0)  # 280 voxels
    above = _ratio(4.5)  # 360 voxels
    assert below < ZOOM_LOW, (
        f"a {int(_sphere(4.0).sum())}-voxel sphere already measured {below:.4f}x, so the cutoff "
        f"{ZOOM_RESOLVABLE_VOXELS} is too conservative"
    )
    assert ZOOM_LOW <= above <= ZOOM_HIGH, (
        f"a {int(_sphere(4.5).sum())}-voxel sphere measured {above:.4f}x, outside "
        f"{ZOOM_LOW}..{ZOOM_HIGH}; the warp or the cutoff changed"
    )
    print(f"zoom cutoff: 280 vox -> {below:.4f}x, 360 vox -> {above:.4f}x")
