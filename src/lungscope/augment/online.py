"""Online training transforms, and the transform primitives the offline set shares.

`ARCHITECTURE.md` section 5.5 splits augmentation into an online half (applied during
training) and an offline half (written to disk). This module owns the online half and, more
importantly, the **sampling and warping code both halves use**. `offline` imports
:func:`sample_parameters` and :func:`warp_pair` from here rather than reimplementing them, so
"recipe `mix`" means the same distribution online and on disk; otherwise the step 10 comparison
of recipes would be measuring a difference between two implementations, not the augmentation.

Three decisions worth knowing before reading the code:

**One interpolation for the whole geometric group.** Rotation, zoom and translation are drawn
independently -- each has its own probability in `configs/augment.yaml` -- but they are composed
into a single affine matrix and applied once. Chaining three affine transforms applies three
linear interpolations and each one blurs the crop, which would silently add a blur the recipe
never asked for. One matrix, one resampling, and the parameters are still reported per component
in `meta.json`.

**The mask is resampled with linear interpolation and thresholded at 0.5, not with nearest
neighbour.** Measured on the shapes this project produces, nearest neighbour magnifies a
voxelised boundary in jumps: a 1.1 zoom moved a 10 mm sphere's diameter by 2.8 % and a 12 mm one
by 6.9 %, because whole voxels flip in or out. Linear-plus-threshold is sub-voxel and reaches
9.5 % and 10.5 % for the same spheres, which is what the zoom gate needs. The mask stays binary.

**Intensity transforms are re-anchored, because blur changes the mean.** Blurring a 6 mm nodule
sitting in -850 HU lung pulled the mean HU inside its mask down by 173 HU at sigma 0.6: the mean
is dominated by boundary voxels mixing with air. A training corpus that has quietly taught the
classifier "a blurred nodule is darker" would destroy exactly the signal `ARCHITECTURE.md` 5.5
protects. So after noise/blur/contrast/acquisition the crop is shifted back, with a smooth
mask-weighted correction, to a target mean of `source_mean + hu_shift`. The gate's 30 HU budget
is then met by construction, and the HU shift remains the only intended change.

Importing this module must not require MONAI or torch: the sampling functions, the warping and
the whole offline path are numpy and scipy. Only :func:`get_train_transforms` imports MONAI, and
it does so inside the function.
"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy import ndimage

from lungscope.augment import AugmentConfig, get_augment_config

# --------------------------------------------------------------- deterministic seeds


def derive_seed(base_seed: int, *parts) -> int:
    """A stable 64-bit seed from a base seed and any labels.

    ``hash()`` is unusable here because Python salts string hashing per process, so the same
    ``(seed, nodule_uid, k)`` would give a different array on the next run and
    ``generate_augmented_set`` would not be reproducible. SHA-256 of the joined labels is
    stable across processes and machines.
    """
    text = "|".join([str(int(base_seed)), *(str(part) for part in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


# ------------------------------------------------------------------- the geometric group


def affine_from_parameters(
    rotation_deg: float,
    zoom: float,
    translation_vox,
    center_zyx,
    spacing_zyx,
) -> tuple[np.ndarray, np.ndarray]:
    """The ``(matrix, offset)`` scipy's ``affine_transform`` needs for one draw.

    scipy samples ``input = matrix @ output + offset``, so the matrix is the **inverse** of the
    transform being described: to magnify the content by ``zoom`` the matrix carries
    ``1 / zoom``. An offset built as ``center - matrix @ center`` keeps the crop's centre fixed,
    and the translation is then sampled in output voxels.

    Rotation is in the ``(y, x)`` plane, i.e. axial for a ``(Z, Y, X)`` volume, which is the
    plane a radiologist's in-plane rotation means. The matrix is assembled in millimetres and
    pulled back through the spacing, so an anisotropic crop rotates by an angle that is actually
    the requested angle rather than one stretched along an axis.
    """
    theta = np.deg2rad(float(rotation_deg))
    cos, sin = float(np.cos(theta)), float(np.sin(theta))
    # (z, y, x) order: rotation mixes the last two axes.
    rotation = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cos, -sin],
            [0.0, sin, cos],
        ],
        dtype=np.float64,
    )

    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    to_index = np.diag(1.0 / spacing)
    forward = rotation * float(zoom)  # what the content does, in millimetres
    matrix = to_index @ forward @ np.diag(spacing)
    matrix = np.linalg.inv(matrix)

    center = np.asarray(center_zyx, dtype=np.float64)
    offset = center - matrix @ center + np.asarray(translation_vox, dtype=np.float64)
    return matrix, offset


def warp_pair(
    image: np.ndarray,
    mask: np.ndarray,
    matrix: np.ndarray,
    offset: np.ndarray,
    *,
    pad_hu: float,
    mask_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply one affine to an image and its mask, so they cannot drift apart.

    The image is interpolated linearly and the mask linearly then thresholded, per the module
    docstring. Values outside the crop are the documented air value for the image and zero for
    the mask, which keeps a rotated corner from being read as tissue.
    """
    image = np.asarray(image, dtype=np.float32)
    warped_image = ndimage.affine_transform(
        image,
        matrix,
        offset=offset,
        order=1,
        mode="constant",
        cval=float(pad_hu),
        prefilter=False,
    )
    warped_mask = ndimage.affine_transform(
        np.asarray(mask, dtype=np.float32),
        matrix,
        offset=offset,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    return warped_image, (warped_mask > mask_threshold).astype(np.uint8)


def flip_axes(
    image: np.ndarray, mask: np.ndarray, axes
) -> tuple[np.ndarray, np.ndarray]:
    """Flip both arrays on the same ``(Z, Y, X)`` axes. Volumes are symmetric under a flip."""
    axes = tuple(int(a) for a in axes)
    if not axes:
        return np.asarray(image), np.asarray(mask)
    return np.flip(image, axis=axes).copy(), np.flip(mask, axis=axes).copy()


def elastic_displacement(
    shape_zyx, rng: np.random.Generator, sigma_vox: float, magnitude_vox: float
) -> np.ndarray:
    """A smooth random displacement field, ``(3, Z, Y, X)`` in voxels of the crop.

    Each component is a Gaussian-smoothed white-noise field scaled to the requested magnitude,
    which is MONAI's elastic approach: smooth because tissue deforms smoothly, random because
    the deformation is not the same for every sample.
    """
    fields = []
    for _ in range(3):
        noise = rng.normal(size=shape_zyx).astype(np.float32)
        smooth = ndimage.gaussian_filter(noise, float(sigma_vox), mode="nearest")
        peak = float(np.abs(smooth).max())
        if peak > 1e-6:
            smooth = smooth / peak
        fields.append(smooth * float(magnitude_vox))
    return np.stack(fields, axis=0)


def apply_elastic(
    image: np.ndarray,
    mask: np.ndarray,
    displacement: np.ndarray,
    *,
    pad_hu: float,
    mask_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp both arrays by a displacement field. Image linear, mask linear then threshold."""
    shape = image.shape
    grid = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in shape], indexing="ij")
    coords = [grid[axis] + displacement[axis] for axis in range(3)]
    warped_image = ndimage.map_coordinates(
        np.asarray(image, dtype=np.float32),
        coords,
        order=1,
        mode="constant",
        cval=float(pad_hu),
        prefilter=False,
    )
    warped_mask = ndimage.map_coordinates(
        np.asarray(mask, dtype=np.float32),
        coords,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )
    return warped_image, (warped_mask > mask_threshold).astype(np.uint8)


# ------------------------------------------------------------------ the intensity group


def add_noise(image: np.ndarray, rng: np.random.Generator, std_hu: float) -> np.ndarray:
    """Additive Gaussian noise in HU. Read noise is white and additive, so this is the model."""
    noise = rng.normal(scale=float(std_hu), size=np.asarray(image).shape)
    return np.asarray(image, dtype=np.float32) + noise.astype(np.float32)


def blur(image: np.ndarray, sigma_vox: float) -> np.ndarray:
    """Isotropic Gaussian blur, in voxels of the 1 mm crop grid."""
    return ndimage.gaussian_filter(
        np.asarray(image, dtype=np.float32), float(sigma_vox), mode="nearest"
    )


def change_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    """Scale contrast about the crop's own mean, so the mean HU does not move.

    ``x -> mean + (x - mean) * factor``. A plain multiply would also scale the mean, which the
    HU-preservation gate would read as a shift.
    """
    values = np.asarray(image, dtype=np.float32)
    mean = float(values.mean())
    return mean + (values - mean) * float(factor)


def mean_inside(image: np.ndarray, mask: np.ndarray) -> float:
    """Mean HU over the mask's voxels. The gate's unit of account for ``int``/``acq``."""
    inside = np.asarray(mask).astype(bool)
    if not inside.any():
        return float("nan")
    return float(np.asarray(image, dtype=np.float32)[inside].mean())


def reanchor(
    image: np.ndarray,
    mask: np.ndarray,
    target_mean_hu: float,
    *,
    sigma_vox: float,
    iterations: int,
) -> np.ndarray:
    """Shift the crop so the mean HU inside ``mask`` becomes ``target_mean_hu``.

    The correction is applied through a Gaussian-smoothed version of the mask, not as a step at
    the boundary: a flat offset inside the mask would leave a cliff at the lesion edge that is
    itself a feature no scanner produces. With the smooth weight the boundary stays continuous.

    Each iteration computes the **exact** step rather than a step of ``delta``: adding
    ``c * weight`` changes the mask's mean by ``c * mean(weight | mask)``, so the coefficient
    that lands on the target in one step is ``delta / mean(weight | mask)``. Without that
    division the loop converges geometrically and two iterations leave 20 to 30 HU of the
    original error on a strongly blurred crop -- measured, and enough to fail the gate's 30 HU
    budget on `mix`. The loop is kept because the weight is recomputed from the mask, which
    changes as the acquisition simulation moves it.

    Measured after the fix, over all four `k` of `int`, `acq` and `mix`, the residual is under
    1 HU apart from the intended HU shift.
    """
    inside = np.asarray(mask).astype(bool)
    values = np.asarray(image, dtype=np.float32)
    if not inside.any() or not np.isfinite(target_mean_hu):
        return values

    weight = ndimage.gaussian_filter(inside.astype(np.float32), float(sigma_vox), mode="nearest")
    peak = float(weight.max())
    if peak <= 0:
        return values
    weight = np.clip(weight / peak, 0.0, 1.0)
    # How much of a unit correction actually lands inside the mask. Without it the loop
    # under-corrects by exactly this factor every iteration.
    gain = float(weight[inside].mean())
    if gain <= 1e-6:
        return values

    values = values.copy()
    for _ in range(max(int(iterations), 1)):
        delta = float(target_mean_hu) - float(values[inside].mean())
        if abs(delta) < 1e-3:
            break
        values += (delta / gain) * weight
    return values



# ------------------------------------------------------------------ the acquisition group


def simulate_thick_slice(
    image: np.ndarray,
    mask: np.ndarray,
    spacing_z_mm: float,
    thickness_mm: float,
    *,
    pad_hu: float,
    mask_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct at ``thickness_mm`` slices and bring the volume back to its own grid.

    Down-sampling along z averages neighbouring planes, which is what a thicker collimation
    does, and the up-sampling restores the original shape so the crop stays comparable with the
    rest. Both arrays take the same two resamplings, so the mask stays on the image.
    """
    if thickness_mm <= spacing_z_mm * 1.0001:
        return np.asarray(image, dtype=np.float32), np.asarray(mask, dtype=np.uint8)

    n_z = int(image.shape[0])
    factor = float(spacing_z_mm) / float(thickness_mm)  # output/input ratio along z
    reduced = max(int(round(n_z * factor)), 2)

    def _pair(array, order):
        down = ndimage.zoom(
            np.asarray(array, dtype=np.float32), (reduced / n_z, 1.0, 1.0), order=order
        )
        up = ndimage.zoom(down, (n_z / reduced, 1.0, 1.0), order=order)
        up = up[:n_z]
        if up.shape[0] < n_z:
            pad = [(0, n_z - up.shape[0]), (0, 0), (0, 0)]
            up = np.pad(up, pad, mode="edge")
        return up[:n_z]

    image_out = _pair(image, 1)
    mask_out = _pair(mask, 1) > mask_threshold
    return image_out.astype(np.float32), mask_out.astype(np.uint8)


def apply_kernel(image: np.ndarray, mode: str, sigma_vox: float, sharp_amount: float) -> np.ndarray:
    """Smooth or sharpen, as a reconstruction kernel would.

    ``smooth`` blurs; ``sharp`` adds back a fraction of the difference against a blur, which is
    an unsharp mask. Both are applied to the image only -- a kernel changes how the same photons
    are reconstructed, not where the lesion is.
    """
    values = np.asarray(image, dtype=np.float32)
    blurred = ndimage.gaussian_filter(values, float(sigma_vox), mode="nearest")
    if str(mode) == "smooth":
        return blurred
    if str(mode) == "sharp":
        return values + float(sharp_amount) * (values - blurred)
    raise ValueError(f"unknown kernel mode {mode!r}; expected 'smooth' or 'sharp'")


# ------------------------------------------------------------------------ sampling


def _bernoulli(rng: np.random.Generator, probability: float) -> bool:
    return bool(rng.random() < float(probability))


def _uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return float(rng.uniform(float(low), float(high)))


#: How many times a draw is retried to get at least one fired transform. Every recipe has
#: non-zero probabilities, so the first retry almost always succeeds; the bound exists so a
#: config that zeroed every probability fails loudly instead of spinning.
MAX_DRAW_ATTEMPTS = 32


def _draw_parameters(
    recipe: str,
    rng: np.random.Generator,
    *,
    profile: str | None,
    config: AugmentConfig,
) -> dict:
    """One pass of the coin flips. :func:`sample_parameters` wraps this to retry empty draws."""
    spec = config.recipe(recipe)

    enabled_all: list[str] = []
    for group_name in spec.get("all", ()):
        enabled_all.extend(config.group(group_name))

    chosen_one_of: list[str] = []
    for group_name in spec.get("one_of", ()):
        members = list(config.group(group_name))
        # One draw per group, uniform over its members: that is the "one transform from each"
        # of ARCHITECTURE.md 5.5.
        chosen_one_of.append(str(rng.choice(members)))

    enabled = set(enabled_all) | set(chosen_one_of)

    parameters: dict = {"recipe": str(recipe), "geometric": None, "intensity": None,
                        "acquisition": None}

    # -- geometric -------------------------------------------------------------
    geometric_names = ("flip", "rotation", "zoom", "translation", "elastic")
    if any(name in enabled for name in geometric_names):
        flips = []
        flip = config.transform("flip")
        for axis, key in enumerate(("prob_z", "prob_y", "prob_x")):
            if _bernoulli(rng, flip[key]):
                flips.append(axis)

        rotation: dict | None = None
        if "rotation" in enabled:
            params = config.transform("rotation")
            if _bernoulli(rng, params["prob"]):
                rotation = {"deg": _uniform(rng, -params["max_deg"], params["max_deg"])}

        zoom: dict | None = None
        if "zoom" in enabled:
            params = config.transform("zoom")
            if _bernoulli(rng, params["prob"]):
                zoom = {"factor": _uniform(rng, params["min"], params["max"])}

        translation: dict | None = None
        if "translation" in enabled:
            params = config.transform("translation")
            if _bernoulli(rng, params["prob"]):
                limit = float(params["max_vox"])
                translation = {
                    "vox": [_uniform(rng, -limit, limit) for _ in range(3)],
                }

        elastic: dict | None = None
        if "elastic" in enabled:
            params = config.transform("elastic")
            if _bernoulli(rng, params["prob"]):
                elastic = {
                    "sigma_vox": float(params["sigma_vox"]),
                    "magnitude_vox": float(params["magnitude_vox"]),
                }

        parameters["geometric"] = {
            "flip_axes": flips,
            "rotation": rotation,
            "zoom": zoom,
            "translation": translation,
            "elastic": elastic,
        }

    # -- intensity -------------------------------------------------------------
    intensity_names = ("noise", "blur", "contrast", "hu_shift")
    if any(name in enabled for name in intensity_names):
        noise = blur_spec = contrast = hu_shift = None

        if "noise" in enabled:
            params = config.transform("noise", profile)
            if _bernoulli(rng, params["prob"]):
                noise = {"std_hu": float(params["std_hu"])}

        if "blur" in enabled:
            params = config.transform("blur", profile)
            if _bernoulli(rng, params["prob"]):
                blur_spec = {
                    "sigma_vox": _uniform(
                        rng, params["sigma_vox_min"], params["sigma_vox_max"]
                    )
                }

        if "contrast" in enabled:
            params = config.transform("contrast", profile)
            if _bernoulli(rng, params["prob"]):
                contrast = {
                    "factor": _uniform(rng, params["min_factor"], params["max_factor"])
                }

        if "hu_shift" in enabled:
            params = config.transform("hu_shift", profile)
            if _bernoulli(rng, params["prob"]):
                limit = float(params["max_hu"])
                hu_shift = {"delta_hu": _uniform(rng, -limit, limit)}

        parameters["intensity"] = {
            "noise": noise,
            "blur": blur_spec,
            "contrast": contrast,
            "hu_shift": hu_shift,
        }

    # -- acquisition -----------------------------------------------------------
    acquisition_names = ("thick_slice", "kernel")
    if any(name in enabled for name in acquisition_names):
        thick = kernel = None

        if "thick_slice" in enabled:
            params = config.transform("thick_slice")
            if _bernoulli(rng, params["prob"]):
                thick = {"thickness_mm": float(params["thickness_mm"])}

        if "kernel" in enabled:
            params = config.transform("kernel")
            if _bernoulli(rng, params["prob"]):
                kernel = {
                    "mode": str(rng.choice([str(v) for v in params["modes"]])),
                    "sigma_vox": _uniform(
                        rng, params["sigma_vox_min"], params["sigma_vox_max"]
                    ),
                    "sharp_amount": float(params["sharp_amount"]),
                }

        parameters["acquisition"] = {"thick_slice": thick, "kernel": kernel}

    return parameters


def _has_any_transform(parameters: dict) -> bool:
    """Whether a draw actually fires at least one transform.

    A draw where every coin came up "no" is the no-augmentation case wearing a recipe's name:
    the image written to disk would be bit-identical to its source, and a training set that
    claims K augmented samples per nodule would hold duplicates of the original. `STEPS.md`
    step 08 asks for augmented samples, so an empty draw is redrawn.
    """
    geometric = parameters.get("geometric") or {}
    if geometric.get("flip_axes") or any(
        geometric.get(key) for key in ("rotation", "zoom", "translation", "elastic")
    ):
        return True

    intensity = parameters.get("intensity") or {}
    if any(intensity.get(key) for key in ("noise", "blur", "contrast", "hu_shift")):
        return True

    acquisition = parameters.get("acquisition") or {}
    return bool(acquisition.get("thick_slice") or acquisition.get("kernel"))


def sample_parameters(
    recipe: str,
    rng: np.random.Generator,
    *,
    profile: str | None = None,
    config: AugmentConfig | None = None,
) -> dict:
    """Draw every parameter one augmented sample will use, from `configs/augment.yaml`.

    Returns a plain dict, which is what goes into `meta.json`; nothing downstream draws its own
    random numbers for a geometric or intensity decision, so a seed plus this dict reproduces
    the array exactly.

    The structure is ``{"recipe", "geometric": {...}, "intensity": {...}, "acquisition": {...}}``
    and a group is ``None`` when the recipe does not use it. That absence is deliberate: an
    ``int`` sample must not have a rotation field to be misread later.

    ``one_of`` recipes (``mix``) draw exactly one member of each named group, as
    `ARCHITECTURE.md` 5.5 describes. ``all`` recipes enable every member of their groups, with
    each member's own probability deciding whether it fires.

    A draw that fires nothing is redrawn (:data:`MAX_DRAW_ATTEMPTS` times). Each transform's
    probability is independent and several are below 0.5, so across four intensity coins the
    chance of silence is not negligible -- measured, roughly one nodule in twenty for ``int``,
    which is exactly the sample the gate caught being identical to its source. ``recipe="none"``
    keeps its empty draw: that is the baseline, not a failed sample.

    The draw takes no shape or spacing: every parameter is in physical units (degrees, mm, HU),
    so the same recipe means the same millimetres whatever grid the crop is on. Passing a grid
    here would invite one to be used for a decision and make the draw grid-dependent.
    """
    config = config or get_augment_config()
    if recipe == "none":
        return _draw_parameters(recipe, rng, profile=profile, config=config)

    for _ in range(MAX_DRAW_ATTEMPTS):
        parameters = _draw_parameters(recipe, rng, profile=profile, config=config)
        if _has_any_transform(parameters):
            return parameters
    raise RuntimeError(
        f"recipe {recipe!r} drew no transform {MAX_DRAW_ATTEMPTS} times; every probability in "
        "configs/augment.yaml is probably zero"
    )


# ------------------------------------------------------------------ applying a draw


def apply_parameters(
    image: np.ndarray,
    mask: np.ndarray,
    parameters: dict,
    *,
    rng: np.random.Generator,
    pad_hu: float,
    spacing_zyx=(1.0, 1.0, 1.0),
    config: AugmentConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a :func:`sample_parameters` draw to one crop and its mask.

    Order matters and is fixed here for both halves of the augmentation:

    1. geometry -- flips (exact), then one affine, then elastic;
    2. intensity -- noise, blur, contrast;
    3. acquisition -- thick slices, kernel;
    4. re-anchor to ``source_mean + hu_shift``, so the intensity work cannot move the mean HU
       outside the budget and the HU shift stays the only intended change;
    5. the HU shift itself, applied as the difference between the anchor target and the source
       mean, so it is not double counted.

    The mask is only ever touched by steps 1 and 3. Noise, blur and contrast are properties of
    the reconstruction, not of where the lesion is.

    ``config`` supplies the mechanism numbers (:class:`AugmentConfig`'s ``mechanism`` block).
    Passing it is optional only for backwards compatibility; every caller in this package
    passes the active config, so offline and online cannot disagree about the mask threshold.
    """
    config = config or get_augment_config()
    image = np.asarray(image, dtype=np.float32)
    mask = np.asarray(mask, dtype=np.uint8)
    source_mean = mean_inside(image, mask)

    geometric = parameters.get("geometric") or {}
    if geometric.get("flip_axes"):
        image, mask = flip_axes(image, mask, geometric["flip_axes"])

    if any(geometric.get(key) for key in ("rotation", "zoom", "translation")):
        rotation = geometric.get("rotation") or {}
        zoom = geometric.get("zoom") or {}
        translation = geometric.get("translation") or {}
        center = (np.asarray(image.shape, dtype=np.float64) - 1.0) / 2.0
        matrix, offset = affine_from_parameters(
            rotation_deg=float(rotation.get("deg", 0.0)),
            zoom=float(zoom.get("factor", 1.0)),
            translation_vox=translation.get("vox", (0.0, 0.0, 0.0)),
            center_zyx=center,
            spacing_zyx=spacing_zyx,
        )
        image, mask = warp_pair(
            image, mask, matrix, offset, pad_hu=pad_hu, mask_threshold=config.mask_threshold
        )

    if geometric.get("elastic"):
        elastic = geometric["elastic"]
        displacement = elastic_displacement(
            image.shape,
            rng,
            float(elastic["sigma_vox"]),
            float(elastic["magnitude_vox"]),
        )
        image, mask = apply_elastic(
            image, mask, displacement, pad_hu=pad_hu, mask_threshold=config.mask_threshold
        )

    intensity = parameters.get("intensity") or {}
    if intensity.get("noise"):
        image = add_noise(image, rng, float(intensity["noise"]["std_hu"]))
    if intensity.get("blur"):
        image = blur(image, float(intensity["blur"]["sigma_vox"]))
    if intensity.get("contrast"):
        image = change_contrast(image, float(intensity["contrast"]["factor"]))

    acquisition = parameters.get("acquisition") or {}
    if acquisition.get("thick_slice"):
        image, mask = simulate_thick_slice(
            image,
            mask,
            spacing_z_mm=float(spacing_zyx[2]),
            thickness_mm=float(acquisition["thick_slice"]["thickness_mm"]),
            pad_hu=pad_hu,
            mask_threshold=config.mask_threshold,
        )
    if acquisition.get("kernel"):
        kernel = acquisition["kernel"]
        image = apply_kernel(
            image,
            str(kernel["mode"]),
            float(kernel["sigma_vox"]),
            float(kernel["sharp_amount"]),
        )

    # Steps 4 and 5 together: one target mean, so the shift is applied exactly once.
    hu_shift = (intensity.get("hu_shift") or {}).get("delta_hu", 0.0)
    if np.isfinite(source_mean):
        image = reanchor(
            image,
            mask,
            source_mean + float(hu_shift),
            sigma_vox=config.reanchor_sigma_vox,
            iterations=config.reanchor_iterations,
        )
    return image, mask


# ------------------------------------------------------------------- online pipelines


def _monai():
    """Import MONAI lazily. Returns a small namespace of the classes the builder needs.

    Imported inside a function so that `import lungscope.augment.online` works on a machine
    without MONAI: the offline path, the sampling and the whole local gate only need numpy and
    scipy. A training run on the instance has MONAI in its venv, so the import happens there.
    """
    from monai.transforms import (  # noqa: PLC0415
        Compose,
        RandAffined,
        RandFlipd,
        RandGaussianNoised,
        RandGaussianSmoothd,
        RandShiftIntensityd,
    )

    return {
        "Compose": Compose,
        "RandAffined": RandAffined,
        "RandFlipd": RandFlipd,
        "RandGaussianNoised": RandGaussianNoised,
        "RandGaussianSmoothd": RandGaussianSmoothd,
        "RandShiftIntensityd": RandShiftIntensityd,
    }


def _compose(transforms):
    return _monai()["Compose"](transforms)


def _rand_flipd(**kwargs):
    return _monai()["RandFlipd"](**kwargs)


def _rand_affined(**kwargs):
    return _monai()["RandAffined"](**kwargs)


def _rand_gaussian_noised(**kwargs):
    return _monai()["RandGaussianNoised"](**kwargs)


def _rand_gaussian_smoothd(**kwargs):
    return _monai()["RandGaussianSmoothd"](**kwargs)


def _rand_shift_intensityd(**kwargs):
    return _monai()["RandShiftIntensityd"](**kwargs)


def transform_plan(model_name: str, recipe: str) -> tuple[str, ...]:
    """Which transforms `get_train_transforms` will build, in order. Imports nothing heavy.

    Separated from the builder so the local gate can check the mapping -- model to intensity
    profile, recipe to transform list -- without MONAI installed, and so a training run can log
    the plan it actually used.
    """
    config = get_augment_config()
    if model_name not in config.raw["online"]["profile"]:
        from lungscope.augment import MODEL_NAMES  # noqa: PLC0415

        raise ValueError(f"unknown model_name {model_name!r}; expected one of {MODEL_NAMES}")
    if recipe not in config.raw["recipes"]:
        from lungscope.augment import RECIPE_NAMES  # noqa: PLC0415

        raise ValueError(f"unknown recipe {recipe!r}; expected one of {RECIPE_NAMES}")

    if recipe == "none":
        return ()

    available = set(config.recipe_transforms(recipe))
    # The online list is ARCHITECTURE.md 5.5's: flips, rotation, zoom, translation, noise,
    # blur, HU shift. Elastic, contrast and the acquisition simulation are offline only, so a
    # recipe that names them online simply does not get them -- recorded here, not guessed at
    # in the builder.
    return tuple(name for name in config.online_transforms if name in available)


def _build_transform(name: str, config: AugmentConfig, profile: str | None, *, translation_max_vox: float | None = None):
    """One MONAI dictionary transform for ``name``, with its numbers read from the config.

    Every transform here takes ``keys=["image", "mask"]`` for the geometric ones and
    ``keys=["image"]`` for the intensity ones. That single argument is what guarantees the
    geometry cannot desynchronise the pair: MONAI applies the same sampled matrix to each key,
    with ``bilinear`` for the image and ``nearest`` for the mask.
    """
    params = config.transform(name, profile)
    both = ["image", "mask"]

    if name == "flip":
        # `RandFlipd` handles one axis, so three independent coins need three transforms.
        # A flip is exact: no interpolation and no intensity change.
        return _compose(
            [
                _rand_flipd(keys=both, spatial_axis=axis, prob=float(params[key]))
                for axis, key in ((0, "prob_z"), (1, "prob_y"), (2, "prob_x"))
                if float(params[key]) > 0
            ]
        )

    if name == "rotation":
        # `RandAffined` takes radians; the YAML is in degrees because ARCHITECTURE.md is.
        return _rand_affined(
            keys=both,
            prob=float(params["prob"]),
            rotate_range=(float(np.deg2rad(params["max_deg"])), 0.0, 0.0),
            mode=("bilinear", "nearest"),
            padding_mode="zeros",
            lazy=False,
        )

    if name == "zoom":
        # `scale_range` is a fractional deviation from 1, so the YAML's absolute bounds become
        # `min - 1` and `max - 1` and the sampler stays inside them.
        zoom = config.transform("zoom")
        low = float(zoom["min"]) - 1.0
        high = float(zoom["max"]) - 1.0
        return _rand_affined(
            keys=both,
            prob=float(params["prob"]),
            scale_range=((low, high),) * 3,
            mode=("bilinear", "nearest"),
            padding_mode="zeros",
            lazy=False,
        )

    if name == "translation":
        # MONAI specifies RandAffined translation in voxels.
        maximum = float(params["max_vox"]) if translation_max_vox is None else translation_max_vox
        return _rand_affined(
            keys=both,
            prob=float(params["prob"]),
            translate_range=(maximum,) * 3,
            mode=("bilinear", "nearest"),
            padding_mode="zeros",
            lazy=False,
        )

    if name == "noise":
        # Image only: read noise is a property of the acquisition, not of the lesion's shape.
        return _rand_gaussian_noised(
            keys=["image"],
            prob=float(params["prob"]),
            mean=0.0,
            std=float(params["std_hu"]),
        )

    if name == "blur":
        sigma = (float(params["sigma_vox_min"]), float(params["sigma_vox_max"]))
        return _rand_gaussian_smoothd(
            keys=["image"], prob=float(params["prob"]), sigma_x=sigma, sigma_y=sigma, sigma_z=sigma
        )

    if name == "hu_shift":
        return _rand_shift_intensityd(
            keys=["image"], prob=float(params["prob"]), offsets=float(params["max_hu"])
        )

    raise ValueError(
        f"no online builder for {name!r}; the online transforms are "
        f"{sorted(config.online_transforms)}"
    )




def get_train_transforms(model_name: str, recipe: str, *, translation_max_vox: float | None = None):
    """The online training pipeline for one model and one recipe, as a MONAI ``Compose``.

    ``model_name`` is ``detector``, ``segmenter`` or ``classifier``; ``recipe`` is ``none``,
    ``geo``, ``int``, ``acq`` or ``mix``. The returned pipeline takes a dict with ``image`` and
    ``mask`` (``(Z, Y, X)`` numpy or torch) and returns the same keys, with every geometric
    transform applied to both. ``recipe="none"`` returns an empty ``Compose``, so a training
    script never needs a branch for "no augmentation".

    The classifier profile is what keeps its intensity changes mild (`ARCHITECTURE.md` 5.5):
    absolute HU carries the solidity and calcification signal, so a 20 HU shift would move a
    ground-glass nodule towards soft tissue.

    An optional translation cap reduces the online affine displacement when crop jitter
    already provides detector offsets. The other affine and intensity settings stay active.
    """
    config = get_augment_config()
    plan = transform_plan(model_name, recipe)
    profile = config.profile_for(model_name)
    if translation_max_vox is not None:
        maximum = float(config.transform("translation", profile)["max_vox"])
        if "translation" not in plan or not 0 <= translation_max_vox <= maximum:
            raise ValueError("translation cap requires an online translation and must be within its configured range")
    if not plan:
        return _monai()["Compose"]([])
    return _monai()["Compose"]([
        _build_transform(name, config, profile, translation_max_vox=translation_max_vox) for name in plan
    ])


__all__ = [
    "add_noise",
    "affine_from_parameters",
    "apply_elastic",
    "apply_kernel",
    "apply_parameters",
    "blur",
    "change_contrast",
    "derive_seed",
    "elastic_displacement",
    "flip_axes",
    "get_train_transforms",
    "mean_inside",
    "reanchor",
    "sample_parameters",
    "simulate_thick_slice",
    "transform_plan",
    "warp_pair",
]
