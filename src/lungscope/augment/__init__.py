"""Augmentation: online training transforms and the on-disk augmented set.

`ARCHITECTURE.md` section 5.5 defines both halves and `STEPS.md` step 08 wires them up:

* :mod:`lungscope.augment.online` -- MONAI ``Compose`` pipelines used during training, built
  from `configs/augment.yaml`, with geometric transforms that act on image and mask together;
* :mod:`lungscope.augment.offline` -- K transformed nodule crops per training nodule, each
  written as a compressed MetaImage plus its own LIDC-style ``annotation.xml``, so the same
  reader loads real and augmented data.

Every threshold, probability and bound lives in `configs/augment.yaml` and reaches Python
through :class:`AugmentConfig`. There is deliberately no constant in this package: a number
duplicated here and in the YAML is a number that will drift, and the step-10 comparison of
recipes would then be measuring the drift.

Importing this package must not import MONAI or torch: the offline half runs on the instance
where they exist, but `configs/augment.yaml` has to be readable anywhere, and the local gate
runs without them.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CONFIG_NAME = "augment.yaml"

#: The models `get_train_transforms` accepts. An unknown name is refused rather than defaulted,
#: because a silently wrong pipeline is discovered only after a training run.
MODEL_NAMES = ("detector", "segmenter", "classifier")

#: The recipes `STEPS.md` step 08 names.
RECIPE_NAMES = ("none", "geo", "int", "acq", "mix")


def config_path() -> Path:
    from lungscope.settings import get_settings

    return get_settings().repo_root / "configs" / CONFIG_NAME


@dataclass(frozen=True)
class AugmentConfig:
    """A typed view of `configs/augment.yaml`.

    Dictionaries are returned as fresh copies so a caller cannot mutate the cached config.
    """

    raw: dict

    # -- defaults --------------------------------------------------------------
    @property
    def k(self) -> int:
        return int(self.raw["defaults"]["k"])

    @property
    def seed(self) -> int:
        return int(self.raw["defaults"]["seed"])

    @property
    def size_vox(self) -> int:
        return int(self.raw["defaults"]["size_vox"])

    @property
    def spacing_xyz(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.raw["defaults"]["spacing_xyz"])

    @property
    def pad_hu(self) -> float:
        return float(self.raw["defaults"]["pad_hu"])

    # -- transforms ------------------------------------------------------------
    def transform(self, name: str, profile: str | None = None) -> dict:
        """Parameters for one transform, with the profile's overrides applied.

        ``profile="classifier"`` returns the mild intensity numbers; ``None`` the defaults. A
        profile only overrides the keys it names, so an unlisted parameter keeps the value from
        the ``transforms`` block and stays in exactly one place in the YAML.
        """
        try:
            base = dict(self.raw["transforms"][name])
        except KeyError as exc:
            raise KeyError(
                f"no transform {name!r}; augment.yaml defines "
                f"{sorted(self.raw['transforms'])}"
            ) from exc
        if profile is None:
            return base
        overrides = self.raw.get("intensity_profiles", {}).get(profile, {})
        base.update(overrides.get(name, {}))
        return base

    def group(self, name: str) -> tuple[str, ...]:
        try:
            return tuple(str(v) for v in self.raw["groups"][name])
        except KeyError as exc:
            raise KeyError(
                f"no transform group {name!r}; augment.yaml defines "
                f"{sorted(self.raw['groups'])}"
            ) from exc

    # -- recipes ---------------------------------------------------------------
    def recipe(self, name: str) -> dict:
        """``{"all": [...]}`` or ``{"one_of": [...]}`` for one recipe."""
        if name not in RECIPE_NAMES:
            raise ValueError(f"unknown recipe {name!r}; expected one of {RECIPE_NAMES}")
        try:
            return dict(self.raw["recipes"][name])
        except KeyError as exc:
            raise KeyError(f"augment.yaml has no recipe {name!r}") from exc

    def recipe_transforms(self, name: str) -> tuple[str, ...]:
        """Every transform a recipe can apply, flattened and de-duplicated, in order."""
        spec = self.recipe(name)
        names: list[str] = []
        for group_name in spec.get("all", ()):
            names.extend(self.group(group_name))
        for group_name in spec.get("one_of", ()):
            names.extend(self.group(group_name))
        return tuple(dict.fromkeys(names))

    # -- online ----------------------------------------------------------------
    @property
    def online_transforms(self) -> tuple[str, ...]:
        return tuple(str(v) for v in self.raw["online"]["transforms"])

    def profile_for(self, model_name: str) -> str | None:
        """The intensity profile a model uses, or ``None`` for the plain defaults."""
        if model_name not in MODEL_NAMES:
            raise ValueError(
                f"unknown model_name {model_name!r}; expected one of {MODEL_NAMES}"
            )
        profile = self.raw["online"]["profile"].get(model_name)
        return None if profile in (None, "default") else str(profile)

    # -- output ----------------------------------------------------------------
    def output(self, key: str) -> str:
        return str(self.raw["output"][key])

    @property
    def compression_level(self) -> int:
        return int(self.raw["output"]["compression_level"])

    @property
    def dtype(self) -> str:
        return str(self.raw["output"]["dtype"])

    # -- mechanism -------------------------------------------------------------
    # How the warp and the re-anchoring are implemented. Not augmentation parameters, so they
    # are kept in their own block rather than among `transforms`.
    @property
    def mask_threshold(self) -> float:
        return float(self.raw["mechanism"]["mask_threshold"])

    @property
    def reanchor_sigma_vox(self) -> float:
        return float(self.raw["mechanism"]["reanchor_sigma_vox"])

    @property
    def reanchor_iterations(self) -> int:
        return int(self.raw["mechanism"]["reanchor_iterations"])

    def augmented_dir(self, recipe: str | None = None) -> Path:
        """``<data>/augmented`` or ``<data>/augmented/<recipe>``."""
        from lungscope.settings import get_settings

        root = get_settings().data_dir / self.output("root")
        return root if recipe is None else root / str(recipe)


def load_augment_config(path: Path | None = None) -> AugmentConfig:
    """Parse the YAML. Not cached here; :func:`get_augment_config` is the process-wide one."""
    import yaml

    target = Path(path or config_path())
    if not target.is_file():
        raise FileNotFoundError(f"{target} is missing; STEPS.md step 08 requires it")
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{target} did not parse to a mapping")
    for section in ("defaults", "transforms", "groups", "recipes", "online", "output", "mechanism"):
        if section not in data:
            raise ValueError(f"{target} has no {section!r} section")
    missing = [name for name in RECIPE_NAMES if name not in data["recipes"]]
    if missing:
        raise ValueError(f"{target} is missing recipes {missing}")
    return AugmentConfig(raw=data)


@lru_cache(maxsize=1)
def get_augment_config() -> AugmentConfig:
    """The process-wide config. Tests reload it through :func:`reload_augment_config`."""
    return load_augment_config()


def reload_augment_config() -> AugmentConfig:
    get_augment_config.cache_clear()
    return get_augment_config()


__all__ = [
    "MODEL_NAMES",
    "RECIPE_NAMES",
    "AugmentConfig",
    "config_path",
    "get_augment_config",
    "load_augment_config",
    "reload_augment_config",
]
