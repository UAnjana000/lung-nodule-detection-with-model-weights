"""Read `configs/preprocess.yaml` and nothing else.

`STEPS.md` step 06 is blunt about it: every spacing, crop size and HU window lives in that file,
and training and inference both read it. So this module has no constants of its own -- if a
number is needed by more than one caller it belongs in the YAML.

Deliberately importable without numpy: the config is plain data, and the step 06 gate reads it
before it needs an array.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CONFIG_NAME = "preprocess.yaml"


def config_path() -> Path:
    from lungscope.settings import get_settings

    return get_settings().repo_root / "configs" / CONFIG_NAME


@dataclass(frozen=True)
class PreprocessConfig:
    """A typed view of the YAML. Tuples, not lists, so a caller cannot mutate the cache."""

    raw: dict

    # -- windows ---------------------------------------------------------------
    def window(self, name: str) -> tuple[float, float]:
        try:
            lo, hi = self.raw["windows"][name]
        except KeyError as exc:
            raise KeyError(
                f"no HU window {name!r}; preprocess.yaml defines {sorted(self.raw['windows'])}"
            ) from exc
        return float(lo), float(hi)

    # -- nodule crops ----------------------------------------------------------
    @property
    def nodule_size_vox(self) -> int:
        return int(self.raw["nodule_crop"]["size_vox"])

    @property
    def nodule_spacing_xyz(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.raw["nodule_crop"]["spacing_xyz"])

    @property
    def pad_hu(self) -> float:
        return float(self.raw["nodule_crop"]["pad_hu"])

    # -- model inputs ----------------------------------------------------------
    @property
    def segmenter_size_vox(self) -> int:
        return int(self.raw["segmenter_input"]["size_vox"])

    @property
    def segmenter_window(self) -> tuple[float, float]:
        return self.window(self.raw["segmenter_input"]["window"])

    @property
    def classifier_size_vox(self) -> int:
        return int(self.raw["classifier_input"]["size_vox"])

    @property
    def classifier_windows(self) -> tuple[tuple[float, float], ...]:
        return tuple(self.window(name) for name in self.raw["classifier_input"]["channels"])

    # -- detector cache --------------------------------------------------------
    @property
    def bundle_spacing_xyz(self) -> tuple[float, float, float]:
        return tuple(float(v) for v in self.raw["bundle"]["spacing_xyz"])

    @property
    def bundle_window(self) -> tuple[float, float]:
        lo, hi = self.raw["bundle"]["window"]
        return float(lo), float(hi)

    @property
    def bundle_axcodes(self) -> str:
        return str(self.raw["bundle"]["axcodes"])

    @property
    def box_mode(self) -> str:
        return str(self.raw["bundle"]["box_mode"])

    @property
    def lps_to_ras(self) -> bool:
        return bool(self.raw["bundle"]["lps_to_ras"])

    # -- lung mask -------------------------------------------------------------
    @property
    def lung_threshold_hu(self) -> float:
        return float(self.raw["lung_mask"]["threshold_hu"])

    @property
    def min_component_share(self) -> float:
        return float(self.raw["lung_mask"]["min_component_share"])

    @property
    def max_hole_share(self) -> float:
        return float(self.raw["lung_mask"]["max_hole_share"])

    @property
    def opening_iters(self) -> int:
        return int(self.raw["lung_mask"]["opening_iters"])

    # -- caching ---------------------------------------------------------------
    @property
    def cache_splits(self) -> tuple[str, ...]:
        return tuple(str(v) for v in self.raw["cache"]["splits"])

    @property
    def compress_level(self) -> int:
        return int(self.raw["cache"]["compress_level"])

    def cache_dir(self, kind: str) -> Path:
        """`processed/nodules` or `processed/detector`, resolved against the data dir."""
        from lungscope.settings import get_settings

        relative = self.raw["cache"][f"{kind}_dir"]
        return get_settings().data_dir / str(relative)


def load_config(path: Path | None = None) -> PreprocessConfig:
    """Parse the YAML. Cached, so the file is read once per process."""
    import yaml

    target = Path(path or config_path())
    if not target.is_file():
        raise FileNotFoundError(f"{target} is missing; STEPS.md step 06 requires it")
    text = target.read_text(encoding="utf-8")
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"{target} did not parse to a mapping")
    for section in ("windows", "nodule_crop", "segmenter_input", "classifier_input", "bundle"):
        if section not in data:
            raise ValueError(f"{target} has no {section!r} section")
    return PreprocessConfig(raw=data)


@lru_cache(maxsize=1)
def get_config() -> PreprocessConfig:
    """The process-wide config. Tests reload it through :func:`reload_config`."""
    return load_config()


def reload_config() -> PreprocessConfig:
    get_config.cache_clear()
    return get_config()
