import json
from types import SimpleNamespace

import pandas as pd
import pytest

from lungscope.eval import end_to_end
from lungscope.pipeline.infer import Result


def test_changed_annotations_keep_the_held_out_split_sealed(tmp_path, monkeypatch):
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "val.csv").write_text("patient_id\nvalidation-patient\n", encoding="utf-8")
    (tmp_path / "MANIFEST.json").write_text("{}", encoding="utf-8")
    nodules = tmp_path / "nodules.parquet"
    pd.DataFrame({"series_uid": pd.Series(dtype=str)}).to_parquet(nodules)
    scans = tmp_path / "scans.parquet"
    pd.DataFrame({"patient_id": ["validation-patient"], "series_uid": ["validation-series"],
                  "readable": [True], "format": ["dicom"], "path": ["validation-scan"]}).to_parquet(scans)

    def load_split(split, *, allow_test):
        assert split == "val", "held-out split was accessed"
        return pd.read_csv(splits / "val.csv")

    processed = []

    def analyze_scan(path, out):
        processed.append(path)
        result = Result(
            source_format="dicom", source_shape_zyx=(8, 8, 8), source_spacing_xyz=(1.0, 1.0, 1.0),
            model_versions={"detector": "fixture"}, weights_sha256={"detector": "fixture"}, nodules=[],
        )
        out.mkdir(parents=True)
        (out / "result.json").write_text(result.model_dump_json(), encoding="utf-8")
        return result

    pipeline = SimpleNamespace(
        entries={"detector": {"sha256": "fixture", "preprocessing": {}}},
        analyze_scan=analyze_scan,
    )
    monkeypatch.setattr(end_to_end.Pipeline, "load", lambda: pipeline)
    monkeypatch.setattr(end_to_end, "get_settings", lambda: SimpleNamespace(
        data_dir=tmp_path, splits_dir=splits, weights_dir=tmp_path,
    ))
    monkeypatch.setattr(end_to_end, "manifest_path", lambda: scans)
    monkeypatch.setattr(end_to_end, "load_split", load_split)
    monkeypatch.setattr(end_to_end, "load_nodules", pd.read_parquet)

    output = tmp_path / "legacy"
    (output / "cases" / "0001").mkdir(parents=True)
    with pytest.raises(ValueError, match="cases without an evaluation identity"):
        end_to_end.evaluate_pipeline("val", output=output)
    assert not (output / "evaluation_identity.json").exists()

    output = tmp_path / "validation"
    validation = end_to_end.evaluate_pipeline("val", output=output)
    assert end_to_end.evaluate_pipeline("val", output=output) == validation
    assert processed == ["validation-scan"]
    validation["acceptance"] = dict.fromkeys(("phantom_geometry", "dicom_mhd_agreement", "validation_review"), True)
    acceptance = tmp_path / "acceptance.json"
    acceptance.write_text(json.dumps(validation), encoding="utf-8")
    nodules.write_bytes(b"changed annotation table")
    ledger = tmp_path / "ledger"
    with pytest.raises(PermissionError, match="sealed"):
        end_to_end.evaluate_pipeline("test", output=tmp_path / "final", allow_test=True,
                                     validation_receipt=acceptance, final_ledger=ledger)
    assert not ledger.exists()
