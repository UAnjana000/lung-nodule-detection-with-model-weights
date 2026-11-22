import re
from pathlib import Path


def test_dashboard_is_self_contained_and_has_live_entry_points():
    root = Path(__file__).resolve().parents[3]
    dashboard = (root / "frontend/index.html").read_text(encoding="utf-8")
    assert not re.search(r"https?://", dashboard)
    assert "Grad-CAM Analysis Board" in dashboard
    assert "NOT FOR CLINICAL USE" in dashboard
    for name in (
        "api", "uploadScan", "startInference", "pollJob", "loadNodules", "renderStats",
        "renderNodule", "renderFleischner", "renderVerify", "renderReport", "renderBoard",
        "setTarget", "setPlane", "setSlice", "loadDemo",
    ):
        assert re.search(rf"\bfunction {name}\(", dashboard), name
    assert set(re.findall(r'data-tab="([a-z]+)"', dashboard)) == {
        "overview", "summary", "patient", "verify", "report",
    }
