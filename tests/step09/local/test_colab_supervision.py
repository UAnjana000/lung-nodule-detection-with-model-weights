import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("timeout", 124), ("missing_balance", 76), ("spend", 76), ("missing_start", 1)],
)
def test_guard_cleans_up_after_lost_polls(tmp_path, monkeypatch, capsys, mode, expected):
    path = Path(__file__).resolve().parents[3] / "scripts" / "colab_guard.py"
    spec = importlib.util.spec_from_file_location("guard_under_test", path)
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    state = tmp_path / "test.json"
    endpoint = "m-test-owned"
    active = set()
    events = []
    elapsed = [1000.0]
    usage_reads = [0]
    clock = SimpleNamespace(
        monotonic=lambda: elapsed[0],
        sleep=lambda delay: elapsed.__setitem__(0, elapsed[0] + delay),
    )
    monkeypatch.setattr(guard, "time", clock)
    monkeypatch.setattr(guard, "find_colab_exe", lambda: "mock-colab")
    monkeypatch.setattr(guard, "_state_file", lambda name: state)
    monkeypatch.setattr(guard, "sync_and_prepare", lambda *a, **kw: None)
    monkeypatch.setattr(guard, "unassign_endpoint", active.discard)

    def cli(argv, timeout=600, check=True):
        command = argv[4] if "--config" in argv else argv[2]
        events.append(command)
        if command == "usage":
            usage_reads[0] += 1
            if mode == "missing_start" or (mode == "missing_balance" and usage_reads[0] == 3):
                return 0, "Usage rate: unknown", ""
            if mode == "spend" and usage_reads[0] >= 3:
                return 0, "Current balance: 84.27", ""
            return 0, "Current balance: 84.77", ""
        if command == "new":
            active.add(endpoint)
            state.write_text('{"owned": {"endpoint": "m-test-owned"}}', encoding="utf-8")
        elif command == "sessions":
            return 0, "m-unrelated [someone-else] " + " ".join(active), ""
        elif command == "exec":
            source = Path(argv[-1]).read_text(encoding="utf-8")
            if "__POLL_JSON__" in source:
                elapsed[0] += timeout
                return -1, "", "mock poll timeout"
            assert "__COLAB_GUARD_EXIT__" in source or "os.killpg" in source
            return 0, "__COLAB_GUARD_EXIT__=0\n", ""
        return 0, "", ""

    monkeypatch.setattr(guard, "_run_capture", cli)
    runtime = "12" if mode == "timeout" else "180"
    rc = guard.main([
        "exec", "example-training", "--session", "owned",
        "--max-runtime-seconds", runtime, "--max-units", "0.5",
    ])
    assert rc == expected
    assert not active and not state.exists()
    if mode == "missing_start":
        assert events == ["usage"]
    else:
        assert events.count("stop") == 1
        assert events[-2:] == ["sessions", "usage"]
        assert "m-unrelated" in capsys.readouterr().err
