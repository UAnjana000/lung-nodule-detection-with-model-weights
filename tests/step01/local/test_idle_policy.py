"""Step 01 gate, second file: the GPU is only held while something is running.

`JARVIS.md` "Cost rules" used to say "pause whenever no job is running and you are about to
stop", which is a rule about a human's intention. On 2026-11-10 the instance ran 3 h 01 m for a
single CPU manifest build with the GPU at 0 % the whole time, because nothing enforced it.

These tests check the enforcement, not the intention:

* `scripts/idle_guard.py` pauses on every path that is not `ensure`.
* `scripts/remote_test.sh` goes through the guard instead of calling `jl run` directly.
* the documents state the always-pause rule rather than a "before you stop" rule.

Standard library only, like the rest of the local gate.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "scripts"
GUARD = SCRIPTS / "idle_guard.py"


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _top_level_functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(_source(path), filename=str(path))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}


def test_idle_guard_exists_and_is_stdlib_only() -> None:
    """It runs on the workstation, which installs no ML packages (JARVIS.md).

    Checked against `sys.stdlib_module_names` rather than a hand-written allow-list: the
    allow-list would fail every time the script legitimately used another stdlib module, and a
    failure like that says nothing about the property the test is there to protect.
    """
    assert GUARD.is_file(), "scripts/idle_guard.py is missing"
    tree = ast.parse(_source(GUARD), filename=str(GUARD))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    outside = {
        name
        for name in imported
        if name != "__future__" and name not in sys.stdlib_module_names
    }
    assert not outside, f"idle_guard imports outside the stdlib: {sorted(outside)}"


def _calls_named(node: ast.AST, name: str) -> bool:
    for child in ast.walk(node):
        if isinstance(node_ := child, ast.Call):
            func = node_.func
            if isinstance(func, ast.Name) and func.id == name:
                return True
    return False


def test_pause_happens_in_a_finally() -> None:
    """A failing gate or a crashed training run must not leave the GPU billing."""
    functions = _top_level_functions(GUARD)
    assert "_with_pause" in functions, "_with_pause is missing"

    body = functions["_with_pause"]
    finalisers = [
        node for node in ast.walk(body) if isinstance(node, ast.Try) and node.finalbody
    ]
    assert finalisers, "no try/finally in _with_pause: a failure would skip the pause"
    assert any(_calls_named(node, "pause") for node in finalisers), (
        "the finally block never calls pause()"
    )


def test_every_guarded_command_pauses() -> None:
    """gate and job both route through _with_pause, so neither can skip the park."""
    source = _source(GUARD)
    for command in ('args.command == "gate"', 'args.command == "job"'):
        assert command in source, f"{command} is not handled"
    assert _source(GUARD).count("_with_pause(instance_id") >= 3, (
        "guard, gate and job must all use _with_pause"
    )


def test_resume_reads_back_the_new_machine_id() -> None:
    """`jl resume` may return a different machine_id; the guard must not assume the old one."""
    functions = _top_level_functions(GUARD)
    assert "ensure" in functions
    assert "machine_id" in ast.dump(functions["ensure"]), (
        "ensure does not read machine_id back from the resume response"
    )


def test_idle_detection_does_not_self_match() -> None:
    """The probe's own command line contains 'lungscope', so it must be excluded."""
    source = _source(GUARD)
    assert "grep -v idle_guard" in source, "the probe would match its own command line"
    assert "grep -v 'bash -c'" in source, "the launcher wrapper would be counted as work"


def test_remote_test_goes_through_the_guard() -> None:
    """The gate wrapper must not call `jl run` directly and leave the GPU up."""
    text = _source(SCRIPTS / "remote_test.sh")
    assert "idle_guard.py" in text, "remote_test.sh bypasses the guard"
    assert "--script scripts/run_gate.sh" not in text, (
        "remote_test.sh still calls jl run itself; let the guard do it"
    )


def test_guard_has_an_exec_subcommand_for_one_off_commands() -> None:
    """Raw `jl exec` is the leak; a guarded form has to exist for it to be avoidable.

    The instance was kept Running for a whole session by inspection commands sent with raw
    `jl exec`, and every resume returned a new machine id that billed a minimum. A rule that
    says "never use `jl exec`" without offering an equivalent is a rule that gets broken, so
    the escape hatch is part of the contract.
    """
    source = _source(GUARD)
    assert 'sub.add_parser("exec"' in source, "no exec subcommand"
    assert "def remote_exec(" in source, "no remote_exec implementation"
    assert 'args.command == "exec"' in source, "exec is parsed but not dispatched"
    assert source.count("_with_pause(instance_id") >= 4, (
        "guard, gate, job and exec must all use _with_pause"
    )


def test_exec_parses_its_own_argument() -> None:
    """`exec "<cmd>"` must not be swallowed by the subcommand's `dest="command"`.

    A positional named `command` collides with the subparser's dest of the same name: argparse
    overwrites the subcommand name with the shell text, `args.command == "exec"` is never true,
    and the guard exits 2 having printed nothing. That is a silent failure, so it is pinned by
    running the real script: `--help` on the subparser parses without touching the network.
    """
    done = subprocess.run(
        [sys.executable, str(GUARD), "exec", "--help"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, f"`exec --help` failed: {done.stderr[-400:]}"
    assert "shell_command" in done.stdout, (
        "the exec subcommand does not expose a command argument"
    )


def test_a_failed_command_pauses_even_when_processes_match() -> None:
    """A command that died cannot have left real work, so leftovers must not block the pause.

    On 2026-11-10 a failed upload left two `scp` children matching the work patterns; the guard
    saw them as busy, declined to pause, and the GPU billed. The busy check now only guards the
    success path.
    """
    body = ast.dump(_top_level_functions(GUARD)["_with_pause"])
    assert "failed" in body, "_with_pause does not distinguish a failed command"
    # The condition must be `busy and not failed`, not a bare `busy`.
    source = ast.get_source_segment(_source(GUARD), _top_level_functions(GUARD)["_with_pause"])
    assert "busy and not failed" in source, (
        "the pause is still skipped whenever a process matches, even after a failure"
    )


def test_upload_creates_the_remote_directory() -> None:
    """`jl upload` does not create its destination, so a fresh resume would fail the upload."""
    body = ast.get_source_segment(_source(GUARD), _top_level_functions(GUARD)["_sync_tree"])
    assert "mkdir -p /home/lungscope" in body, "_sync_tree does not create the remote folder"


def test_work_patterns_cannot_match_an_upload_or_ssh_session() -> None:
    """The probe must not count `scp`/`ssh` as work: their argv contains the repo path."""
    patterns = _work_patterns()
    import re

    noise = [
        "scp -r D:/repo/lungscope/jarvis_labs@host:/home/lungscope/lungscope/JARVIS.md",
        "ssh -i key.jarvislabs 1.2.3.4 -p 22",
        "bash -lc cd /home/lungscope && . scripts/remote_env.sh",
    ]
    for command in noise:
        matched = [p for p in patterns if re.search(p, command)]
        assert not matched, f"{command!r} matches work patterns {matched}"


def _work_patterns() -> list:
    """The patterns, read from the module without importing it as a package module."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_idle_guard_patterns", GUARD)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return list(module.WORK_PATTERNS)


def test_pause_re_reads_the_live_machine_id() -> None:
    """A resume can hand back a new id, so pausing the remembered one leaks the live instance."""
    body = _top_level_functions(GUARD)["_with_pause"]
    assert "machine_id" in ast.dump(body), (
        "_with_pause pauses the id it was given instead of whatever is live now"
    )


def test_no_script_call_a_bare_jl_exec() -> None:
    """Scripts under `scripts/` must not shell out to `jl exec` outside the guard.

    Checked as source text because the failure is invisible in behaviour: the command works,
    it just leaves the GPU billing afterwards.
    """
    offenders = []
    for path in sorted(SCRIPTS.glob("*.py")):
        if path.name == "idle_guard.py":
            continue
        text = _source(path)
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if '"exec"' in stripped and "jl" in stripped:
                offenders.append(f"{path.name}: {stripped[:90]}")
    assert not offenders, f"scripts call jl exec directly: {offenders}"


def test_guarded_result_reports_the_resumed_id() -> None:
    """The operator has to be able to learn the new id, so ensure prints it."""
    text = dump_text(GUARD, "ensure")
    assert "machine_id" in text, "ensure does not read the id back from the resume response"
    assert "print(" in text, "ensure does not report the resumed id, so it cannot be recorded"


def dump_text(path: Path, function: str) -> str:
    """Source text of one top-level function, for assertions about emitted strings."""
    node = _top_level_functions(path)[function]
    return ast.get_source_segment(_source(path), node) or ""


def test_jarvis_states_the_always_pause_rule() -> None:
    """The rule must be unconditional, not 'before you stop'."""
    text = _source(REPO_ROOT / "JARVIS.md")
    assert "only while it is running" in text.lower() or "always paused" in text.lower(), (
        "JARVIS.md does not state the always-pause rule"
    )
    assert "idle_guard.py" in text, "JARVIS.md does not name the enforcement tool"


def test_steps_operating_rule_11_is_unconditional() -> None:
    """Rule 11 is what a new session reads before touching Jarvis."""
    text = _source(REPO_ROOT / "STEPS.md")
    rule = text.split("11.", 1)[1].split("\n12.", 1)[0]
    assert "idle_guard.py" in rule, "operating rule 11 does not name the guard"
    assert "pause" in rule.lower()
