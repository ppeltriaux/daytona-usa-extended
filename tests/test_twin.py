"""The twin launcher (dtools/twin.py, `dtools twin`) and `dtools build --link` (v0.5)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dtools import cli, twin
from dtools import release as R
from dtools.mame.pair import MASTER, SLAVE
from dtools.mame.runner import LUA_DIR

from tests.test_cli import _fake_cli  # noqa: F401  (the CLI's stubbed inputs)


def _opt(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_commands_cross_the_ports(tmp_path):
    a, b = twin.twin_commands(tmp_path, "mame", (20001, 20002))
    assert (_opt(a, "-comm_localport"), _opt(a, "-comm_remoteport")) == ("20001", "20002")
    assert (_opt(b, "-comm_localport"), _opt(b, "-comm_remoteport")) == ("20002", "20001")
    for cmd in (a, b):
        assert cmd[:2] == ["mame", "daytona"] and "-comm_framesync" in cmd and "-window" in cmd
        assert _opt(cmd, "-rompath") == str(tmp_path.resolve())
        assert _opt(cmd, "-autoboot_script") == str(LUA_DIR / "link_id.lua")
        assert "-video" not in cmd and "-nothrottle" not in cmd and "-str" not in cmd


def test_each_cabinet_keeps_its_own_settings(tmp_path):
    a, b = twin.twin_commands(tmp_path, "mame", (20001, 20002))
    for cmd, k in ((a, "a"), (b, "b")):
        for opt, sub in (("-nvram_directory", "nvram"), ("-cfg_directory", "cfg"), ("-snapshot_directory", "snap")):
            assert _opt(cmd, opt) == str(tmp_path.resolve() / twin.TWIN_DIR / k / sub)


@pytest.mark.parametrize("sound, muted", [("first", (False, True)), ("both", (False, False)), ("none", (True, True))])
def test_sound(tmp_path, sound, muted):
    cmds = twin.twin_commands(tmp_path, "mame", (20001, 20002), sound=sound)
    assert tuple("-sound" in c and _opt(c, "-sound") == "none" for c in cmds) == muted


def test_seconds_for_a_smoke_run(tmp_path):
    for cmd in twin.twin_commands(tmp_path, "mame", (20001, 20002), seconds=30):
        assert _opt(cmd, "-str") == "30"


def test_refusals(tmp_path):
    with pytest.raises(twin.TwinError, match="sound"):
        twin.twin_commands(tmp_path, "mame", (20001, 20002), sound="loud")
    with pytest.raises(twin.TwinError, match="ports"):
        twin.twin_commands(tmp_path, "mame", (20001, 20001))


def test_link_ids():
    assert [twin.twin_env(k)["DAYTONA_LINK_ID"] for k in range(2)] == [str(MASTER), str(SLAVE)]
    assert twin.twin_env(0)["DAYTONA_LUA_DIR"] == str(LUA_DIR)
    assert "DAYTONA_LINK_SCRIPT" not in twin.twin_env(1) and "DAYTONA_LINK_LOG" not in twin.twin_env(1)


def test_check_set(tmp_path):
    with pytest.raises(twin.TwinError, match="daytona.zip"):
        twin.check_set(tmp_path)
    (tmp_path / R.ROM_ZIP).write_bytes(b"x")
    assert twin.check_set(tmp_path) == [f"warning: {tmp_path / R.REPORT} does not say linked play: build it with "
                                        "dtools build --link"]
    (tmp_path / R.REPORT).write_text(f"x\n{twin.LINKED_LINE}\n")
    assert twin.check_set(tmp_path) == []


def _sleeper(code: int, seconds: float) -> list[str]:
    return [sys.executable, "-c", f"import time, sys; time.sleep({seconds}); sys.exit({code})"]


def test_launch_ends_the_other_when_one_closes():
    """Closing one window ends the twin: the other cabinet would wait on its frame sync for ever."""
    procs = []
    code = twin.launch((_sleeper(0, 0.2), _sleeper(0, 60)), (twin.twin_env(0), twin.twin_env(1)), started=procs.append)
    assert code == 0 and len(procs) == 2 and all(p.poll() is not None for p in procs)


def _exits_1_when_terminated(seconds: float) -> list[str]:
    """A cabinet that exits 1 when terminated, as every process does on Windows (TerminateProcess's code)."""
    return [sys.executable, "-c", "import signal, sys, time; signal.signal(signal.SIGTERM, lambda *a: sys.exit(1)); "
            f"time.sleep({seconds})"]


def test_launch_ignores_the_code_of_the_one_it_ended():
    """Closing one window is a normal end: the other, ended by launch, does not count as a failure even where a
    terminated process exits 1 (Windows)."""
    assert twin.launch((_sleeper(0, 0.2), _exits_1_when_terminated(60)), (twin.twin_env(0), twin.twin_env(1))) == 0


def test_launch_reports_a_failure():
    assert twin.launch((_sleeper(3, 0.1), _sleeper(0, 60)), (twin.twin_env(0), twin.twin_env(1))) == 3


def test_cli_build_link(tmp_path, monkeypatch, capsys):
    """`dtools build --link` builds with release_set(link=True), says so in build-report.txt (twin.LINKED_LINE) and
    prints the twin command; without --link release_set gets no link argument (v0.4's call, unchanged)."""
    from tests.test_cli import _fake_files, _inputs
    from dtools.arcade.romset import RomSet
    roms, cue, out = _inputs(tmp_path, monkeypatch)
    rs = RomSet.from_files(_fake_files(), verify=False)
    seen: dict = {}
    _fake_cli(monkeypatch, rs, seen)

    def release_set(s, d, car=None, **kw):
        seen["kw"] = kw
        return s
    monkeypatch.setattr(R, "release_set", release_set)
    assert cli.main(["build", "--roms", str(roms), "--disc", str(cue), "--out", str(out), "--link"]) == 0
    assert seen["kw"] == {"link": True}
    assert twin.LINKED_LINE in (out / R.REPORT).read_text()
    assert "dtools twin --out" in capsys.readouterr().out
    assert cli.main(["build", "--roms", str(roms), "--disc", str(cue), "--out", str(out)]) == 0
    assert seen["kw"] == {} and twin.LINKED_LINE not in (out / R.REPORT).read_text()


def test_cli_twin_needs_a_set(tmp_path, capsys):
    assert cli.main(["twin", "--out", str(tmp_path)]) == 1
    assert "daytona.zip" in capsys.readouterr().err


def test_cli_twin_launches(tmp_path, monkeypatch, capsys):
    (tmp_path / R.ROM_ZIP).write_bytes(b"x")
    (tmp_path / R.REPORT).write_text(twin.LINKED_LINE + "\n")
    seen = {}
    monkeypatch.setattr(twin, "launch", lambda cmds, envs, started=None: seen.update(cmds=cmds, envs=envs) or 0)
    assert cli.main(["twin", "--out", str(tmp_path), "--mame", "/opt/mame", "--sound", "both"]) == 0
    a, b = seen["cmds"]
    assert a[0] == b[0] == str(Path("/opt/mame")) and "-sound" not in a and "-sound" not in b
    assert [e["DAYTONA_LINK_ID"] for e in seen["envs"]] == ["1", "2"]


def test_cli_twin_names_the_set_before_the_mame(tmp_path, monkeypatch, capsys):
    """On a machine with no custom MAME yet (a fresh install), a missing set is still the error named first."""
    monkeypatch.setenv("DAYTONA_CUSTOM_MAME", str(tmp_path / "no-mame"))
    assert cli.main(["twin", "--out", str(tmp_path)]) == 1
    assert "daytona.zip" in capsys.readouterr().err
    (tmp_path / R.ROM_ZIP).write_bytes(b"x")
    (tmp_path / R.REPORT).write_text(twin.LINKED_LINE + "\n")
    assert cli.main(["twin", "--out", str(tmp_path)]) == 1
    assert "no custom MAME found" in capsys.readouterr().err
