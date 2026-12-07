"""The pair runner: two linked MAME cabinets (dtools/mame/pair.py; docs/superpowers/specs/2026-12-02-linked-cars-design.md)."""
import sys
import time
from pathlib import Path

import pytest

from dtools.mame import pair, runner
from dtools.mame.runner import MameError


@pytest.fixture(autouse=True)
def _no_jobs(monkeypatch):
    monkeypatch.delenv("DAYTONA_MAME_JOBS", raising=False)


def _fake(tmp_path, body: str) -> str:
    mame = tmp_path / "fake-mame"
    mame.write_text("#!/bin/sh\n" + body)
    mame.chmod(0o755)
    return str(mame)


def _arg(cmd, key):
    return cmd[cmd.index(key) + 1]


def test_port_pair():
    a, b = pair.port_pair()
    assert a != b and 15112 not in (a, b) and all(1024 < p < 65536 for p in (a, b))


def test_pair_commands_cross_the_ports(tmp_path):
    m, s = pair.pair_commands(Path("x.lua"), 30, (tmp_path / "a", tmp_path / "b"), tmp_path, "mame")
    assert _arg(m, "-comm_localport") == _arg(s, "-comm_remoteport")
    assert _arg(m, "-comm_remoteport") == _arg(s, "-comm_localport")
    assert _arg(m, "-comm_localport") != _arg(m, "-comm_remoteport")
    assert "-comm_framesync" in m and "-comm_framesync" in s
    assert _arg(m, "-nvram_directory") != _arg(s, "-nvram_directory")
    assert _arg(m, "-autoboot_script") == "x.lua" and _arg(m, "-str") == "30" and m[1] == "daytona"
    assert Path(_arg(m, "-snapshot_directory")).is_absolute()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only: a shell-script fake MAME (the pair runs only in the tests; dtools twin has its own tests)")
def test_run_pair_envs(tmp_path):
    """Each cabinet runs in its own directory with its link id, the script handed to link_id.lua, and its own env."""
    mame = _fake(tmp_path, 'echo "$DAYTONA_LINK_ID $DAYTONA_LINK_SCRIPT $WHO $DAYTONA_LUA_DIR" > said.txt\n'
                           'echo "Average speed: 100%"\n')
    a, b = pair.run_pair(Path("/x/play.lua"), 5, tmp_path / "run", tmp_path, ({"WHO": "m"}, {"WHO": "s"}), mame)
    assert a.returncode == 0 and b.returncode == 0
    assert (tmp_path / "run" / "a" / "said.txt").read_text().split() == ["1", "/x/play.lua", "m", str(runner.LUA_DIR)]
    assert (tmp_path / "run" / "b" / "said.txt").read_text().split() == ["2", "/x/play.lua", "s", str(runner.LUA_DIR)]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only: a shell-script fake MAME (the pair runs only in the tests; dtools twin has its own tests)")
def test_run_pair_opens_no_window(tmp_path):
    """Both cabinets' MAMEs get SDL's dummy video driver (no window or Dock icon on macOS; runner.NO_WINDOW)."""
    mame = _fake(tmp_path, 'echo "$SDL_VIDEODRIVER" > sdl.txt\necho "Average speed: 100%"\n')
    pair.run_pair(Path("/x/play.lua"), 5, tmp_path / "run", tmp_path, ({}, {}), mame)
    for d in "ab":
        assert (tmp_path / "run" / d / "sdl.txt").read_text().split() == ["dummy"]


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only: a shell-script fake MAME (the pair runs only in the tests; dtools twin has its own tests)")
def test_run_pair_runs_link_id_lua(tmp_path):
    mame = _fake(tmp_path, 'echo "$@" > args.txt\necho "Average speed: 100%"\n')
    pair.run_pair(Path("/x/play.lua"), 5, tmp_path / "run", tmp_path, ({}, {}), mame)
    args = (tmp_path / "run" / "a" / "args.txt").read_text().split()
    assert _arg(args, "-autoboot_script") == str(runner.LUA_DIR / "link_id.lua")
    assert (runner.LUA_DIR / "link_id.lua").is_file() and (runner.LUA_DIR / "link_log.lua").is_file()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only: a shell-script fake MAME (the pair runs only in the tests; dtools twin has its own tests)")
def test_run_pair_ends_both_on_failure(tmp_path):
    """One cabinet exits non-zero at once, the other would run a minute: MameError names the failed one and the
    other is terminated, well inside the timeout."""
    mame = _fake(tmp_path, 'if [ "$DAYTONA_LINK_ID" = 2 ]; then echo boom >&2; exit 3; fi\n'
                           'echo $$ > pid.txt\nexec sleep 60\n')
    t0 = time.monotonic()
    with pytest.raises(MameError, match="slave.*exited 3"):
        pair.run_pair(Path("p.lua"), 5, tmp_path / "run", tmp_path, ({}, {}), mame, timeout=30)
    assert time.monotonic() - t0 < 10
    pid = int((tmp_path / "run" / "a" / "pid.txt").read_text())
    time.sleep(0.2)
    with pytest.raises(ProcessLookupError):
        import os
        os.kill(pid, 0)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only: a shell-script fake MAME (the pair runs only in the tests; dtools twin has its own tests)")
def test_run_pair_timeout(tmp_path):
    mame = _fake(tmp_path, "exec sleep 60\n")
    t0 = time.monotonic()
    with pytest.raises(MameError, match="timeout"):
        pair.run_pair(Path("p.lua"), 5, tmp_path / "run", tmp_path, ({}, {}), mame, timeout=1)
    assert time.monotonic() - t0 < 10


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only: a shell-script fake MAME (the pair runs only in the tests; dtools twin has its own tests)")
def test_run_pair_lua_error(tmp_path):
    mame = _fake(tmp_path, 'echo "Average speed: 100%"\n[ "$DAYTONA_LINK_ID" = 1 ] && echo "[LUA ERROR] bad"\nexit 0\n')
    with pytest.raises(MameError, match="master.*Lua"):
        pair.run_pair(Path("p.lua"), 5, tmp_path / "run", tmp_path, ({}, {}), mame)


def test_parse_link(tmp_path):
    log = tmp_path / "link.txt"
    log.write_text("L 600 0 3 1 2 1 0\nX junk\nL 601 7 3 2 2 1 4\nL 602 7\n")
    assert pair.parse_link(log) == {600: (0, 3, 1, 2, 1, 0), 601: (7, 3, 2, 2, 1, 4)}


def test_spare_seen(tmp_path):
    log = tmp_path / "link.txt"
    log.write_text("L 600 0 3 1 2 1 0 0\nL 601 7 3 2 2 1 4 3\nL 602 7 3 2 2 1 4 1\n")
    assert pair.spare_seen(log) == 4 and pair.parse_link(log)[601] == (7, 3, 2, 2, 1, 4)
    log.write_text("L 600 0 3 1 2 1 0\n")
    with pytest.raises(MameError, match="spare"):
        pair.spare_seen(log)


def test_parse_choices(tmp_path):
    log = tmp_path / "link.txt"
    log.write_text("L 600 0 3 1 2 1 0\nC 600 0 0 1 0 0 1\nC 601 3 1 16 2 0 16\nC 602 1\n")
    assert pair.parse_choices(log) == {600: ((0, 0, 1), (0, 0, 1)), 601: ((3, 1, 16), (2, 0, 16))}
    assert pair.parse_link(log) == {600: (0, 3, 1, 2, 1, 0)}
    log.write_text("L 600 0 3 1 2 1 0\n")
    with pytest.raises(MameError, match="choices"):
        pair.parse_choices(log)


def test_parse_cars(tmp_path):
    log = tmp_path / "link.txt"
    log.write_text("L 600 0 3 1 2 1 0\n"
                   "V 1500 1 2845a00 187 2845a00 2845a00 2845a00 2845a00 1 281e3f0 190 "
                   "281e3f0 281e3f4 281e3f8 281e3fc 2900010\n"
                   "V 1501 1 2845a00 187 7 281e3f0\nV 1502 1\n")
    assert pair.parse_cars(log) == {1500: pair.CarLine(1, 0x2845A00, 187, (0x2845A00,) * 4, 1, 0x281E3F0, 190,
                                                       (0x281E3F0, 0x281E3F4, 0x281E3F8, 0x281E3FC), 0x2900010)}
    log.write_text("L 600 0 3 1 2 1 0\nV 1501 1 2845a00 187 7 281e3f0\n")
    with pytest.raises(MameError, match="no cars in the log"):
        pair.parse_cars(log)


def test_parse_writes(tmp_path):
    log = tmp_path / "link.txt"
    log.write_text("L 600 0 3 1 2 1 0\nW 3641 14 2848c00 17194\nW 3641 80 2660b74 3f634\nW 3642 14\n")
    assert pair.parse_writes(log) == [pair.Write(3641, 0x14, 0x2848C00, 0x17194),
                                      pair.Write(3641, 0x80, 0x2660B74, 0x3F634)]
    log.write_text("L 600 0 3 1 2 1 0\n")
    assert pair.parse_writes(log) == []


def test_parse_dump(tmp_path):
    log = tmp_path / "link.txt"
    log.write_text("L 600 0 3 1 2 1 0\nD 2500 501b80 0a0b0c\nD 2500 501c00 ff\n")
    assert pair.parse_dump(log) == {0x501B80: bytes([10, 11, 12]), 0x501C00: b"\xff"}
    log.write_text("L 600 0 3 1 2 1 0\n")
    with pytest.raises(MameError, match="no dump in the log"):
        pair.parse_dump(log)
