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



def test_car_numbers():
    """Pascal, 8 Dec 2026: each cabinet its own car number, one more per cabinet (the arcade's colour per seat: number
    1 is the blue Hornet, docs/follow-ups/v0.5.md); eight numbers, so a ninth cabinet is refused."""
    assert [twin.car_number(k) for k in range(8)] == list(range(8))
    assert [twin.twin_env(k, True)["DAYTONA_CAR_NUMBER"] for k in range(2)] == ["0", "1"]
    for bad in (-1, 8, True, 1.0, "1"):
        with pytest.raises(twin.TwinError, match="car number"):
            twin.car_number(bad)


def test_link_id_lua_writes_the_car_number():
    """link_id.lua writes DAYTONA_CAR_NUMBER (0-7) to link.CAR_NUMBER while it holds the link setting, and refuses
    any other value; without it the byte is left alone (the tests' pairs)."""
    from dtools.arcade import link as L
    lua = (LUA_DIR / "link_id.lua").read_text()
    assert "DAYTONA_CAR_NUMBER" in lua and f"0x{L.CAR_NUMBER:08x}" in lua.lower()
    assert "DAYTONA_CAR_NUMBER must be 0 to 7" in lua


def _eeprom(number: int = 0, header: bytes = b"SEGA@\x82\x02\x00", good_crc: bool = True) -> bytes:
    """A made-up settings block (twin.SETTINGS_HEADER, then bytes of our own) as ioboard_eeprom stores it: the CRC at
    +8, each 16-bit word's bytes swapped."""
    blk = bytearray(header + bytes(2) + bytes((7 * i) & 0xFF for i in range(0x0A, 0x80)))
    blk[0x0C] = number
    crc = twin.settings_crc(bytes(blk[0x0A:])) ^ (0 if good_crc else 1)
    blk[8:10] = crc.to_bytes(2, "little")
    return bytes(blk[i ^ 1] for i in range(len(blk)))


def test_settings_crc_is_crc16_xmodem():
    assert twin.settings_crc(b"123456789") == 0x31C3         # CRC-16/XMODEM's check value
    assert twin.settings_crc(b"") == 0


def test_car_number_in_the_eeprom(tmp_path):
    """The cabinet's stored car number: block byte 0x0c of the I/O board EEPROM (docs/follow-ups/v0.5.md, traced 8 Dec
    2026: the boot copies the block to 0x1d00000 and byte 0x0c to link.CAR_NUMBER). Stored with the block's CRC
    made again; everything else kept; refused (None, TwinError) for a file that is not a good settings block."""
    p = tmp_path / "ioboard_eeprom"
    p.write_bytes(_eeprom(0))
    assert twin.stored_car_number(p) == 0
    twin.store_car_number(p, 1)
    assert twin.stored_car_number(p) == 1
    assert p.read_bytes() == _eeprom(1)
    for bad in (_eeprom(0, header=b"SEGB@\x82\x02\x00"), _eeprom(0, good_crc=False), _eeprom(0)[:-2]):
        p.write_bytes(bad)
        assert twin.stored_car_number(p) is None
        with pytest.raises(twin.TwinError, match="settings"):
            twin.store_car_number(p, 1)
        assert p.read_bytes() == bad
    assert twin.stored_car_number(tmp_path / "missing") is None


def _twin_out(tmp_path):
    (tmp_path / R.ROM_ZIP).write_bytes(b"x")
    (tmp_path / R.REPORT).write_text(twin.LINKED_LINE + "\n")
    return tmp_path


def _eeprom_path(out, k):
    return out / twin.TWIN_DIR / twin.CABINETS[k] / twin.EEPROM


def test_car_numbers_first_start_in_ram(tmp_path):
    """A twin folder's first start (no EEPROM yet): each cabinet's number written in RAM for the session
    (DAYTONA_CAR_NUMBER), nothing marked."""
    out = _twin_out(tmp_path)
    assert twin.prepare_car_numbers(out) == (True, True)
    assert [twin.twin_env(k, True)["DAYTONA_CAR_NUMBER"] for k in range(2)] == ["0", "1"]
    assert all("DAYTONA_CAR_NUMBER" not in twin.twin_env(k, False) for k in range(2))
    assert not any((out / twin.TWIN_DIR / c / twin.CAR_NUMBER_MARK).exists() for c in twin.CABINETS)


def test_car_numbers_stored_once_then_left_to_the_test_menu(tmp_path):
    """Pascal, 8 Dec 2026 (the number is the cabinet's test-menu setting): the first start that finds the EEPROMs
    stores each cabinet's number there once and marks it; from then on the EEPROM is left alone, so a number changed
    in the test menu stays."""
    out = _twin_out(tmp_path)
    for k in range(2):
        _eeprom_path(out, k).parent.mkdir(parents=True)
        _eeprom_path(out, k).write_bytes(_eeprom(0))
    assert twin.prepare_car_numbers(out) == (False, False)
    assert [twin.stored_car_number(_eeprom_path(out, k)) for k in range(2)] == [0, 1]
    _eeprom_path(out, 1).write_bytes(_eeprom(5))             # the player's own choice in the test menu
    assert twin.prepare_car_numbers(out) == (False, False)
    assert twin.stored_car_number(_eeprom_path(out, 1)) == 5


def test_car_numbers_unreadable_eeprom_left_alone(tmp_path):
    """An EEPROM that is not a good settings block (the game will write its defaults) is not touched: the number goes
    in RAM for the session and nothing is marked, so the next start stores it."""
    out = _twin_out(tmp_path)
    for k in range(2):
        _eeprom_path(out, k).parent.mkdir(parents=True)
        _eeprom_path(out, k).write_bytes(_eeprom(0, good_crc=False))
    assert twin.prepare_car_numbers(out) == (True, True)
    assert _eeprom_path(out, 1).read_bytes() == _eeprom(0, good_crc=False)

def test_cli_twin_launches(tmp_path, monkeypatch, capsys):
    (tmp_path / R.ROM_ZIP).write_bytes(b"x")
    (tmp_path / R.REPORT).write_text(twin.LINKED_LINE + "\n")
    seen = {}
    monkeypatch.setattr(twin, "launch", lambda cmds, envs, started=None: seen.update(cmds=cmds, envs=envs) or 0)
    assert cli.main(["twin", "--out", str(tmp_path), "--mame", "/opt/mame", "--sound", "both"]) == 0
    a, b = seen["cmds"]
    assert a[0] == b[0] == str(Path("/opt/mame")) and "-sound" not in a and "-sound" not in b
    assert [e["DAYTONA_LINK_ID"] for e in seen["envs"]] == ["1", "2"]
    assert [e["DAYTONA_CAR_NUMBER"] for e in seen["envs"]] == ["0", "1"]     # a first start: in RAM


def test_cli_twin_names_the_set_before_the_mame(tmp_path, monkeypatch, capsys):
    """On a machine with no custom MAME yet (a fresh install), a missing set is still the error named first."""
    monkeypatch.setenv("DAYTONA_CUSTOM_MAME", str(tmp_path / "no-mame"))
    assert cli.main(["twin", "--out", str(tmp_path)]) == 1
    assert "daytona.zip" in capsys.readouterr().err
    (tmp_path / R.ROM_ZIP).write_bytes(b"x")
    (tmp_path / R.REPORT).write_text(twin.LINKED_LINE + "\n")
    assert cli.main(["twin", "--out", str(tmp_path)]) == 1
    assert "no custom MAME found" in capsys.readouterr().err
