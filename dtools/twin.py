"""Two linked cabinets on one computer, to play (v0.5): `dtools twin --out DIR`.

The set in DIR (`dtools build --link`) runs in two MAME windows joined by MAME's Model 2 link board: each listens on
its own port and connects to the other's (`-comm_localport`, `-comm_remoteport`), with `-comm_framesync` so the two
games keep in step. The first window is the master, the second the slave: `link_id.lua` holds each game's link
setting at its id until the game sets the link board up (frames 173-174), so no test-menu step is needed, and gives
each cabinet its own car number (car_number: the arcade's colour per seat, the master's Hornet red, the slave's blue),
stored once in the cabinet's settings, then left to its test menu (prepare_car_numbers). Each
cabinet keeps its own NVRAM, cfg (MAME's input mapping: map the second window's controls in its own MAME menu) and
snapshot folders under DIR/twin/a and DIR/twin/b. Only the first window plays sound by default (two games' music
out of step otherwise). Closing either window ends both: the other would wait on its frame sync for ever."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import Callable, Sequence

from dtools import release as R
from dtools.mame.pair import MASTER, SLAVE, port_pair
from dtools.mame.runner import LUA_DIR

TWIN_DIR = "twin"
CABINETS = ("a", "b")
SOUNDS = ("first", "both", "none")
LINKED_LINE = "linked play: on (dtools build --link; play it with dtools twin)"
"""The line `dtools build --link` adds to build-report.txt's checks; `check_set` looks for it."""
POLL = 0.1
CAR_NUMBERS = 8
"""The car numbers the arcade knows (link.CAR_NUMBER 0-7: eight number objects, docs/spike/2026-11-cars.md)."""
EEPROM = Path("nvram") / "daytona" / "ioboard_eeprom"
"""A cabinet's settings under its folder (MAME's I/O board serial EEPROM, 128 bytes): the game's settings block, each
16-bit word's two bytes swapped. The boot reads it into 0x1d00000 and copies its byte 0x0c to link.CAR_NUMBER and
0x0b to link.LINK_SETTING (0x228d48, 0x2289b4-0x2289f0; the test menu writes it back through 0x228e00); a block
whose header or CRC is wrong is replaced by the defaults. Traced 8 Dec 2026, docs/follow-ups/v0.5.md."""
SETTINGS_HEADER = b"SEGA@\x82\x02\x00"
"""The settings block's first eight bytes (the program's defaults at 0x239d60, which the boot compares)."""
SETTINGS_SIZE = 0x80
SETTINGS_CRC_AT, SETTINGS_CRC_FROM = 0x08, 0x0A
"""The block's CRC (u16, little-endian) and the first byte it covers (to the block's end: 0x76 bytes, 0x2292d8)."""
SETTINGS_CAR_NUMBER = 0x0C
CAR_NUMBER_MARK = "car-number-stored"
"""A file in a cabinet's folder once twin has stored its car number: from then on the number is the test menu's."""


class TwinError(ValueError):
    """A bad twin request: a missing set, an unknown sound choice, ports that do not cross."""


def twin_commands(out: Path, mame: str | Path, ports: tuple[int, int], sound: str = "first",
                  seconds: int | None = None) -> tuple[list[str], list[str]]:
    """The two windowed command lines for the set in `out`: the ports crossed, frame sync on, each cabinet's NVRAM,
    cfg and snapshot folders under out/twin/a and out/twin/b, `link_id.lua` as the boot script. `sound`: "first"
    (the master only), "both" or "none". `seconds`: a run that stops by itself (`-str`), for a smoke run only."""
    if sound not in SOUNDS:
        raise TwinError(f"sound {sound!r:.40} is not one of {', '.join(SOUNDS)}")
    a, b = ports
    if a == b:
        raise TwinError(f"the two ports must differ, got {a} twice")
    out = Path(out).resolve()
    cmds = []
    for k, (local, remote) in enumerate(((a, b), (b, a))):
        wd = out / TWIN_DIR / CABINETS[k]
        cmd = [str(mame), "daytona", "-rompath", str(out), "-window", "-skip_gameinfo",
               "-autoboot_script", str(LUA_DIR / "link_id.lua"),
               "-nvram_directory", str(wd / "nvram"), "-cfg_directory", str(wd / "cfg"),
               "-snapshot_directory", str(wd / "snap"),
               "-comm_localport", str(local), "-comm_remoteport", str(remote), "-comm_framesync"]
        if sound == "none" or (sound == "first" and k == 1):
            cmd += ["-sound", "none"]
        if seconds is not None:
            cmd += ["-str", str(int(seconds))]
        cmds.append(cmd)
    return cmds[0], cmds[1]


def car_number(k: int) -> int:
    """Cabinet `k`'s car number (link.CAR_NUMBER), counting the cabinets from 0: one more per cabinet (Pascal, 8 Dec
    2026), so each seat has its own colour, as an operator sets them on a real twin (number 1: the blue Hornet with a
    2 on its roof, on both screens; docs/follow-ups/v0.5.md). A Dreamcast car keeps its own livery whatever the number.
    TwinError for `k` not an int in 0..CAR_NUMBERS - 1."""
    if not isinstance(k, int) or isinstance(k, bool) or not 0 <= k < CAR_NUMBERS:
        raise TwinError(f"no car number for cabinet {k!r:.20}: the arcade has {CAR_NUMBERS} (0-{CAR_NUMBERS - 1})")
    return k


def settings_crc(data: bytes) -> int:
    """The settings block's CRC (the program's table at 0x239de0, used by 0x2292d8): CRC-16/XMODEM (polynomial
    0x1021, start 0, MSB first)."""
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _block(path: Path) -> bytearray | None:
    """The settings block of the EEPROM at `path` (its words' bytes swapped back), or None when the file is missing
    or is not a good block (size, header, CRC): the game would load its defaults over it."""
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return None
    if len(raw) != SETTINGS_SIZE:
        return None
    blk = bytearray(raw[i ^ 1] for i in range(SETTINGS_SIZE))
    crc = int.from_bytes(blk[SETTINGS_CRC_AT:SETTINGS_CRC_AT + 2], "little")
    if blk[:len(SETTINGS_HEADER)] != SETTINGS_HEADER or settings_crc(bytes(blk[SETTINGS_CRC_FROM:])) != crc:
        return None
    return blk


def stored_car_number(path: Path) -> int | None:
    """The car number stored in the cabinet EEPROM at `path` (EEPROM), None when it holds no good settings block."""
    blk = _block(path)
    return None if blk is None else blk[SETTINGS_CAR_NUMBER]


def store_car_number(path: Path, number: int) -> None:
    """Store `number` as the car number of the cabinet EEPROM at `path`, the block's CRC made again and every other
    byte kept. TwinError for a file that holds no good settings block (left as it is) or a number out of range."""
    number = car_number(number)
    blk = _block(path)
    if blk is None:
        raise TwinError(f"{path} holds no good settings block: left as it is")
    blk[SETTINGS_CAR_NUMBER] = number
    blk[SETTINGS_CRC_AT:SETTINGS_CRC_AT + 2] = settings_crc(bytes(blk[SETTINGS_CRC_FROM:])).to_bytes(2, "little")
    Path(path).write_bytes(bytes(blk[i ^ 1] for i in range(SETTINGS_SIZE)))


def prepare_car_numbers(out: Path) -> tuple[bool, bool]:
    """Before a start: per cabinet (master, slave), whether `link_id.lua` must set its car number in RAM for this
    session. A cabinet already marked (CAR_NUMBER_MARK) is left to its test menu (False); one whose EEPROM holds a
    good settings block gets car_number(k) stored there and the mark (False: the game reads it at boot); one with no
    EEPROM yet (the folder's first start) or an unreadable one (the game writes its defaults) gets it in RAM (True),
    and the next start stores it."""
    ram = []
    for k, cab in enumerate(CABINETS):
        folder = Path(out) / TWIN_DIR / cab
        mark = folder / CAR_NUMBER_MARK
        if mark.exists():
            ram.append(False)
        elif stored_car_number(folder / EEPROM) is not None:
            store_car_number(folder / EEPROM, car_number(k))
            mark.write_text(f"{car_number(k)}\n")
            ram.append(False)
        else:
            ram.append(True)
    return ram[0], ram[1]


def twin_env(k: int, car_in_ram: bool = False) -> dict[str, str]:
    """The environment `link_id.lua` reads for cabinet `k` (0 the master, 1 the slave): its link id, the Lua folder
    and, with `car_in_ram` (prepare_car_numbers), its car number for this session; no test script and no log."""
    env = {"DAYTONA_LINK_ID": str((MASTER, SLAVE)[k]), "DAYTONA_LUA_DIR": str(LUA_DIR)}
    if car_in_ram:
        env["DAYTONA_CAR_NUMBER"] = str(car_number(k))
    return env


def check_set(out: Path) -> list[str]:
    """TwinError when `out` holds no daytona.zip; the warnings (a set whose report does not say linked play: its
    cabinets still link, but each skips Car Select and Course Direction when the other is in the game)."""
    out = Path(out)
    if not (out / R.ROM_ZIP).is_file():
        raise TwinError(f"{out / R.ROM_ZIP} is missing: build it first with dtools build --link --out {out}")
    report = out / R.REPORT
    if not report.is_file() or LINKED_LINE not in report.read_text(errors="replace"):
        return [f"warning: {report} does not say linked play: build it with dtools build --link"]
    return []


def launch(cmds: Sequence[list[str]], envs: Sequence[dict[str, str]],
           started: Callable[[subprocess.Popen], None] | None = None) -> int:
    """Start both cabinets and wait; when one ends, end the other (only the processes started here). The first
    non-zero exit code of a cabinet that ended on its own, else 0: one ended here does not count (on Windows a
    terminated process exits 1)."""
    procs: list[subprocess.Popen] = []
    ended: set[int] = set()
    try:
        for cmd, env in zip(cmds, envs):
            p = subprocess.Popen(cmd, env={**os.environ, **env})
            procs.append(p)
            if started is not None:
                started(p)
        while all(p.poll() is None for p in procs):
            time.sleep(POLL)
    finally:
        for p in procs:
            if p.poll() is None:
                ended.add(id(p))
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
    first = next((p for p in procs if id(p) not in ended and p.returncode not in (0, None) and p.returncode > 0),
                 None)
    return first.returncode if first is not None else 0


NO_MAME = "no custom MAME found (tools/build-mame.sh, or DAYTONA_CUSTOM_MAME): pass --mame"


def run(out: Path, mame: str | Path | None, sound: str = "first") -> int:
    """`dtools twin`: check the set, then the MAME (None: none found, TwinError NO_MAME), start the two windows,
    wait for them. The set comes first: on a fresh install with neither, the set is the first thing to make."""
    warnings = check_set(out)
    if mame is None:
        raise TwinError(NO_MAME)
    for line in warnings:
        print(line)
    cmds = twin_commands(out, mame, port_pair(), sound)
    print(f"master and slave starting from {Path(out).resolve()}; close either window to end both")
    ram = prepare_car_numbers(out)
    return launch(cmds, (twin_env(0, ram[0]), twin_env(1, ram[1])))
