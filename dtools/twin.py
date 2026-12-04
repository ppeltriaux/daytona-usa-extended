"""Two linked cabinets on one computer, to play (v0.5): `dtools twin --out DIR`.

The set in DIR (`dtools build --link`) runs in two MAME windows joined by MAME's Model 2 link board: each listens on
its own port and connects to the other's (`-comm_localport`, `-comm_remoteport`), with `-comm_framesync` so the two
games keep in step. The first window is the master, the second the slave: `link_id.lua` holds each game's link
setting at its id until the game sets the link board up (frames 173-174), so no test-menu step is needed. Each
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


def twin_env(k: int) -> dict[str, str]:
    """The environment `link_id.lua` reads for cabinet `k` (0 the master, 1 the slave): its link id and the Lua
    folder; no test script and no log."""
    return {"DAYTONA_LINK_ID": str((MASTER, SLAVE)[k]), "DAYTONA_LUA_DIR": str(LUA_DIR)}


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
    return launch(cmds, (twin_env(0), twin_env(1)))
