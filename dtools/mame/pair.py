"""Two linked MAME cabinets, master and slave (v0.5; docs/spike/2026-12-link.md).

MAME's Model 2 link board (m2comm) listens on `-comm_localport` and connects to `-comm_remoteport`: a pair crosses two
free ports and runs with `-comm_framesync` (each waits for the other's frames; the two frame counts still drift, by
some 250 frames in a race, so logs are compared by order and not by frame number). The master is the cabinet whose game
finds 1 in its link setting (LINK_SETTING, MAME's default) when it sets the board up, around frame 173; `link_id.lua`
holds the setting at each cabinet's id until then. `runner.run_mame` stays the lone run (one port for both ends)."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from typing import NamedTuple

from dtools.arcade.link import LINK_SETTING  # noqa: F401  (link_id.lua holds it at each cabinet's id)
from dtools.mame.runner import LUA_DIR, NO_WINDOW, MameError, free_port, mame_jobs, wait_for_mame_slot

MASTER, SLAVE = 1, 2
LINK_SETUP_FRAME = 172
"""The last frame `link_id.lua` forces the setting: the game sets the board up in frames 173-174."""
MAME_DEFAULT_PORT = 15112
NAMES = ("master", "slave")
POLL = 0.05


def port_pair() -> tuple[int, int]:
    """Two distinct free TCP ports, neither MAME's default comm port (which another project's lone MAME uses)."""
    seen: list[int] = []
    while len(seen) < 2:
        p = free_port()
        if p != MAME_DEFAULT_PORT and p not in seen:
            seen.append(p)
    return seen[0], seen[1]


def pair_commands(script: Path, seconds: int, workdirs: tuple[Path, Path], rom_dir: Path, mame: str | Path,
                  system: str = "daytona") -> tuple[list[str], list[str]]:
    """The two command lines: `run_mame`'s arguments with the comm ports crossed and frame sync on, each cabinet's
    snapshot, NVRAM and cfg directories inside its own work directory (made absolute)."""
    a, b = port_pair()
    out = []
    for wd, (local, remote) in zip(workdirs, ((a, b), (b, a))):
        wd = Path(wd).resolve()
        out.append([str(mame), system, "-rompath", str(rom_dir), "-video", "none", "-sound", "none", "-window",
                    "-nothrottle", "-skip_gameinfo", "-str", str(seconds), "-autoboot_script", str(script),
                    "-snapshot_directory", str(wd / "snap"), "-nvram_directory", str(wd / "nvram"),
                    "-cfg_directory", str(wd / "cfg"), "-comm_localport", str(local), "-comm_remoteport",
                    str(remote), "-comm_framesync"])
    return out[0], out[1]


def _end(procs) -> None:
    """Terminate the cabinets this run started that still run (their own handles only), then reap them."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    for p in procs:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def run_pair(script: Path, seconds: int, workdir: Path, rom_dir: Path, envs: tuple[dict, dict],
             mame: str | Path, system: str = "daytona", timeout: float | None = None
             ) -> tuple[subprocess.CompletedProcess, subprocess.CompletedProcess]:
    """Run `script` for `seconds` emulated seconds on two linked cabinets: the master in `workdir/a`, the slave in
    `workdir/b`, each with its entry of `envs` plus DAYTONA_LUA_DIR, DAYTONA_LINK_ID (1, 2) and DAYTONA_LINK_SCRIPT
    (`script`, run by `link_id.lua` once the link setting is in place).

    MameError naming the cabinet under `run_mame`'s rules (a non-zero exit, no "Average speed", a `[LUA ERROR]`), and
    "timeout" when both have not ended after `timeout` wall seconds (default 60 + 2 * seconds). When one cabinet
    fails or the time is up the other is terminated first: only the two processes started here are ever signalled."""
    if not isinstance(mame, (str, Path)) or not str(mame):
        raise MameError(f"mame must be the MAME binary (a str or Path), not {mame!r}")
    if (jobs := mame_jobs()) is not None:
        wait_for_mame_slot(jobs)
    workdir = Path(workdir).resolve()
    dirs = (workdir / "a", workdir / "b")
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    cmds = pair_commands(LUA_DIR / "link_id.lua", seconds, dirs, rom_dir, mame, system)
    limit = time.monotonic() + (60 + 2 * seconds if timeout is None else timeout)
    procs, files = [], []
    try:
        for k, (cmd, d) in enumerate(zip(cmds, dirs)):
            env = {**os.environ, **NO_WINDOW, "DAYTONA_LUA_DIR": str(LUA_DIR), **envs[k], "DAYTONA_LINK_ID": str((MASTER, SLAVE)[k]),
                   "DAYTONA_LINK_SCRIPT": str(script)}
            fo, fe = open(d / "mame.out", "w+"), open(d / "mame.err", "w+")
            files.append((fo, fe))
            procs.append(subprocess.Popen(cmd, cwd=d, env=env, stdout=fo, stderr=fe, text=True))
        failed = None
        while any(p.poll() is None for p in procs):
            bad = [k for k, p in enumerate(procs) if p.poll() not in (None, 0)]
            if bad:
                failed = bad[0]
                break
            if time.monotonic() > limit:
                _end(procs)
                raise MameError(f"timeout: the pair still ran after its wall-clock limit ({workdir})")
            time.sleep(POLL)
        _end(procs)
        done = []
        for (fo, fe), p in zip(files, procs):
            fo.seek(0)
            fe.seek(0)
            done.append(subprocess.CompletedProcess(p.args, p.returncode, fo.read(), fe.read()))
    finally:
        _end(procs)
        for fo, fe in files:
            fo.close()
            fe.close()
    order = ([failed] if failed is not None else []) + [k for k in (0, 1) if k != failed]
    for k in order:
        proc = done[k]
        if proc.returncode != 0 or "Average speed" not in proc.stdout:
            raise MameError(f"{NAMES[k]}: mame exited {proc.returncode}: {proc.stderr[-2000:]}\n{proc.stdout[-1000:]}")
    for k in (0, 1):
        errs = [ln for ln in (done[k].stdout + "\n" + done[k].stderr).splitlines() if "[LUA ERROR]" in ln]
        if errs:
            raise MameError(f"{NAMES[k]}: Lua callback error(s) during the run: " + "\n".join(errs[:20]))
    return done[0], done[1]


def parse_link(path: Path) -> dict[int, tuple[int, int, int, int, int, int]]:
    """{frame: (select state, course id, votes, cabinets, link on, car choice)} from a link_log.lua log's `L` lines."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) in (8, 9) and p[0] == "L":
                out[int(p[1])] = tuple(int(v) for v in p[2:8])
    return out


def spare_seen(path: Path) -> int:
    """The non-zero bytes link_log.lua counted at DAYTONA_LINK_SPARE's record offsets, summed over the log's frames
    (its `L` lines' ninth field); MameError when the log has no such field (the run did not ask for the count)."""
    total, lines = 0, 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 9 and p[0] == "L":
                total += int(p[8])
                lines += 1
    if not lines:
        raise MameError(f"{path}: no spare count in the log (DAYTONA_LINK_SPARE was not set)")
    return total


def parse_choices(path: Path) -> dict[int, tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """{frame: (own, other)} from a link_log.lua log's `C` lines (DAYTONA_LINK_CHOICES): each a (car, direction,
    select state) triple, the cabinet's own record's and its copy of the other cabinet's (slot 0: a pair).
    MameError when the log has no such line (the run did not ask for the choices)."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 8 and p[0] == "C":
                v = [int(x) for x in p[1:]]
                out[v[0]] = (tuple(v[1:4]), tuple(v[4:7]))
    if not out:
        raise MameError(f"{path}: no choices in the log (DAYTONA_LINK_CHOICES was not set)")
    return out


class CarLine(NamedTuple):
    """A link_log.lua `V` line (DAYTONA_LINK_CARS): the cabinet's own car and the other cabinet's as this one holds
    it. The detail lists are a car's words +0x80, +0x7c, +0x78, +0x74 (near first)."""
    position: int                       # the cabinet's position in the group (0x501088)
    body: int                           # the own car's body list (+0x14)
    speed: int                          # the own car's speed (+0x18, s32)
    lists: tuple[int, int, int, int]    # the own car's detail lists
    index: int                          # the other cabinet's car's struct index, 0 when none
    other_body: int
    other_speed: int
    other_lists: tuple[int, int, int, int]
    field_near: int                     # +0x80 of the first struct whose ident is IN_GAME (no cabinet's), 0 when none


def parse_cars(path: Path) -> dict[int, CarLine]:
    """{frame: CarLine} from a link_log.lua log's `V` lines (DAYTONA_LINK_CARS; see there). MameError when the log
    has no such line."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 17 and p[0] == "V":
                out[int(p[1])] = CarLine(int(p[2]), int(p[3], 16), int(p[4]), tuple(int(v, 16) for v in p[5:9]),
                                         int(p[9]), int(p[10], 16), int(p[11]), tuple(int(v, 16) for v in p[12:16]),
                                         int(p[16], 16))
    if not out:
        raise MameError(f"{path}: no cars in the log (DAYTONA_LINK_CARS was not set)")
    return out


class Write(NamedTuple):
    """A link_log.lua `W` line (DAYTONA_LINK_WRITES): a word written to the own car's body or detail lists."""
    frame: int
    offset: int                         # in the car struct: 0x14 the body list, 0x74-0x80 the detail lists
    word: int
    ip: int                             # the writing instruction's address


def parse_writes(path: Path) -> list[Write]:
    """[Write] in the log's order from a link_log.lua log's `W` lines (DAYTONA_LINK_WRITES; see there); [] when the
    log has none (no write after DAYTONA_LINK_FROM is a result, not an error)."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 5 and p[0] == "W":
                out.append(Write(int(p[1]), int(p[2], 16), int(p[3], 16), int(p[4], 16)))
    return out


def parse_dump(path: Path) -> dict[int, bytes]:
    """{address: bytes} from a link_log.lua log's `D` lines (DAYTONA_LINK_DUMP: RAM read at one frame's end).
    MameError when the log has no such line."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) == 4 and p[0] == "D":
                out[int(p[2], 16)] = bytes.fromhex(p[3])
    if not out:
        raise MameError(f"{path}: no dump in the log (DAYTONA_LINK_DUMP was not set, or its frame was not reached)")
    return out
