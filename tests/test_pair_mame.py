"""Two linked MAME cabinets (v0.5; dtools/mame/pair.py, docs/spike/2026-12-link.md)."""
import pytest

from dtools.arcade import course as C, dirscreen as D, link as L
from dtools.mame import build as mb, pair
from tests.test_convert_tables import disc  # noqa: F401

_SETS: dict = {}


def _set(romset_zip, disc):  # noqa: F811
    """v0.4's release configuration (the Car Select screen) with the link guard (release_set(car=0, link=True))."""
    key = str(romset_zip)
    if key not in _SETS:
        from dtools.arcade.romset import RomSet
        from dtools.release import release_set
        _SETS[key] = release_set(RomSet.from_zip(romset_zip), disc, car=0, link=True)
    return _SETS[key]

RACE_STATES = (14, 15, 16)
"""The select's states of the race load (tests/test_dirscreen_mame.py: "the race load (states 14-16)")."""


def _reached_race(log) -> bool:
    return any(v[0] == 16 for v in log.values())


@pytest.mark.mame
def test_stock_pair_races(tmp_path, romset_zip):
    """The stock set on two cabinets, both choosing Beginner: the link is on on both from frame 600, the byte at
    0x540027 counts the cabinets in the game (0, then 1 at a cabinet's own coin, 2 once it has seen the other's: by
    frame 655 in the first run, 2 Dec 2026) and both go through the select to the race load."""
    from dtools import config
    a, b = mb.run_set_pair(None, tmp_path, 60, romset_zip, ({"DAYTONA_COURSE": "0"}, {"DAYTONA_COURSE": "0"}),
                           mame=config.custom_mame() or "mame")
    for name, out in zip(pair.NAMES, (a, b)):
        log = pair.parse_link(out["link"])
        late = {f: v for f, v in log.items() if f >= 600}
        assert late and {v[4] for v in late.values()} == {1}, name          # the link is on
        assert {v[3] for f, v in late.items() if f >= 700} == {2}, name     # two cabinets in the game
        assert {v[3] for v in log.values()} <= {0, 1, 2}, name
        assert _reached_race(log), (name, sorted({v[0] for v in log.values()}))


NEVER = "1000000"
PLAY = {"DAYTONA_ROW": "8", "DAYTONA_ENTRY": "3"}
IDLE = {"DAYTONA_COIN_AT": NEVER, "DAYTONA_STEPS": "none"}
FACTS = {"stock_both": (None, {"DAYTONA_COURSE": "0"}, {"DAYTONA_COURSE": "0"}, (2, 2)),
         "v04_both": ("set", PLAY, PLAY, (2, 2)),
         "v04_master_only": ("set", PLAY, IDLE, (1, None)),
         "v04_slave_only": ("set", IDLE, PLAY, (None, 1))}


def _link_env(env, spare=L.FREE):
    """`env` with the log's options: the count of non-zero bytes at `spare` (link.FREE on the patched set, whose
    three choice bytes are in use; link.SPARE on the stock one) and the choices' lines."""
    return {**env, "DAYTONA_LINK_SPARE": ",".join(f"{o:x}" for o in spare),
            "DAYTONA_LINK_CAR_ADDR": f"{C.CAR_CHOICE_RAM:x}", "DAYTONA_LINK_CHOICES": "1"}


@pytest.mark.mame
@pytest.mark.parametrize("mode", sorted(FACTS))
def test_link_facts(mode, tmp_path, romset_zip, request):
    """The trace's two facts the later stages build on, per mode: link.SPARE's bytes (on the patched set link.FREE,
    the ones the patch does not use) stay 0 in this cabinet's record and every received one through the select and 40 s of race; link.IN_GAME from the select's state 7 on
    is 2 on both cabinets when both play and 1 on a cabinet that plays while the other stays in the attract mode
    (which never leaves state 0, and shows 1 itself while the partner's game takes entries, then 0 again)."""
    from dtools import config
    which, ea, eb, want = FACTS[mode]
    rs = _set(romset_zip, request.getfixturevalue("disc")) if which else None
    spare = L.FREE if which else L.SPARE
    outs = mb.run_set_pair(rs, tmp_path, 60, romset_zip, (_link_env(ea, spare), _link_env(eb, spare)),
                           mame=config.custom_mame())
    for name, out, n in zip(pair.NAMES, outs, want):
        assert pair.spare_seen(out["link"]) == 0, name
        log = pair.parse_link(out["link"])
        if n is None:                               # free: the partner's count while its game takes entries, then 0
            assert {v[0] for v in log.values()} == {0}, name
            assert {v[3] for v in log.values()} == {0, 1} and log[max(log)][3] == 0, name
            continue
        first = min(f for f, v in log.items() if v[0] >= 7)
        assert {v[3] for f, v in log.items() if f >= first} == {n}, name


ATTRACT_STEPS = {"DAYTONA_STEPS": "760,1800,1950,2100", "DAYTONA_GAS_FROM": "2500"}
"""The course at 760; Course Direction runs from frame 1735, Car Select from 1837, Mission Select from 1986
(measured 2 Dec 2026 on v0.4's set, the partner in the attract mode); the race gas held back until after them."""
SCREENS = (17, 18, 19, 20, 21, 22)
"""Course Direction's and Car Select's states (dirscreen.STATE_*, carscreen.STATE_*)."""


def _order(log, first: int = 1) -> list[int]:
    """The select's states in the order the log goes through them, from the first frame at state `first`."""
    out = []
    for f in sorted(log):
        s = log[f][0]
        if (out or s == first) and (not out or out[-1] != s):
            out.append(s)
    return out


@pytest.mark.mame
@pytest.mark.parametrize("entry", [0, 3])
def test_linked_screens_agree(entry, tmp_path, romset_zip, disc):  # noqa: F811
    """Both cabinets in the game: both show Course Direction (stage 4) and Car Select (stage 2; the default gas
    presses confirm NORMAL and the Hornet), both go through the same states in the same order to the race load, with
    the same course id and the Hornet. (The frames differ: the stock select is not frame-locked,
    docs/spike/2026-12-link.md.)"""
    from dtools import config
    env = _link_env({"DAYTONA_ROW": "8", "DAYTONA_ENTRY": str(entry)})
    outs = mb.run_set_pair(_set(romset_zip, disc), tmp_path, 60, romset_zip, (env, dict(env)),
                           mame=config.custom_mame())
    logs = [pair.parse_link(o["link"]) for o in outs]
    for name, log in zip(pair.NAMES, logs):
        assert {v[0] for v in log.values()} & set(SCREENS) == set(SCREENS), name
        assert 16 in {v[0] for v in log.values()}, name
        last = log[max(log)]
        assert (last[1], last[5]) == (entry, 0), (name, last)
    assert _order(logs[0]) == _order(logs[1])


@pytest.mark.mame
@pytest.mark.parametrize("who", [0, 1], ids=["master", "slave"])
def test_partner_in_attract(who, tmp_path, romset_zip, disc):  # noqa: F811
    """One cabinet plays while the other stays in the attract mode: the player gets the lone path (both screens,
    in order, then Mission Select and the race load) and the other never leaves state 0. A cabinet with a free
    partner on the ring stays at "accepting entries from other cars" until about frame 1700 (900 alone; seen on
    v0.4's set, not run on the stock one), so the gas presses come after that (ATTRACT_STEPS)."""
    from dtools import config
    play = _link_env({**PLAY, **ATTRACT_STEPS})
    envs = [_link_env(IDLE), _link_env(IDLE)]
    envs[who] = play
    outs = mb.run_set_pair(_set(romset_zip, disc), tmp_path, 70, romset_zip, tuple(envs), mame=config.custom_mame())
    logs = [pair.parse_link(o["link"]) for o in outs]
    order = _order(logs[who])
    assert [s for s in order if s in SCREENS] == list(SCREENS), order
    assert order.index(22) < order.index(9) < order.index(16), order
    assert {v[0] for v in logs[1 - who].values()} == {0}


def _select_states(path) -> dict:
    """{frame: (state, course id)} of a select_log.lua log's F lines."""
    out = {}
    for line in open(path):
        f = line.split()
        if f and f[0] == "F":
            out[int(f[1])] = (int(f[2], 16), int(f[5], 16))
    return out


@pytest.mark.mame
def test_lone_cabinet_unchanged(tmp_path, romset_zip, disc):  # noqa: F811
    """One MAME alone on its default TWIN setting (the link on, nobody else on the ring): the set with the link
    guard goes through the select frame for frame as v0.4's (release_set(car=0), the pinned build): both screens,
    REVERSE chosen, the car stepped once, the reverse course id at the race load."""
    from dtools import config
    from dtools.arcade.romset import RomSet
    from dtools.release import release_set
    env = {"DAYTONA_ROW": "8", "DAYTONA_ENTRY": "3", "DAYTONA_DIRECTION": "reverse", "DAYTONA_CAR": "step",
           "DAYTONA_SNAPS": "0", "DAYTONA_SELECT_TO": "2400"}
    logs = {}
    for name, rs in (("v04", release_set(RomSet.from_zip(romset_zip), disc, car=0)), ("link", _set(romset_zip, disc))):
        wd = tmp_path / name
        wd.mkdir()
        log = wd / "select.txt"
        mb.run_set(rs, wd, 45, romset_zip, {**env, "DAYTONA_SELECT_LOG": str(log)}, mame=config.custom_mame())
        logs[name] = _select_states(log)
    states = {v[0] for v in logs["v04"].values()}
    assert set(SCREENS) <= states and 16 in states, sorted(states)
    assert logs["v04"][max(logs["v04"])][1] == 3 + 8
    assert logs["link"] == logs["v04"]


POKE_AT = 2600
"""Both cabinets are in the race (state 16) by this frame when both play (Car Select since stage 2, Course
Direction before it since stage 4: the default gas presses confirm both screens)."""


def _seq(log, side: int, lo: int = 0) -> list:
    """The triples of one side of a C log (0 own, 1 the other cabinet's) in order, repeats dropped."""
    out = []
    for f in sorted(log):
        if f >= lo and (not out or out[-1] != log[f][side]):
            out.append(log[f][side])
    return out


HELD = 30
"""A triple a cabinet's log shows on this many frames or more has to show in the other cabinet's copy."""


def _follows(sender, receiver) -> list:
    """What is wrong in the receiver's copy of the sender's three bytes, as a list (empty: nothing found).

    The two cabinets' frame counts are not one clock (they drift apart by some 250 frames by the race), and a log
    reads at the frame's end while the record leaves in the frame's middle, so frames cannot be matched. Checked
    instead: every car and direction received is one the sender logged, every state is a state of the select, the
    triples both logs show come in the sender's order, and every triple the sender logged on HELD frames or more was
    received (("missing", triple) otherwise). A value late by some frames, or wrong for less than a logged frame,
    is not caught."""
    sent = _seq(sender, 0)
    got = _seq(receiver, 1)
    bad = [t for t in got if t[:2] not in {u[:2] for u in sent} or not 0 <= t[2] <= 22]
    at = 0
    for t in (t for t in got if t in sent):
        if t not in sent[at:]:
            bad.append(t)
        else:
            at = sent.index(t, at)
    held = {}
    for v in sender.values():
        held[v[0]] = held.get(v[0], 0) + 1
    return bad + [("missing", t) for t in sent if held[t] >= HELD and t not in got and ("missing", t) not in bad]


def test_follows_needs_arrival():
    """_follows reports what never arrived and what arrived wrong: a receiver whose copy stays (0, 0, 0), a triple
    the sender held for 30 frames or more that the receiver never shows, and a car the sender never sent."""
    sender = {f: ((0, 0, 1) if f < 100 else (3, 1, 16), (0, 0, 0)) for f in range(200)}
    ok = {f: ((0, 0, 0), (0, 0, 1) if f < 110 else (3, 1, 16)) for f in range(200)}
    assert _follows(sender, ok) == []
    assert _follows(sender, {f: ((0, 0, 0), (0, 0, 0)) for f in range(200)})
    assert _follows(sender, {f: ((0, 0, 0), (0, 0, 1)) for f in range(200)}) == [("missing", (3, 1, 16))]
    assert _follows(sender, {f: ((0, 0, 0), (0, 0, 1) if f < 110 else (2, 1, 16)) for f in range(200)})


def _poke(*pairs):
    return {"DAYTONA_LINK_POKE": ",".join(f"{POKE_AT}:{a:x}:{v}" for a, v in pairs)}


@pytest.mark.mame
@pytest.mark.parametrize("mode", ["both", "master_only"])
def test_choices_cross(mode, tmp_path, romset_zip, disc):  # noqa: F811
    """Each cabinet's three bytes reach the other. both: the two play (both screens, NORMAL and the Hornet), the
    master's car and direction RAM are poked to 3 and 1 and the slave's car to 2 at POKE_AT, in the race: each
    cabinet's copy of the other ends as (3, 1, 16) / (2, 0, 16). master_only: the master plays through both screens
    while the slave stays in the attract mode: the slave's copy goes through states 18-22 in order (17 lasts one
    frame and does not always show in the other's log) and ends as the master's own triple; the slave's own bytes are
    (0, 0, 0) on every frame."""
    from dtools import config
    if mode == "both":
        envs = (_link_env({**PLAY, **_poke((C.CAR_CHOICE_RAM, 3), (D.CHOICE, 1))}),
                _link_env({**PLAY, **_poke((C.CAR_CHOICE_RAM, 2))}))
    else:
        envs = (_link_env({**PLAY, **ATTRACT_STEPS}), _link_env(IDLE))
    outs = mb.run_set_pair(_set(romset_zip, disc), tmp_path, 70, romset_zip, envs, mame=config.custom_mame())
    m, s = (pair.parse_choices(o["link"]) for o in outs)
    assert not _follows(m, s) and not _follows(s, m), (_follows(m, s)[:5], _follows(s, m)[:5])
    if mode == "both":
        for log in (m, s):                              # a playing cabinet's select states are sent as they are
            assert set(range(1, 8)) <= {v[0][2] for v in log.values()}
        assert s[max(s)][1] == (3, 1, 16) == m[max(m)][0]
        assert m[max(m)][1] == (2, 0, 16) == s[max(s)][0]
    else:
        seen = [st for st in _order({f: (v[1][2],) for f, v in s.items()}, first=1) if st in SCREENS[1:]]
        assert seen == list(SCREENS[1:]), seen
        assert s[max(s)][1] == m[max(m)][0] and m[max(m)][0][2] == 16
        assert {v[0] for v in s.values()} == {(0, 0, 0)}


@pytest.mark.mame
def test_choices_zero_before_the_screens(tmp_path, romset_zip, disc):  # noqa: F811
    """A car and a direction in RAM before the screens (the direction poked at frame 640, the car at 640, 800 and
    940; the coin is at 600 and the select stays below state 8 to about frame 960) are not sent: on every frame the
    select's state is below 8 the cabinet sends car 0 and direction 0, and the direction's RAM byte is cleared. The
    car's RAM byte is cleared at state 7 in every game (carscreen's car7), so the car is poked again at POKE_AT: the
    race's bytes end as (4, 0, 16), the car sent, the direction gone."""
    from dtools import config
    env = _link_env({**PLAY, "DAYTONA_LINK_POKE": ",".join(
        [f"640:{D.CHOICE:x}:1"] + [f"{f}:{C.CAR_CHOICE_RAM:x}:4" for f in (640, 800, 940, POKE_AT)])})
    outs = mb.run_set_pair(_set(romset_zip, disc), tmp_path, 60, romset_zip, (env, _link_env(PLAY)),
                           mame=config.custom_mame())
    m = pair.parse_choices(outs[0]["link"])
    early = {v[0][:2] for f, v in m.items() if f >= 645 and v[0][2] < 8}
    assert early == {(0, 0)}, early
    assert m[max(m)][0] == (4, 0, 16)


def _back_in_attract(m, s, in_game) -> None:
    """The asserts of test_choices_zero_back_in_attract over the master's and the slave's C logs and the master's
    last count of cabinets in the game."""
    assert (0, 1, 16) in {v[0] for v in m.values()}             # the game was played, REVERSE in RAM
    assert in_game == 0                                         # and is over
    assert m[max(m)][0] == (0, 0, 0), m[max(m)][0]
    assert s[max(s)][1] == (0, 0, 0), s[max(s)][1]


@pytest.mark.mame
def test_choices_zero_back_in_attract(tmp_path, romset_zip, disc):  # noqa: F811
    """A cabinet back in the attract mode after its game sends three zeros again, though the select's state byte
    stays at 16 and its direction's RAM byte keeps the game's value: the master plays alone (direction poked to 1 in
    the race at frame 2600), its game ends near frame 12950 (measured 2 Dec 2026) and the run goes on to 13800."""
    from dtools import config
    env = _link_env({**PLAY, **ATTRACT_STEPS, "DAYTONA_LINK_POKE": f"2600:{D.CHOICE:x}:1"})
    outs = mb.run_set_pair(_set(romset_zip, disc), tmp_path, 230, romset_zip, (env, _link_env(IDLE)),
                           mame=config.custom_mame())
    m, s = (pair.parse_choices(o["link"]) for o in outs)
    link = pair.parse_link(outs[0]["link"])
    _back_in_attract(m, s, link[max(link)][3])


# --- stage 2: Car Select on both cabinets --------------------------------------------------------------------------

ENTRY_WHEEL = "0:95,645:119"
"""DAYTONA_WHEEL_SCRIPT's start for entry 3 of the row of eight: its paddle, 119, lies in the centre band, which the
select ignores until the wheel has left it, so entry 2's paddle (95) is held first (autoplay.lua's LEAD_8; the
select opens at frame 615). 119 is in the Car Select's centre band too (the Hornet)."""
CAR_PADDLE = {0: 128, 1: 160, 2: 172, 3: 190, 4: 250}
"""The paddle held on Car Select for each car (tests/test_cars_mame.py PADDLE)."""
DUMP_AT = 3800
"""A frame in the race on both cabinets in every mode below (the race's set-up, which copies the row, is by about
frame 3400 in the slowest, one_idle, since stage 4 put Course Direction first and its wait holds past the own timer
while the other chooses: out/link/s4fix)."""


ENTRY_WHEELS = {3: ENTRY_WHEEL, 0: "0:33"}
"""DAYTONA_WHEEL_SCRIPT's start per entry of the row of eight: entry 3 as ENTRY_WHEEL; entry 0 (Three Seven Speedway,
an arcade course: its cap is course.OBC) is outside the centre band and needs no lead (autoplay.lua ENTRY_WHEEL_8)."""


CAR_STEP = 1400
"""The gas on Car Select when both cabinets confirmed Course Direction by frame 1250: each is on Car Select by
about 1300 of its own count (stage 4: Course Direction first, from about frame 930-1030; Car Select some 33 frames
after the later of the two confirms, out/link/r7/split)."""


def _picker(car: int, step, seconds_gas: int = 2400, entry: int = 3, reverse_at: int | None = None) -> dict:
    """A cabinet that picks entry `entry` at 760, holds `car`'s paddle from frame 900 and presses the gas on Course
    Direction and Car Select: `step` None never (both screens end on their timers), a frame the direction screen's
    press with CAR_STEP Car Select's, or (direction's, Car Select's: a frame, frames as "f,f,...", or None). Any car's paddle held from 900 gives
    NORMAL (the screen opens later: the Hornet's 128 is at centre, so not right; the others never at centre on it, so
    never armed); `reverse_at`: 128 held from 900 and `car`'s paddle from that frame (on the screen, before its
    press: REVERSE when right of CHOOSE_AT, any Dreamcast car but the Grasshopper's 160 is far enough). With the
    cars' and choices' lines and the handling row's and the polygon cap's RAM dumped in the race."""
    if step is None:
        steps = "760"
    else:
        dir_step, car_step = step if isinstance(step, tuple) else (step, CAR_STEP)
        steps = f"760,{dir_step}" + (f",{car_step}" if car_step else "")
    wheel = (f"{ENTRY_WHEELS[entry]},900:{CAR_PADDLE[0]},{reverse_at}:{CAR_PADDLE[car]}" if reverse_at
             else f"{ENTRY_WHEELS[entry]},900:{CAR_PADDLE[car]}")
    return {**_link_env({**PLAY, "DAYTONA_ENTRY": str(entry), "DAYTONA_STEPS": steps,
                         "DAYTONA_GAS_FROM": str(seconds_gas), "DAYTONA_WHEEL_SCRIPT": wheel}),
            "DAYTONA_LINK_CARS": "1",
            "DAYTONA_LINK_DUMP": f"{DUMP_AT}:{C.CAR_GEARS_RAM:x}:{4 * C.CAR_HANDLING_WORDS},"
                                 f"{DUMP_AT}:{C.POLYGON_CAP_RAM:x}:4"}


def _count(log, state: int) -> int:
    return sum(1 for v in log.values() if v[0] == state)


CAR_MODES = {"both_pick": ((2, 1250), (4, 1150), 70), "slave_picks": ((0, 1250), (3, 1150), 70),
             "one_idle": ((2, 1100), (0, None), 85),
             "idle_on_car": ((2, (1100, "1250,1350,1450,1550")), (0, (1150, None)), 85),
             "hornets": ((0, 1250), (0, 1150), 70),
             "same_car": ((4, 1250), (4, 1150), 70), "timeout_on_car": ((2, 1100), (3, None), 85),
             "arcade_course": ((0, 1250), (3, 1150), 70, 0), "hornets_arcade": ((0, 1250), (0, 1150), 70, 0)}
"""mode -> (the master's (car, _picker's step), the slave's, seconds[, the entry, 3 when not given]). Measured 2
Dec 2026 (out/link/r4): both cabinets are on the first patched screen from frame 930 to 1030 of their own count
(the entries' wait varies; Course Direction since stage 4, then Car Select); a screen's timer ends 640 frames later
and the gas counts from 16 frames in. one_idle: the slave never presses the gas, so the master waits on Course
Direction's hold (stage 4) and both end Car Select on their timers; idle_on_car: the slave confirms Course Direction
but not Car Select, so the master waits on Car Select's hold (stage 2's wait). The master presses the gas every 100
frames from 1250 to 1550: its Car Select opens when it sees the slave's confirm, between about 1190 and 1480 of its
count (the two counts drifted 320 frames apart by then in out/link/s4gates, where one press at 1250 fell in the
direction screen's hold and both Car Selects ended on their timers together). timeout_on_car: the
slave holds the Lightning's paddle and never presses the gas; the choice follows the wheel, so it races the
Lightning (out/link/r6/timeout). arcade_course: slave_picks on Three Seven Speedway, whose own cap is course.OBC,
so the cap's rule shows there (Desert City's own cap is build.POLYGON_CAP already); hornets_arcade: two Hornets
there, the course's own cap and the arcade's field."""
COURSE_OF_ENTRY = {3: 3, 0: 0}
CAR_GAS = {"one_idle": 3400, "timeout_on_car": 3400}
"""The frame each cabinet's gas is held from, where not 2400: in one_idle the master's Car Select opens only when it
sees the idle slave's Course Direction end (the direction wait holds past its own timer while the other chooses),
2177 in out/link/s4fix, and the held gas ends the wheel script there: the paddle swept back through the
Grasshopper's band and the gas confirmed it (2403). timeout_on_car's slave idles on Course Direction too (2009 in the
full suite of 4 Dec 2026, the same Grasshopper at 2403). From 3400 the gas falls in Mission Select or later."""


def _whole_lists(rs) -> dict[int, int]:
    """choice -> the car's whole list (build.car_entry(...).whole), for the Dreamcast cars."""
    from dtools.convert import build
    return {k: build.car_entry(rs, k).whole for k in range(1, C.CAR_CHOICES)}


def _field_rows(rs) -> set:
    """The near lists of the Dreamcast field (build.field_lists' first word, every car index)."""
    from dtools.convert import build
    return {build.field_lists(rs, n)[0] for n in range(1, build.FIELD_ROWS)}


def _arcade_near(rs) -> set:
    """The arcade's own opponents' near lists: every spawn record's word 2 (car +0x80) but the player's, both spawn
    tables (shared by every course: build's module docstring)."""
    e = C.course_table(rs)[0]
    return {s.objects[2] for table in (0, 1) for n, s in enumerate(C.start_grid(rs, e, table)) if n}


def _set_up(car: dict) -> int:
    """The race's set-up on this cabinet: the frame after the last one (past 1500) whose other struct's lists are 0
    (the set-up clears the struct for one frame; on a cabinet whose struct was never used they are 0 up to then).
    Before it the struct holds the game's defaults (speed 270 from the attract mode on), and 270 can be a race speed
    on a rolling start, so the speed marks nothing (out/link/s3gates)."""
    return 1 + max(f for f, v in car.items() if f > 1500 and v.other_lists[0] == 0)


def _arrived(car: dict) -> int:
    """The first frame the other cabinet's car is in this cabinet's race: its lists change from the set-up's (the
    Hornet's) then; when they never do (a Hornet picked), its speed changes from the set-up's, the game's default
    (260 on the master in out/link/s4gates one_idle, held 460 frames until the slave's own set-up put its car on the
    grid at 0). On the master the slave's car comes some 330-800 frames after the set-up (a timeout the latest), on
    the slave the master's at once (stock link start-up, out/link/r6/timeout, out/link/s3gates)."""
    start = _set_up(car)
    changed = [f for f, v in car.items() if f >= start and v.other_lists != car[start].other_lists]
    if not changed:
        changed = [f for f, v in car.items() if f >= start and v.other_speed != car[start].other_speed]
    return min(changed) if changed else start


@pytest.mark.mame
@pytest.mark.parametrize("mode", sorted(CAR_MODES))
def test_linked_car_select(mode, tmp_path, romset_zip, disc):  # noqa: F811
    """Two cabinets in one game each show Course Direction (stage 4; NORMAL here) and Car Select and race their own
    player's car: each
    ends with its own pick in its choice bytes and the other's pick in its copy; its own car's body list is its row
    of the cars' table (the Hornet: no row's) and its handling in RAM is that car's row; the other cabinet's car on
    its screen carries the other's body list (the game sends it with the car); both reach the race on the same
    course. one_idle: the cabinet that confirmed waits in Course Direction's hold until the idle one's timer ends or
    its own does, and the idle one races the Hornet; idle_on_car: the same in Car Select's hold.

    Stage 3: from the frame the other's car arrives (_arrived) to the run's end, the other's four detail lists on
    each cabinet are the other's whole list when it picked a Dreamcast car (the sender puts it there in a linked
    game), and none of the cars' rows or whole lists when it picked the Hornet; the field's first car and the polygon
    cap are equal on both cabinets, the Dreamcast's field and build.POLYGON_CAP when either picked a Dreamcast car,
    else the arcade's field and the course's own cap; the other car's top speed as seen (from its arrival) equals the
    other cabinet's own (from its set-up) on Desert City's standing start (each cabinet drives only its own car); not
    on the arcade course's rolling start, where the master shows the slave's car above anything the slave drove (315
    against 307, out/link/s3gates: the stock link moves it there, in the notes)."""
    import struct
    from dtools import config
    from dtools.convert import build
    (ca, sa), (cb, sb), seconds, *rest = CAR_MODES[mode]
    entry = rest[0] if rest else 3
    gas = CAR_GAS.get(mode, 2400)
    rs = _set(romset_zip, disc)
    outs = mb.run_set_pair(rs, tmp_path, seconds, romset_zip, (_picker(ca, sa, gas, entry=entry),
                                                               _picker(cb, sb, gas, entry=entry)),
                           mame=config.custom_mame())
    rows = [struct.unpack("<I", rs.read_i960(C.CAR_TABLE_ADDR + 16 * k, 4))[0] for k in range(1, C.CAR_CHOICES)]
    links = [pair.parse_link(o["link"]) for o in outs]
    picks = [pair.parse_choices(o["link"]) for o in outs]
    cars = [pair.parse_cars(o["link"]) for o in outs]
    wholes = _whole_lists(rs)
    bodies = []
    for name, out, link, pick, car, own, other in zip(pair.NAMES, outs, links, picks, cars, (ca, cb), (cb, ca)):
        states = {v[0] for v in link.values()}
        assert states & set(SCREENS) == set(SCREENS) and 16 in states, (name, sorted(states))
        assert pick[max(pick)] == ((own, 0, 16), (other, 0, 16)), (name, pick[max(pick)])
        last = car[max(car)]
        position, body, index, other_body = last.position, last.body, last.index, last.other_body
        assert position in (0, 1) and index > 0, (name, last)     # the host is whoever coined first
        assert (body == rows[own - 1]) if own else (body not in rows), (name, hex(body))
        # stage 3: the receiver's +0x14 is the list it last drew the other car with, its body or one of its detail
        # lists (the whole list in a linked game: out/link/s3gates, the word flips between the two)
        assert (other_body in (rows[other - 1], wholes[other])) if other else (other_body not in rows), \
            (name, hex(other_body))
        ram = pair.parse_dump(out["link"])[C.CAR_GEARS_RAM]
        assert ram == rs.read_i960(C.CAR_HANDLING_ADDR + 32 * own, len(ram)), name
        bodies.append(body)
    course = COURSE_OF_ENTRY[entry]
    assert links[0][max(links[0])][1] == links[1][max(links[1])][1] == course
    assert {c[max(c)].position for c in cars} == {0, 1}
    # stage 3: the other's car, the field and the cap
    dc_field, arcade = _field_rows(rs), _arcade_near(rs)
    either = bool(ca or cb)
    fields, caps = [], []
    for name, out, car, other_car, other in zip(pair.NAMES, outs, cars, cars[::-1], (cb, ca)):
        come = _arrived(car)
        seen = {v.other_lists for f, v in car.items() if f >= come}
        if other:
            assert seen == {(wholes[other],) * 4}, (name, sorted(seen)[:3])
        else:
            assert not {x for t in seen for x in t} & (set(rows) | set(wholes.values())), (name, sorted(seen)[:3])
        field = car[max(car)].field_near
        assert field in (dc_field if either else arcade), (name, hex(field))
        fields.append(field)
        caps.append(struct.unpack("<I", pair.parse_dump(out["link"])[C.POLYGON_CAP_RAM])[0])
        if entry == 3:      # a standing start; on the rolling start the stock link moves the other car itself
            assert _speed_came(car, other_car, come), name
    assert fields[0] == fields[1], [hex(f) for f in fields]
    assert caps[0] == caps[1] == (build.POLYGON_CAP if either else C.polygon_cap(rs, course)), caps
    if mode in ("one_idle", "idle_on_car"):
        # the master confirmed at 1100 (one_idle: Course Direction, begun between 930 and 1030) or at its first
        # press on Car Select (idle_on_car, 1250-1550): it waits for the idle slave until the slave's timer ends or its own does
        # (the two screens do not begin together), 400 frames or more
        hold = 19 if mode == "one_idle" else 22
        assert _count(links[0], hold) > 400, _count(links[0], hold)
        assert _count(links[1], hold) <= D.HOLD_FRAMES + 2              # the idle one's timer ended: no wait


@pytest.mark.mame
@pytest.mark.xfail(strict=False, reason="both cabinets can stay on the race load (state 16) to the run's end; the stock "
                   "set does the same in this scenario (4 Dec 2026), so the stock link or MAME's comm emulation, not "
                   "the patch")
def test_car_select_separate_games(tmp_path, romset_zip, disc):  # noqa: F811
    """A cabinet that coins after the other's entries closed (frame 1800: the master is on Course Direction) gets a
    game of its own: each counts one cabinet in its game, each shows both screens as alone, and the master does not
    wait for it on Course Direction or Car Select (each hold lasts the hold's frames; stage 4 for Course Direction's,
    whose linked branch must not take a partner in a game of its own for a partner). Stage 3: the slave holds the Unicorn's paddle from
    frame 2000 (its course picked at 1960) and its gas from 2900, so its Car Select (from about 2200) ends on its
    timer with the Unicorn (the gas's default, coin + 700, ends the wheel script on the screen: the Falcon), and races
    it, and the master, whose partner on the ring sends the Unicorn
    in a game the master is not in, keeps the arcade's field and, on Three Seven Speedway (entry 0: the master's
    cap read in its race, when its link.OTHER_CAR holds the slave's pick), the course's own cap (link.OTHER_CAR counts
    only with two cabinets in the game; the field is decided at the master's set-up, before the slave's pick
    arrives, so tests/test_car_hook.py test_link_field_and_cap_follow_rule pins the field's rule)."""
    import struct
    from dtools import config
    rs = _set(romset_zip, disc)
    cars = {"DAYTONA_LINK_CARS": "1", "DAYTONA_LINK_DUMP": f"{DUMP_AT}:{C.POLYGON_CAP_RAM:x}:4"}
    envs = (_link_env({**PLAY, **ATTRACT_STEPS, "DAYTONA_ENTRY": "0", **cars}),
            _link_env({**PLAY, "DAYTONA_COIN_AT": "1800", "DAYTONA_WHEEL_SCRIPT": f"0:95,1845:119,2000:{CAR_PADDLE[4]}",
                       "DAYTONA_GAS_FROM": "2900", **cars}))
    outs = mb.run_set_pair(rs, tmp_path, 75, romset_zip, envs, mame=config.custom_mame())
    links = [pair.parse_link(o["link"]) for o in outs]
    for name, link in zip(pair.NAMES, links):
        assert max(v[3] for v in link.values()) == 1, name
        assert {18, 19, 21} <= {v[0] for v in link.values()}, name
    assert D.HOLD_FRAMES - 2 <= _count(links[0], 22) <= D.HOLD_FRAMES + 2, _count(links[0], 22)
    assert D.HOLD_FRAMES - 2 <= _count(links[0], 19) <= D.HOLD_FRAMES + 2, _count(links[0], 19)   # stage 4
    master, slave = (pair.parse_cars(o["link"]) for o in outs)
    assert slave[max(slave)].body == build_row(rs, 4), hex(slave[max(slave)].body)
    assert master[max(master)].field_near in _arcade_near(rs), hex(master[max(master)].field_near)
    cap = struct.unpack("<I", pair.parse_dump(outs[0]["link"])[C.POLYGON_CAP_RAM])[0]
    assert cap == C.polygon_cap(rs, 0) == C.OBC


def build_row(rs, car: int) -> int:
    """Car `car`'s body list (its row of the cars' table)."""
    import struct
    return struct.unpack("<I", rs.read_i960(C.CAR_TABLE_ADDR + 16 * car, 4))[0]


@pytest.mark.mame
def test_lone_game_after_linked(tmp_path, romset_zip, disc):  # noqa: F811
    """After a linked game (the master in the Falcon, the default gas press confirming it) the master coins again
    alone at frame 14000: the game's end is near 13000 (measured), and the second game is the lone path: Course
    Direction is shown again (from about frame 15140: a cabinet with a free partner on the ring takes entries for
    some 1100 frames), with the choice back at the Hornet."""
    from dtools import config
    first = _link_env({**PLAY, "DAYTONA_WHEEL_SCRIPT": f"{ENTRY_WHEEL},900:{CAR_PADDLE[2]}",
                       "DAYTONA_GAS_FROM": "2400", "DAYTONA_SECOND": "3:14000"})   # the script holds to the gas
    outs = mb.run_set_pair(_set(romset_zip, disc), tmp_path, 275, romset_zip, (first, _link_env(PLAY)),
                           mame=config.custom_mame())
    link = pair.parse_link(outs[0]["link"])
    pick = pair.parse_choices(outs[0]["link"])
    assert (2, 0, 16) in {v[0] for f, v in pick.items() if f < 14000}           # the first game: the Falcon
    second = {f: v for f, v in link.items() if f >= 14000}
    assert max(v[3] for v in second.values()) == 1
    on_dir = [f for f, v in second.items() if v[0] == 18]
    assert on_dir and {second[f][5] for f in on_dir} == {0}, "no Course Direction, or a car left chosen"
    assert {pick[f][0][0] for f in on_dir} == {0}


# --- stage 4: Course Direction on both cabinets --------------------------------------------------------------------

DIR_MODES = {"both_normal": ((0, 1250, None), (0, 1150, None)), "both_reverse": ((4, 1250, 1190), (4, 1150, 1090)),
             "split_master": ((4, 1250, 1190), (0, 1150, None)), "split_slave": ((0, 1250, None), (4, 1150, 1090)),
             "one_idle": ((4, 1100, 1040), (0, None, None))}
"""mode -> each cabinet's (car, gas frame on Course Direction or None for none at all, the frame its paddle moves
right or None for NORMAL), entry 3 (course id 3, reverse 11). The direction screens open from about frame 930 to
1030 (out/link/r7: 994 on the master, 930 on the slave); the paddle at 128 from 900 is at centre there, so a move
right from `reverse_at` makes REVERSE before the press; Car Select's press at CAR_STEP."""
DIR_COURSE = 3


def _speed_came(car: dict, other_car: dict, come: int) -> bool:
    """Whether this cabinet's copy of the other's speed (parse_cars, from frame `come`) rose to the other's top since
    its race set-up, or to within 2 of it: one of the other's own speeds on the way. The two MAMEs drift apart under
    load (about 850 frames in the full suite of 4 Dec 2026, pytest-14), so a log can end with its copy still trailing
    the other's last climb (114 of 115 in same_car, 159 of 160 in one_idle, the other flat at its top for 850 frames
    of its own count); a lost copy (the Hornet placeholder's 270 or 0) still fails."""
    speeds = {v.speed for f, v in other_car.items() if f >= _set_up(other_car)}
    top, copy = max(speeds), max(v.other_speed for f, v in car.items() if f >= come)
    return copy in speeds and top - 2 <= copy <= top


def _left_after_other(pick: dict, hold: int) -> bool:
    """Whether this cabinet (a C log, parse_choices) left its hold `hold` only once its copy of the other's state read
    `hold` or past (the plan's one_idle assert; the final review found the master leaving at its own timer with the
    slave at 18, out/link/s4gates)."""
    left = min(f for f, v in pick.items() if v[0][2] == hold + 1)
    return pick[left][1][2] >= hold or pick[left][1][2] in range(8, 17)


@pytest.mark.mame
@pytest.mark.parametrize("mode", sorted(DIR_MODES))
def test_linked_direction(mode, tmp_path, romset_zip, disc):  # noqa: F811
    """Two cabinets in one game both show Course Direction then Car Select (17 to 22 on both); each sends its
    direction, and the other's copy ends as that choice; the race is the reverse (id + 8) on both only when both
    chose REVERSE, and the course id at the race is the same on both (the host's: the guest copies it every frame).
    one_idle: the master confirms REVERSE early and the slave touches nothing: the master waits in the direction
    screen's hold until the slave's timer ends (or its own), the slave's timer end takes NORMAL (and leaves the timer
    at 1: neither starts the race from the screen, both reach Car Select), and the race is the normal course."""
    from dtools import config
    (ca, sa, ra), (cb, sb, rb) = DIR_MODES[mode]
    rs = _set(romset_zip, disc)
    envs = (_picker(ca, sa, reverse_at=ra), _picker(cb, sb, reverse_at=rb))
    outs = mb.run_set_pair(rs, tmp_path, 85 if mode == "one_idle" else 70, romset_zip, envs,
                           mame=config.custom_mame())
    links = [pair.parse_link(o["link"]) for o in outs]
    picks = [pair.parse_choices(o["link"]) for o in outs]
    dirs = (int(bool(ra)), int(bool(rb)))
    for name, link, pick, own, other in zip(pair.NAMES, links, picks, dirs, dirs[::-1]):
        order = _order(link)
        assert [s for s in order if s in SCREENS] == list(SCREENS), (name, order)
        assert 16 in order, (name, order)
        last = pick[max(pick)]
        assert (last[0][1:], last[1][1:]) == ((own, 16), (other, 16)), (name, last)
    reverse = all(dirs)
    ids = [link[max(link)][1] for link in links]
    assert ids == [DIR_COURSE + 8 * reverse] * 2, ids
    if mode == "one_idle":
        assert _count(links[0], 19) > 400, _count(links[0], 19)
        assert _count(links[1], 19) <= D.HOLD_FRAMES + 2
        assert _left_after_other(picks[0], 19), "the master left its hold with the slave still choosing"


@pytest.mark.mame
def test_lone_screens_after_timeout(tmp_path, romset_zip, disc):  # noqa: F811
    """Pascal, 3 Dec 2026 ("Fix it for everyone"): one MAME alone, the gas pressed only for the course: Course
    Direction's timer ends (NORMAL), then Car Select's (the Hornet), then Mission Select's, and the race is the normal
    course: the screens' timers stop at 1, so the main state does not start the race from either screen (v0.4 went
    straight to the race from Course Direction's timeout: docs/follow-ups/v0.5.md, stage 0)."""
    from dtools import config
    log = tmp_path / "select.txt"
    env = {**PLAY, "DAYTONA_STEPS": "760", "DAYTONA_GAS_FROM": "3600", "DAYTONA_SNAPS": "0",
           "DAYTONA_SELECT_LOG": str(log), "DAYTONA_SELECT_TO": "4000"}
    mb.run_set(_set(romset_zip, disc), tmp_path, 70, romset_zip, env, mame=config.custom_mame())
    states = _select_states(log)
    order = _order({f: (v[0],) for f, v in states.items()})
    assert [s for s in order if s in SCREENS] == list(SCREENS), order
    assert order.index(22) < order.index(9) < order.index(16), order
    assert states[max(states)][1] == DIR_COURSE


CRASH_MODES = {"same_car": (4, 4), "mixed": (2, 3)}
"""mode -> (the master's car, the slave's): the Unicorn on both (the heaviest whole list on one screen) and the Falcon
against the Lightning."""
CRASH_AT = (3600, 3400)
"""Each cabinet's frames (its own count) of full lock into the wall on Desert City, twice 600 frames apart, 120
frames each, the autopilot driving between: some 15 s into the race on both (the master's car moves at about 2690
of its count, the slave's at 2450; out/link/vr_check, 7 Dec 2026), at the speed the autopilot reaches there."""
DAMAGE_STORES = range(C.CAR_DAMAGE, C.CAR_DAMAGE_OTHER)
"""The damage routine's first half, whose store of a dented body list to car +0x14 marks a hit (0x17194 in every
hit of out/link/vr_check: the dented Hornet 0x2848c00 or 0x2848b74)."""


@pytest.mark.mame
@pytest.mark.parametrize("mode", sorted(CRASH_MODES))
def test_linked_crash_keeps_cars(mode, tmp_path, romset_zip, disc):  # noqa: F811
    """Virtua Racing's linked bug (its handoff of 7 Dec 2026: a car took another's model, one changed colour after a
    crash) checked on a pair that must crash: each cabinet drives Desert City on the autopilot and steers into the
    wall at CRASH_AT. On each cabinet the damage routine writes a dented body to its own car at least once after the
    race's set-up (the run fails without a hit), and in the same frame the car hook writes the chosen car's body and
    its whole list back; at every frame's end from the set-up the own car holds its row's body and the whole list in
    its four detail lists, and from the other's arrival the other's car holds the other's whole list, through the
    other's hits. The polygon count of the whole frame (every 10th frame from 1800, geo_log.lua) stays under
    build.POLYGON_CAP on both cabinets (13,508 to 13,793 in out/link/vr_check, at the grid, both cars in view)."""
    from dtools import config
    from dtools.arcade import geo, golden as G
    from dtools.convert import build
    from dtools.mame.road import road_file
    ca, cb = CRASH_MODES[mode]
    rs = _set(romset_zip, disc)
    road = road_file(G.decode_course(rs, 3), tmp_path / "road.txt")
    envs = []
    for name, car, step, at in zip(pair.NAMES, (ca, cb), (1250, 1150), CRASH_AT):
        envs.append({**_picker(car, step), "DAYTONA_LINK_WRITES": "1", "DAYTONA_AUTOPILOT": str(road),
                     "DAYTONA_RACE_WHEEL": f"{at}:250,{at + 120}:0,{at + 600}:250,{at + 720}:0",
                     "DAYTONA_GEO_LOG": str(tmp_path / f"geo_{name}.txt"), "DAYTONA_GEO_FROM": "1800",
                     "DAYTONA_GEO_EVERY": "10"})
    outs = mb.run_set_pair(rs, tmp_path, 85, romset_zip, tuple(envs), mame=config.custom_mame())
    hook = range(C.CAR_CODE, C.CAR_CODE + len(C.car_code(link=True)[0].bytes()))
    wholes = _whole_lists(rs)
    cars = [pair.parse_cars(o["link"]) for o in outs]
    ram = geo.PolyRam()
    for name, out, car, own, other in zip(pair.NAMES, outs, cars, (ca, cb), (cb, ca)):
        start = _set_up(car)
        body, whole = build_row(rs, own), wholes[own]
        writes = [w for w in pair.parse_writes(out["link"]) if w.frame >= start]
        hits = sorted({w.frame for w in writes if w.offset == 0x14 and w.ip in DAMAGE_STORES})
        assert hits, (name, "no hit: the damage routine never wrote the own car")
        for f in hits:
            back = [(w.offset, w.word) for w in writes if w.frame == f and w.ip in hook]
            assert (0x14, body) in back and {(o, whole) for o in (0x74, 0x78, 0x7C, 0x80)} <= set(back), (name, f, back)
        ends = {(v.body, v.lists) for f, v in car.items() if f >= start}
        assert ends == {(body, (whole,) * 4)}, (name, sorted(ends)[:3])
        come = _arrived(car)
        assert {v.other_lists for f, v in car.items() if f >= come} == {(wholes[other],) * 4}, name
        frames = list(geo.parse_log(tmp_path / f"geo_{name}.txt"))
        peak = max(geo.count_polygons(geo.walk(words, rs_ // 4), rs, ram) for _, rs_, _, words in frames)
        assert 0 < peak < build.POLYGON_CAP, (name, peak)


NUMBER_MODES = {"hornets": (0, 0), "slave_lightning": (0, 3), "master_falcon": (2, 0)}
"""mode -> (the master's car, the slave's), with dtools twin's car numbers (0 the master, 1 the slave)."""


@pytest.mark.mame
@pytest.mark.parametrize("mode", sorted(NUMBER_MODES))
def test_linked_car_numbers(mode, tmp_path, romset_zip, disc):  # noqa: F811
    """Pascal, 8 Dec 2026: each cabinet its own car number, one more per cabinet (twin.car_number, written by
    link_id.lua as dtools twin runs it). Each cabinet sends its number (its record's byte 0x2e) and holds the other's
    (its copy, 0x540c6e) at the race; a Hornet's detail lists are its number's (out/link/vr_check/num1: number 1 the
    blue Hornet's lists, 0x50 past number 0's), so the two Hornets differ, and each screen draws the other's car with
    the lists that cabinet's own car holds (the same colour on both screens) from its arrival; a Dreamcast car keeps
    its whole list whatever its number."""
    from dtools import twin
    from dtools import config
    ca, cb = NUMBER_MODES[mode]
    rs = _set(romset_zip, disc)
    numbers = (twin.car_number(0), twin.car_number(1))
    envs = []
    for car, step, n in zip((ca, cb), (1250, 1150), numbers):
        env = _picker(car, step)
        env["DAYTONA_CAR_NUMBER"] = str(n)
        env["DAYTONA_LINK_DUMP"] += f",{DUMP_AT}:{L.RECORD_RAM + 0x2E:x}:1,{DUMP_AT}:{L.RECORD_RAM + 0x6E:x}:1"
        envs.append(env)
    outs = mb.run_set_pair(rs, tmp_path, 70, romset_zip, tuple(envs), mame=config.custom_mame())
    cars = [pair.parse_cars(o["link"]) for o in outs]
    wholes = _whole_lists(rs)
    owns = []
    for name, out, n, other_n in zip(pair.NAMES, outs, numbers, numbers[::-1]):
        dump = pair.parse_dump(out["link"])
        assert (dump[L.RECORD_RAM + 0x2E], dump[L.RECORD_RAM + 0x6E]) == (bytes([n]), bytes([other_n])), name
    for name, car, own in zip(pair.NAMES, cars, (ca, cb)):
        start = _set_up(car)
        ends = {v.lists for f, v in car.items() if f >= start}
        assert len(ends) == 1, (name, sorted(ends)[:3])
        owns.append(ends.pop())
        if own:
            assert owns[-1] == (wholes[own],) * 4, name
    if not ca and not cb:
        assert owns[0] != owns[1], [hex(x) for x in owns[0]]
    for name, car, other_lists in zip(pair.NAMES, cars, owns[::-1]):
        come = _arrived(car)
        assert {v.other_lists for f, v in car.items() if f >= come} == {other_lists}, name
