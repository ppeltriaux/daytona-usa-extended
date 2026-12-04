"""The car choice's hooks (v0.4; course.car_choice, docs/spike/2026-11-cars.md "The draw routine")."""
import hashlib
import struct

import pytest

from dtools.arcade import course as C, i960, romset as R
from dtools.arcade.tablebase import CourseError
from dtools.convert import build
from tests.test_convert_build import _romset
from tests.test_convert_tables import disc  # noqa: F401

CAR_CODE_SHA1 = {0: "76995e6cc753af523035c86e4cd7d52268458988", 1: "5c0f7d54b93d6c7589b91213a8eb0c24e90cfc40"}
"""course.car_code(default, build.POLYGON_CAP)'s bytes: the choice byte read (0), the Grasshopper forced (1)."""


def _far_viewed(rs):
    """A custom set that carries the far view's code and branch (not its tables: car_choice reads neither)."""
    return rs.as_custom().with_patches({C._rom_word_at(C.FAR_CODE): C.far_code().bytes(),
                                        C._rom_word_at(C.FAR_SITE): i960.ctrl("b", C.FAR_CODE - C.FAR_SITE)})


def test_car_constants():
    assert C.CAR_TABLE_ADDR == build.DATA_BASE + build.CAR_TABLE and C.CAR_CHOICES == build.CAR_COUNT
    assert any((lo, n) == (C.CAR_CODE, C.CAR_SIZE) for lo, n, _ in R.RESERVED["program"])
    assert any((lo, n) == (C.CAR_CHOICE_RAM, 4) for lo, n, _ in R.RESERVED_RAM)
    assert C.CAR_CODE + C.CAR_SIZE <= C.FAR_CODE and set(C.CAR_INSTALLS) <= set(C.car_sites()) and "damage" in C.car_sites()
    assert C.CAR_SCRATCH_RAM == C.CAR_GEARS_RAM + 0x20
    assert C.CAR_HANDLING_ADDR == build.DATA_BASE + build.CAR_HANDLING and C.GEAR_RATIOS == build.DATA_BASE + build.GEAR_RATIOS_AT
    assert any((lo, n) == (build.CAR_HANDLING, 0x100) for lo, n, _ in R.RESERVED["data"])
    assert any((lo, n) == (C.CAR_GEARS_RAM, 0x24) for lo, n, _ in R.RESERVED_RAM) and C.CAR_DRIVE_RAM == C.CAR_GEARS_RAM + 16
    assert 32 * C.CAR_CHOICES <= 0x100 and C.CAR_HANDLING_WORDS * 4 == 32
    assert C.FIELD_TABLE_ADDR == build.DATA_BASE + build.FIELD_TABLE and build.FIELD_ROWS == C.SPAWN_RECORDS
    assert any((lo, n) == (build.FIELD_TABLE, 0x300) for lo, n, _ in R.RESERVED["data"]) and 16 * build.FIELD_ROWS <= 0x300


def test_car_code():
    """car_code: the hooks fit CAR_SIZE; with a forced car (1-4) no instruction reads CAR_CHOICE_RAM (the attract hook
    still clears it); the bytes are
    pinned. Refused: a default outside 0-4, a cap outside OBC..CAP_MAX."""
    for default in (0, 1):
        block, at = C.car_code(default, build.POLYGON_CAP)
        code = block.bytes()
        assert len(code) <= C.CAR_SIZE and set(at) == set(C.car_sites()) | {"cap"}
        assert all(C.CAR_CODE <= a < C.CAR_CODE + len(code) for a in at.values())
        reads = code.count(i960.mem("ldob", "r4", C.CAR_CHOICE_RAM)[4:])
        assert (reads == 1) if default else (reads >= 9)     # forced: only the attract hook's store names the byte
        assert hashlib.sha1(code).hexdigest() == CAR_CODE_SHA1[default]
    for bad in (-1, 5, True, "1", None):
        with pytest.raises(CourseError, match="default"):
            C.car_code(bad)
    for bad in (C.OBC - 1, C.CAP_MAX + 1, True):
        with pytest.raises(CourseError, match="cap"):
            C.car_code(0, bad)


def test_car_choice():
    """car_choice on a set with the far view: CAR_CODE written, every site (the far view's cap store among them) a
    branch to its hook with its second word kept, nothing else changed; refused without the far view, twice, on a
    site that does not hold its instruction, and where CAR_CODE is not free."""
    stock = _romset()
    if stock is None:
        pytest.skip("set DAYTONA_ROMDIR to a directory containing daytona.zip")
    for name, (addr, own) in C.car_sites().items():
        assert stock.read_i960(addr, 8) == own, name
    with pytest.raises(CourseError, match="far view"):
        C.car_choice(stock.as_custom())
    rs = _far_viewed(stock)
    assert not C.car_chosen(rs)
    out = C.car_choice(rs, 1, build.POLYGON_CAP)
    assert C.car_chosen(out)
    block, at = C.car_code(1, build.POLYGON_CAP)
    assert out.read_i960(C.CAR_CODE, len(block.bytes())) == block.bytes()
    sites = dict(C.car_sites(), cap=(C._far_cap_site(), i960.mem("st", "r3", C.POLYGON_CAP_RAM)))
    changed = {k for k, (a, b) in enumerate(zip(rs.program, out.program)) if a != b}
    expect = set(range(C.CAR_CODE, C.CAR_CODE + len(block.bytes())))
    for name, (addr, own) in sites.items():
        assert out.read_i960(addr, 4) == i960.ctrl("b", at[name] - addr) and out.read_i960(addr + 4, 4) == own[4:], name
        off = C._rom_word_at(addr)[1]               # a window site (setup2) is that much into the program image
        expect |= set(range(off, off + 4))
    for addrs, ram in ((C.GEAR_SITES, C.CAR_GEARS_RAM), (C.DRIVE_SITES, C.CAR_DRIVE_RAM)):
        for addr in addrs:                              # the gear ratios' loads read the RAM copies
            assert stock.read_i960(addr + 4, 4) == struct.pack("<I", C.GEAR_RATIOS)
            assert out.read_i960(addr, 4) == stock.read_i960(addr, 4) and out.read_i960(addr + 4, 4) == struct.pack("<I", ram)
            expect |= set(range(addr + 4, addr + 8))
    assert changed <= expect and out.data == rs.data and out.polygons == rs.polygons
    with pytest.raises(CourseError, match="already"):
        C.car_choice(out)
    with pytest.raises(CourseError, match="parts"):
        C.car_choice(rs.with_patches({C._rom_word_at(C.car_sites()["parts"][0]): b"\0" * 4}))
    with pytest.raises(CourseError, match="not free"):
        C.car_choice(rs.with_patches({C._rom_word_at(C.CAR_CODE + 8): b"\0"}))


def test_release_car_refusals(disc):  # noqa: F811
    """release_set's `car`: None or 0-4 (bool refused), and only with the far view; refused before any step runs."""
    from dtools.release import ReleaseError, release_set
    stock = _romset()
    if stock is None:
        pytest.skip("set DAYTONA_ROMDIR to a directory containing daytona.zip")
    for bad in (5, -1, True, "1"):
        with pytest.raises(ReleaseError, match="car"):
            release_set(stock, disc, car=bad)
    with pytest.raises(ReleaseError, match="far_view"):
        release_set(stock, disc, far_view=False, car=1)


def test_release_link_refusals(disc):  # noqa: F811
    """release_set's `link` (v0.5): a bool, and only with the Course Direction screen."""
    from dtools.release import ReleaseError, release_set
    stock = _romset()
    if stock is None:
        pytest.skip("set DAYTONA_ROMDIR to a directory containing daytona.zip")
    for bad in (1, "yes", None):
        with pytest.raises(ReleaseError, match="link"):
            release_set(stock, disc, link=bad)
    with pytest.raises(ReleaseError, match="link"):
        release_set(stock, disc, direction=False, link=True)


@pytest.mark.usefixtures("needs_unidasm")
def test_car_code_link():
    """car_code(link=True): the player's car is the one the pointer at link.OWN_CAR names (the first struct on every
    cabinet; its ident is the cabinet's position, not 0), and a car of another cabinet (ident below link.IN_GAME)
    keeps the game's lists; without link the bytes are v0.4's (test_car_code's pins)."""
    from dtools.arcade import link as L
    from dtools.arcade.disasm import listing_bytes
    plain = C.car_code(0, build.POLYGON_CAP)[0].bytes()
    assert C.car_code(0, build.POLYGON_CAP, link=False)[0].bytes() == plain
    block, at = C.car_code(0, build.POLYGON_CAP, link=True)
    code = block.bytes()
    assert plain != code and len(code) <= C.CAR_SIZE and set(at) == set(C.car_sites()) | {"cap"}
    text = [ln.text.lower() for ln in listing_bytes(code, C.CAR_CODE)]
    assert sum(f"ld      {L.OWN_CAR:#x}" in t for t in text) == 2          # install and reinstall
    assert sum(f"ldob    {L.IN_GAME:#x}" in t for t in text) == 4       # the guard; stage 3: field, whole, cap
    labels = block.labels
    k = next(i for i, t in enumerate(text) if f"ld      {L.OWN_CAR:#x}" in t)
    assert "cmpobe" in text[k + 1] and f"{labels['install_player']:#x}" in text[k + 1]
    assert f"ldob    {L.IN_GAME:#x}" in text[k + 2]
    assert "cmpobl" in text[k + 3] and f"{labels['install_out']:#x}" in text[k + 3]
    assert len(C.car_code(1, build.POLYGON_CAP, link=True)[0].bytes()) <= C.CAR_SIZE     # a forced car too


@pytest.mark.usefixtures("needs_unidasm")
def test_car_code_link_either():
    """car_code(link=True), stage 3: the field's substitution and the polygon cap read the choice as the cabinet's
    own, or the other cabinet's (link.OTHER_CAR) when two cabinets or more are in the game, so both cabinets of a
    pair race one field under one cap; and the player's detail lists take the whole list (CAR_WHOLE_ADDR) in a
    linked game. Without link the bytes are test_car_code's."""
    from dtools.arcade import link as L
    from dtools.arcade.disasm import listing_bytes
    block, at = C.car_code(0, build.POLYGON_CAP, link=True)
    code = block.bytes()
    assert len(code) <= C.CAR_SIZE and L.OTHER_CAR == 0x540C73
    text = [ln.text.lower() for ln in listing_bytes(code, C.CAR_CODE)]
    addr = [ln.addr for ln in listing_bytes(code, C.CAR_CODE)]
    other = [a for a, t in zip(addr, text) if f"ldob    {L.OTHER_CAR:#x}" in t]
    assert len(other) == 2
    assert block.labels["install"] < other[0] < block.labels["install_player"]       # the field's choice
    assert other[1] >= at["cap"]                                                      # the cap's
    assert sum(f"{C.CAR_WHOLE_ADDR:#x}" in t for t in text) == 1
    plain = C.car_code(0, build.POLYGON_CAP)[0].bytes()
    assert not any(f"{L.OTHER_CAR:#x}" in ln.text.lower() for ln in listing_bytes(plain, C.CAR_CODE))
    assert not any(f"{C.CAR_WHOLE_ADDR:#x}" in ln.text.lower() for ln in listing_bytes(plain, C.CAR_CODE))


@pytest.mark.usefixtures("needs_unidasm")
def test_install_link_whole_branch():
    """The whole list goes to the detail lists only past a compare of the byte at link.IN_GAME with 2 (a cabinet
    alone in its game keeps v0.4's body list there): install_lists loads IN_GAME, the compare branches to
    install_whole, the fall-through is the four detail stores of the body list."""
    from dtools.arcade import link as L
    from dtools.arcade.disasm import listing_bytes
    block, _ = C.car_code(0, build.POLYGON_CAP, link=True)
    lines = listing_bytes(block.bytes(), C.CAR_CODE)
    text, addr = [ln.text.lower() for ln in lines], [ln.addr for ln in lines]
    k = addr.index(block.labels["install_lists"])
    j = next(i for i in range(k, len(text)) if f"ldob    {L.IN_GAME:#x}" in text[i])
    assert "cmpoble" in text[j + 1] and f"{block.labels['install_whole']:#x}" in text[j + 1]
    assert [t.split()[0] for t in text[j + 2:j + 6]] == ["st"] * 4
    assert [t.split(",")[-1].strip() for t in text[j + 2:j + 6]] == ["0x80(r9)", "0x7c(r9)", "0x78(r9)", "0x74(r9)"]
    w = addr.index(block.labels["install_whole"])
    assert f"{C.CAR_WHOLE_ADDR:#x}" in text[w + 1]


def _run(lines, start: int, stops, ram: dict, regs: dict | None = None) -> tuple[int, dict]:
    """Run the car code's listing from `start` until an address in `stops` (or a `ret`: -1): the loads, shifts,
    moves, compares and branches the hook's guards use, on `ram` ({address: value}, bytes by `ldob`, words by `ld`;
    absent: 0). Returns where it stopped and the registers. Any other instruction fails the test."""
    import re
    by = {ln.addr: ln.text.lower() for ln in lines}
    order = sorted(by)
    regs = dict(regs or {})
    val = lambda x: regs.get(x, 0) if x.startswith(("r", "g")) else int(x, 0)   # noqa: E731
    take = {"cmpobe": lambda a, s: a == s, "cmpobne": lambda a, s: a != s, "cmpobg": lambda a, s: a > s,
            "cmpobl": lambda a, s: a < s, "cmpoble": lambda a, s: a <= s, "cmpobge": lambda a, s: a >= s}
    pc = start
    for _ in range(200):
        if pc in stops:
            return pc, regs
        op, args = by[pc].split(None, 1)
        a = [x.strip() for x in args.split(",")]
        nxt = order[order.index(pc) + 1] if pc != order[-1] else None
        if op in ("ld", "ldob"):
            m = re.fullmatch(r"(0x[0-9a-f]+)(?:\((\w+)\))?", a[0])
            assert m, by[pc]
            where = int(m.group(1), 16) + (regs.get(m.group(2), 0) if m.group(2) else 0)
            regs[a[1]] = ram.get(where, 0) & (0xFF if op == "ldob" else 0xFFFFFFFF)
        elif op in ("shlo", "shro"):
            regs[a[2]] = (val(a[1]) << val(a[0]) if op == "shlo" else val(a[1]) >> val(a[0])) & 0xFFFFFFFF
        elif op == "mov":
            regs[a[1]] = val(a[0])
        elif op in take:
            if take[op](val(a[0]), val(a[1])):
                nxt = int(a[2], 16)
        elif op == "b":
            nxt = int(a[0], 16)
        elif op == "ret":
            return -1, regs
        else:
            raise AssertionError(f"not run: {by[pc]}")
        pc = nxt
    raise AssertionError("no stop reached")


def _link_listing():
    from dtools.arcade.disasm import listing_bytes
    block, at = C.car_code(0, build.POLYGON_CAP, link=True)
    return block, at, listing_bytes(block.bytes(), C.CAR_CODE)


@pytest.mark.usefixtures("needs_unidasm")
def test_link_field_and_cap_follow_rule():
    """The field's and the cap's compares give the Dreamcast's (the field's substitution, the cap of build.POLYGON_CAP)
    exactly when the own choice is a Dreamcast car or, with two cabinets or more in the game (link.IN_GAME), the
    other's (link.OTHER_CAR) is: every own choice 0-4, IN_GAME 0-3 and OTHER_CAR 0-255 (a partner in a game of its own
    on the ring sends its pick, IN_GAME 1). Without the IN_GAME compares the rule breaks."""
    from dtools.arcade import link as L
    block, at, lines = _link_listing()
    lab = block.labels
    field_at = next(ln.addr for ln in lines if lab["install"] < ln.addr < lab["install_player"]
                    and ln.text.lower().startswith("ldob") and f"{C.CAR_CHOICE_RAM:#x}" in ln.text.lower())
    for own in range(C.CAR_CHOICES):
        for in_game in range(4):
            for other in range(256):
                ram = {C.CAR_CHOICE_RAM: own, L.IN_GAME: in_game, L.OTHER_CAR: other}
                dc = bool(own or (in_game >= 2 and other))
                field, _ = _run(lines, field_at, {lab["install_field"], lab["install_out"]}, ram, {"r4": 1})
                assert (field == lab["install_field"]) == dc, (own, in_game, other)
                cap, _ = _run(lines, at["cap"], {lab["cap_set"], lab["cap_own"]}, ram)
                assert (cap == lab["cap_set"]) == dc, (own, in_game, other)
    # the IN_GAME compares carry the rule: skipping them lets a partner's pick in a game of its own in
    guards = [ln.addr for ln in lines if ln.text.lower().startswith("cmpobg  2,r")
              and (field_at < ln.addr < lab["install_field"] or ln.addr > at["cap"])]
    assert len(guards) == 2
    cut = [ln for ln in lines if ln.addr not in guards]
    ram = {C.CAR_CHOICE_RAM: 0, L.IN_GAME: 1, L.OTHER_CAR: 4}
    assert _run(cut, field_at, {lab["install_field"], lab["install_out"]}, ram, {"r4": 1})[0] == lab["install_field"]
    assert _run(cut, at["cap"], {lab["cap_set"], lab["cap_own"]}, ram)[0] == lab["cap_set"]

