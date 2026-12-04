"""Offline tests of the Course Direction screen (M9 stage 3; docs/superpowers/plans/2026-11-18-reverse-stage3-direction.md):
the patch's words on the release set. Need DAYTONA_ROMDIR and DAYTONA_DC."""

import struct

import pytest

from dtools.arcade import course as C
from dtools.arcade import dirscreen as D
from dtools.arcade import select as S
from dtools.arcade.romset import RomSet
from tests.test_convert_tables import disc  # noqa: F401  (disc: the module-scoped disc fixture)

_SETS: dict = {}


def _release(romset_zip, disc):  # noqa: F811
    key = str(romset_zip)
    if key not in _SETS:
        from dtools.release import release_set
        _SETS[key] = release_set(RomSet.from_zip(romset_zip), disc, direction=False)
    return _SETS[key]


def _words(rs, at, n):
    return struct.unpack(f"<{n}I", rs.read_i960(at, 4 * n))


def test_patch_direction_words(romset_zip, disc):  # noqa: F811
    """Both dispatchers read their new state tables (D.TABLE_AT, D.LINKED_TABLE_AT: each its stock 17 handlers but
    state 7's, which is D's wrapper, then states 17-19), and nothing else of the set changes outside the direction
    code (D.CODE_AT to the end of the linked table), the two dispatchers' words and the graphics data (D.DATA_AT to
    D.graphics' end)."""
    rs = _release(romset_zip, disc)
    out = D.patch_direction(rs)
    stock = _words(rs, D.STOCK_TABLE, D.STOCK_STATES)
    assert _words(out, D.DISPATCH_WORD, 1) == (D.TABLE_AT,)
    table = _words(out, D.TABLE_AT, D.STATES)
    blk = D.code()
    assert table[:7] == stock[:7] and table[8:17] == stock[8:17]
    assert table[7] == blk.labels["dir7"] and table[17:] == tuple(blk.labels[f"dir{k}"] for k in (17, 18, 19))
    linked, stock_linked = _words(out, D.LINKED_TABLE_AT, D.STATES), _words(rs, D.LINKED_TABLE, D.STOCK_STATES)
    assert _words(out, D.LINKED_WORD, 1) == (D.LINKED_TABLE_AT,)
    assert linked[:7] == stock_linked[:7] and linked[8:17] == stock_linked[8:17] and linked[7] == table[7]
    assert linked[17:] == table[17:]
    end = D.LINKED_TABLE_AT + 4 * D.STATES
    for region in ("program", "data", "copro_data", "polygons", "textures"):
        a, b = getattr(rs, region), getattr(out, region)
        diff = [i for i in range(0, min(len(a), len(b)), 4096) if a[i:i + 4096] != b[i:i + 4096]]
        if region == "program":
            changed = {i for blk_at in diff for i in range(blk_at, blk_at + 4096) if a[i] != b[i]}
            word = C.rom_word_at(D.DISPATCH_WORD)[1]                # the program-window word's image offset
            allowed = set(range(C.rom_word_at(D.CODE_AT)[1], C.rom_word_at(D.CODE_AT)[1] + end - D.CODE_AT))
            linked_word = C.rom_word_at(D.LINKED_WORD)[1]
            allowed |= set(range(word, word + 4)) | set(range(linked_word, linked_word + 4))
            assert changed <= allowed, sorted(changed - allowed)[:8]
        elif region == "data":
            lay, _ = D.graphics(rs)
            changed = {i for blk_at in diff for i in range(blk_at, blk_at + 4096) if a[i] != b[i]}
            lo = D.DATA_AT - C.DATA_BASE
            assert changed <= set(range(lo, lay.end - C.DATA_BASE)), sorted(changed)[:8]
        else:
            assert diff == [], region


def test_patch_direction_code_disassembles(romset_zip, disc):  # noqa: F811
    """The direction code as unidasm reads it on the patched set: every word decodes (no `?`), the three state
    handlers and the wrapper begin where the table names them."""
    from dtools.arcade.disasm import listing
    out = D.patch_direction(_release(romset_zip, disc))
    blk = D.code()
    lines = listing(out, D.CODE_AT, len(blk.bytes()) // 4)
    assert all(not ln.text.startswith("?") for ln in lines if ln.addr < blk.labels["table"]), \
        [ln for ln in lines if ln.text.startswith("?")][:3]


def test_patch_direction_refusals(romset_zip, disc):  # noqa: F811
    """Refused on a set without the select patch or widen_ids, and on a set already patched."""
    stock = RomSet.from_zip(romset_zip)
    with pytest.raises(D.DirectionError, match="select"):
        D.patch_direction(C.widen_ids(C.guard_new_ids(C.grow_ids(stock))))
    out = D.patch_direction(_release(romset_zip, disc))
    with pytest.raises(D.DirectionError, match="already"):
        D.patch_direction(out)
    assert S.patched(out) and D.patched(out)


def test_dir_waits():
    """Stage 4: the hold waits for the other cabinet while it has not reached the screen (1-7) or is choosing (17,
    18); not for 0 (no game), 19 (it has chosen) or anything past the screen."""
    assert [s for s in range(23) if D.dir_waits(s)] == [1, 2, 3, 4, 5, 6, 7, 17, 18]


def _tail(blk):
    """The link's code after the two tables (code(link=True)): its listing."""
    from dtools.arcade.disasm import listing_bytes
    at = blk.labels["table"] + 8 * D.STATES
    return listing_bytes(blk.bytes()[at - D.CODE_AT:], at)


@pytest.mark.usefixtures("needs_unidasm")
def test_code_link():
    """code(link=True) (v0.5 stages 0 and 4): every label of code() at its address; the code before the tables
    differs from code()'s in the guard's address and the three branches into the tail after the tables (dir7's guard
    no longer skips a linked game; dir18's timer end; dir19's hold end); the tail reads the other's state and
    direction and calls widen_ids' update."""
    from dtools.arcade import link as L
    plain, blk = D.code(), D.code(link=True)
    assert D.code(link=False).bytes() == plain.bytes()
    assert {k: blk.labels[k] for k in plain.labels} == plain.labels
    head = D.TABLE_AT - D.CODE_AT
    old, new = plain.bytes()[:head], blk.bytes()[:head]
    words = sorted({k & ~3 for k, (a, b) in enumerate(zip(old, new)) if a != b})
    assert old[words[0]:words[0] + 4] == struct.pack("<I", D.VOTES)
    assert new[words[0]:words[0] + 4] == struct.pack("<I", L.IN_GAME)
    assert len(words) == 4, [hex(D.CODE_AT + w) for w in words]
    text = " ".join(ln.text.lower() for ln in _tail(blk))
    for word in (f"ldob    {L.OTHER_DIR:#x}", f"ldob    {L.OTHER_STATE:#x}", f"call    {C.WIDE_CODE:#010x}",
                 f"ldob    {L.IN_GAME:#x}"):
        assert word in text, word
    assert len(blk.bytes()) - head - 8 * D.STATES <= S.CODE_FREE[1] - D.CODE_AT - head - 8 * D.STATES


_TAKES = {"cmpobe": lambda a, s: a == s, "cmpobne": lambda a, s: a != s, "cmpobg": lambda a, s: a > s,
          "cmpobge": lambda a, s: a >= s, "cmpobl": lambda a, s: a < s, "cmpoble": lambda a, s: a <= s}


@pytest.mark.usefixtures("needs_unidasm")
def test_dir_wait_code_follows_rule():
    """The hold's i960 compares on the other cabinet's state byte give dir_waits for every value."""
    from dtools.arcade import link as L
    blk = D.code(link=True)
    lab, lines = blk.labels, _tail(blk)
    k = next(i for i, ln in enumerate(lines) if f"ldob    {L.OTHER_STATE:#x}" in ln.text.lower())
    cmp_ = []
    for ln in lines[k + 1:]:
        if ln.addr >= lab["dir19_wait"]:
            break
        cmp_.append(ln.text.lower())

    def outcome(state):
        for text in cmp_:
            op, args = text.split(None, 1)
            if op == "b":
                return int(args.strip(), 16) == lab["dir19_wait"]
            a, reg, target = (x.strip() for x in args.split(","))
            assert reg == "r4", text
            if _TAKES[op](int(a), state):
                return int(target, 16) == lab["dir19_wait"]
        return True

    for state in range(256):
        assert outcome(state) == D.dir_waits(state), state


@pytest.mark.usefixtures("needs_unidasm")
def test_reverse_idempotent():
    """dir19's hand-over in the tail adds 8 only to an id below 8: a guest can hold the host's reverse id already."""
    blk = D.code(link=True)
    lines = [(ln.addr, ln.text.lower()) for ln in _tail(blk)]
    add = next(i for i, (_, t) in enumerate(lines) if t.startswith("addo") and t.startswith("addo    8,"))
    assert lines[add - 2][1] == f"ldob    {S.COURSE_ID:#x},r3", lines[add - 2:add + 1]
    guard = lines[add - 1][1]
    assert guard.startswith("cmpoble 8,r3,") and int(guard.rsplit(",", 1)[1], 16) > lines[add][0], guard


@pytest.mark.usefixtures("needs_unidasm")
def test_timer_never_zero_link():
    """Pascal, 3 Dec 2026 ("Fix it for everyone"): with link the direction screen's timer end leaves 1, never 0, in
    every game (the main state starts the race on a 0 with the select's state at 16 or above)."""
    blk = D.code(link=True)
    lab, lines = blk.labels, _tail(blk)
    k = next(i for i, ln in enumerate(lines) if ln.addr > lab["dir18_link"] and ln.text.lower().startswith("cmpobl"))
    texts = [ln.text.lower() for ln in lines[k:k + 4]]
    assert texts[0] == f"cmpobl  0,r3,{lab['dir18_ret']:#x}", texts
    assert texts[1] == "mov     1,r3" and texts[2] == f"st      r3,{D.TIMER:#x}", texts
    assert texts[3] == f"b       {lab['dir18_confirm']:#010x}", texts


def test_patch_direction_link_tail(romset_zip, disc):  # noqa: F811
    """patch_direction(link=True) writes the tail after the two tables."""
    blk = D.code(D.graphics(_release(romset_zip, disc))[0], link=True)
    at = D.TABLE_AT + 8 * D.STATES
    tail = blk.bytes()[at - D.CODE_AT:]
    out = D.patch_direction(_release(romset_zip, disc), link=True)
    assert tail and out.read_i960(at, len(tail)) == tail


@pytest.mark.usefixtures("needs_unidasm")
def test_overtime_while_other_chooses():
    """Final review, Important 1: at this cabinet's own timer's end it holds on (the timer at 1) while the other is
    still choosing, for up to OVERTIME_FRAMES more, so the host does not decide the race from the other's unconfirmed
    choice (the host's id is the race on both); the budget is refilled on every frame of the run state's tick (the
    screen's first 16 frames always tick), so each screen starts with all of it."""
    blk = D.code(link=True)
    lab = blk.labels
    lines = [(ln.addr, ln.text.lower()) for ln in _tail(blk)]
    assert D.OVERTIME == D.DIR_RAM + 22 and D.OVERTIME + 2 <= S.SELECT_RAM[1] and D.OVERTIME_FRAMES == D.SCREEN_FRAMES
    refill = [t for a, t in lines if lab["dir18_link"] <= a < lab["dir19_link"]]
    assert refill[1] == f"stos    r4,{D.OVERTIME:#x}", refill
    wait = [t for a, t in lines if lab["dir19_wait"] <= a < lab["dir19_choice"]]
    assert wait[1] == f"cmpibge 1,r5,{lab['dir19_over']:#x}", wait
    over = [t for a, t in lines if lab["dir19_over"] <= a < lab["dir19_choice"]]
    assert over[0] == f"ldos    {D.OVERTIME:#x},r5", over
    assert over[1] == f"cmpobe  0,r5,{lab['dir19_choice']:#x}", over       # spent: go (a partner frozen at 17/18)
    assert over[3] == f"stos    r5,{D.OVERTIME:#x}" and over[4] == f"b       {lab['dir19_again']:#010x}", over
    assert not any(f"st      r5,{D.TIMER:#x}" in t for t in over)            # the timer stays at 1
