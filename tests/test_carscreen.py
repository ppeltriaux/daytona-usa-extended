"""The Car Select screen's code and tables (v0.4 stage 2; dtools/arcade/carscreen.py)."""
import struct

import pytest

from dtools.arcade import carscreen as K, course as C, dirscreen as D, romset as R


def test_constants():
    assert any((lo, n) == (K.CODE_AT, K.CODE_SIZE) for lo, n, _ in R.RESERVED["program"])
    assert any((C.DATA_BASE + lo, n) == (K.DATA_AT, K.DATA_SPAN) for lo, n, _ in R.RESERVED["data"])
    assert C.CAR_CODE + C.CAR_SIZE <= K.CODE_AT and K.CODE_AT + K.CODE_SIZE <= C.FAR_CODE and (K.STATE_SETUP, K.STATE_RUN, K.STATE_HOLD) == (20, 21, 22)
    assert K.CHOICE == C.CAR_CHOICE_RAM and K.ANGLE + 2 <= C.CAR_CHOICE_RAM + 4
    assert K.BANDS == tuple(sorted(K.BANDS)) and len(K.BANDS) == K.CARS - 1 and K.BANDS[-1] < 127
    assert len(K.NAME_DST) == len(K.CAR_X) == K.CARS and len(set(K.NAME_DST)) == K.CARS
    assert K.HORNET_PARTS[0] == C.CAR_PARTS_LIST


def test_code_fits():
    """The code and its two tables fit CODE_SIZE; its length does not depend on the layout; the tables' labels lie
    at its end, 4 * STATES apart."""
    blk = K.code()
    code = blk.bytes()
    assert len(code) <= K.CODE_SIZE and K.LINKED_TABLE_AT - K.TABLE_AT == 4 * K.STATES
    assert K.TABLE_AT + 8 * K.STATES == K.CODE_AT + len(code)
    other = K.code(K.Layout(*(K.DATA_AT + 0x1234,) * 9))
    assert len(other.bytes()) == len(code) and other.labels == blk.labels
    for name in ("car7", "car19", "car20", "car21", "car22", "car_draw", "car_names"):
        assert K.CODE_AT <= blk.labels[name] < K.TABLE_AT


def test_tables_synthetic():
    """_tables: each of the direction screen's tables with states 7 and 19 wrapped and 20-22 added; a table that is
    not the direction screen's is refused."""
    class Fake:
        def __init__(self, tables):
            self.tables = tables

        def read_i960(self, at, n):
            return self.tables[at][:n]

    blk = K.code()
    stock = list(range(0x100, 0x100 + 4 * D.STATES, 4))
    stock[7], stock[D.STATE_HOLD] = D._BLOCK.labels["dir7"], D._BLOCK.labels["dir19"]
    fake = Fake({D.TABLE_AT: struct.pack(f"<{D.STATES}I", *stock),
                 D.LINKED_TABLE_AT: struct.pack(f"<{D.STATES}I", *(v + 0x1000 if k not in (7, D.STATE_HOLD) else v
                                                                   for k, v in enumerate(stock)))})
    out = K._tables(fake, blk)
    assert len(out) == 8 * K.STATES
    for half, base in ((out[:4 * K.STATES], 0), (out[4 * K.STATES:], 0x1000)):
        t = struct.unpack(f"<{K.STATES}I", half)
        assert t[7] == blk.labels["car7"] and t[19] == blk.labels["car19"]
        assert t[20:] == (blk.labels["car20"], blk.labels["car21"], blk.labels["car22"])
        assert all(t[k] == stock[k] + base for k in range(D.STATES) if k not in (7, 19))
    stock[7] = 0x1234
    with pytest.raises(K.CarScreenError, match="direction"):
        K._tables(Fake({D.TABLE_AT: struct.pack(f"<{D.STATES}I", *stock)}), blk)


def test_patch_refusals():
    from tests.test_convert_build import _romset
    rs = _romset()
    if rs is None:
        pytest.skip("set DAYTONA_ROMDIR to a directory containing daytona.zip")
    with pytest.raises(K.CarScreenError, match="direction screen"):
        K.patch_cars(rs)
    with pytest.raises(K.CarScreenError, match="RomSet"):
        K.patch_cars("rs")


def test_wait_rule():
    """The hold waits for the other cabinet while it has not reached the screen (1-7), is still on Course Direction
    (17-19, stage 4: a linked game shows it) or is choosing (20, 21)."""
    assert [s for s in range(23) if K.waits(s)] == [1, 2, 3, 4, 5, 6, 7, 17, 18, 19, 20, 21]


@pytest.mark.usefixtures("needs_unidasm")
def test_code_link():
    """code(link=True): the same screen with state 7's wrapper sending a game of two cabinets or more to the screen
    and the hold waiting for the other cabinet; without link the bytes are v0.4's."""
    import hashlib
    from dtools.arcade import link as L
    from dtools.arcade.disasm import listing_bytes
    plain = K.code().bytes()
    assert K.code(link=False).bytes() == plain
    assert hashlib.sha1(plain).hexdigest() == "24eb12f5a3ca226dd8970558f9f27561583f538a"
    blk = K.code(link=True)
    body = blk.bytes()
    assert len(body) <= K.CODE_SIZE and len(body) > len(plain)
    assert blk.labels["table_linked"] - blk.labels["table"] == 4 * K.STATES
    assert blk.labels["table"] + 8 * K.STATES == K.CODE_AT + len(body)
    text = " ".join(ln.text.lower() for ln in listing_bytes(body[:blk.labels["table"] - K.CODE_AT], K.CODE_AT))
    for word in (f"ldob    {L.OTHER_STATE:#x}", f"ldob    {L.IN_GAME:#x}", f"{D.SAVED_TIMER:#x}", f"ldob    {D.LINKED:#x}"):
        assert word in text, word
    assert K.LINK_TABLE_AT == blk.labels["table"] != K.TABLE_AT
    # in a linked game the main state leaves the select two frames after the timer reads 0 on this screen (measured,
    # out/link/r5): the confirm leaves it at 1 and the wait ends at 1
    lines = [ln.text.lower() for ln in listing_bytes(body[:blk.labels["table"] - K.CODE_AT], K.CODE_AT)]
    assert sum("cmpibge 1,r4" in t for t in lines) == 1, [t for t in lines if "cmpibge" in t]
    k = next(i for i, ln in enumerate(listing_bytes(body, K.CODE_AT)) if ln.addr == blk.labels["car21_confirm"])
    assert any(f"st      r3,{D.TIMER:#x}" in t for t in lines[k:k + 8]), lines[k:k + 8]


def _wait_outcome(lines, state: int, wait: int, go: int) -> bool:
    """Run the hold's compares on the other cabinet's state byte (`lines`: the instructions from its load to the
    wait's first, as (text) of the listing): True when they reach `wait`, False for `go`."""
    takes = {"cmpobe": lambda a, s: a == s, "cmpobne": lambda a, s: a != s, "cmpobg": lambda a, s: a > s,
             "cmpobl": lambda a, s: a < s}
    for text in lines:
        op, args = text.split(None, 1)
        a, reg, target = (x.strip() for x in args.split(","))
        assert reg == "r3", text
        if takes[op](int(a), state):
            assert int(target, 16) in (wait, go), text
            return int(target, 16) == wait
    return True                                         # falls into the wait


@pytest.mark.usefixtures("needs_unidasm")
def test_wait_code_follows_rule():
    """The hold's i960 compares give `waits` for every value of the other cabinet's state byte (0: it left the game
    or never was in one: no wait), and state 7's wrapper leaves a game of fewer than two cabinets alone."""
    from dtools.arcade import link as L
    from dtools.arcade.disasm import listing_bytes
    blk = K.code(link=True)
    lab = blk.labels
    lines = listing_bytes(blk.bytes()[:lab["table"] - K.CODE_AT], K.CODE_AT)
    k = next(i for i, ln in enumerate(lines) if ln.addr > lab["car22_over"]
             and ln.text.lower().startswith("ldob") and f"{L.OTHER_STATE:#x}" in ln.text.lower())
    cmp_ = [ln.text.lower() for ln in lines[k + 1:] if ln.addr < lab["car22_wait"]]
    assert len(cmp_) == 4, cmp_
    for state in range(256):
        assert _wait_outcome(cmp_, state, lab["car22_wait"], lab["car22_go"]) == K.waits(state), state
    assert any(_wait_outcome(cmp_[1:], s, lab["car22_wait"], lab["car22_go"]) != K.waits(s) for s in range(256))
    before = [ln.text.lower() for ln in lines if lab["car22_over"] <= ln.addr < lines[k].addr]
    assert before == [f"ldob    {D.LINKED:#x},r3", f"cmpobe  0,r3,{lab['car22_go']:#x}",
                      f"ldob    {L.IN_GAME:#x},r3", f"cmpobg  2,r3,{lab['car22_go']:#x}",
                      f"ld      {D.TIMER:#x},r4", f"cmpibge 1,r4,{lab['car22_go']:#x}"], before
    # stage 4: a linked game reaches Car Select after Course Direction (car19), so state 7's wrapper is the lone one
    seven = [ln.text.lower() for ln in lines if lab["car7"] <= ln.addr < lab["car19"]]
    assert seven[-1] == f"b       {D._BLOCK.labels['dir7']:#010x}" and "car7_ret" not in lab, seven
