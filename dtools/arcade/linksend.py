"""The choices over the link (v0.5 stage 1; docs/superpowers/plans/2026-12-02-linked-stage1-choices.md).

Each linked cabinet sends three values in spare bytes of the game's own link record (link.CHOICES): its car
(course.CAR_CHOICE_RAM), its direction (dirscreen.CHOICE) and the select's state byte. The game's one call to its send
routine (link.SEND_CALL: `call 0x1a858`) is pointed at `code()`, which fills the three bytes of the own record and
branches to the send routine: that checksums and sends the record as always, and its `ret` returns to the caller.
The other cabinet needs no code: the game copies each received record whole (link.RECEIVED_RAM).

Car and direction are sent as 0 while the select's state is below SCREENS_FROM (no choice exists yet in this game),
and the direction's RAM byte is cleared then, so one left from the game before is never sent or used. A cabinet not
in a game of its own (the main state below GAME_FROM) sends all three as 0: the select's state byte stays at 16
after a game, through the attract mode, until the next select begins."""
from __future__ import annotations

import struct

from dtools.arcade import course as C
from dtools.arcade import dirscreen as D
from dtools.arcade import i960
from dtools.arcade import link as L
from dtools.arcade import select as S
from dtools.arcade.errors import DecodeError
from dtools.arcade.romset import RomSet


class LinkSendError(DecodeError):
    """The link's send hook cannot be applied."""


CODE_AT = 0x0001F700                # the end of the select patch's reserved program run (select.CODE_FREE)
CODE_SIZE = 0x100
SCREENS_FROM = 8
"""Select states below this (0 the attract mode, 1-7 Circuit Select to the patch's wrapper) come before the screens."""
SELECT_STATE = 0x00504380 + S._STATE    # byte: the select's state (0x62(g13))
MAIN_STATE = 0x005010A0             # byte: the game's main state (the record's byte 0x1b)
GAME_FROM = 17
"""Main states from this on are a game of this cabinet's own (17 and 18 the select, 19-22 the race, 25-30 its end;
measured on a pair, 2 Dec 2026). Below: the attract mode (2-10), a coin's one frame (12, the select's state still
0) and the wait while the other cabinet's game takes entries (15, 16)."""


def code() -> i960.Block:
    """The routine at CODE_AT (entered by `call`: its own r3-r15)."""
    b = i960.Block(CODE_AT)
    b.mem("lda", "r3", L.RECORD_RAM)
    b.reg("mov", 0, "r4")
    b.reg("mov", 0, "r5")
    b.reg("mov", 0, "r6")
    b.mem("ldob", "r7", MAIN_STATE)
    b.cobr("cmpobg", GAME_FROM, "r7", "send")           # 17 > main state: not in a game, three zeros
    b.mem("ldob", "r4", SELECT_STATE)
    b.cobr("cmpobg", SCREENS_FROM, "r4", "early")       # 8 > state: before the screens
    b.mem("ldob", "r5", C.CAR_CHOICE_RAM)
    b.mem("ldob", "r6", D.CHOICE)
    b.ctrl("b", "send")
    b.label("early")
    b.mem("stob", "r6", D.CHOICE)                       # a direction left from the game before
    b.label("send")
    b.mem("stob", "r4", L.CHOICE_STATE, "r3")
    b.mem("stob", "r5", L.CHOICE_CAR, "r3")
    b.mem("stob", "r6", L.CHOICE_DIR, "r3")
    b.ctrl("b", L.SEND)
    return b


def _call() -> bytes:
    b = i960.Block(L.SEND_CALL)
    b.ctrl("call", CODE_AT)
    return b.bytes()


def patched(rs: RomSet) -> bool:
    """True when the send's call goes to CODE_AT."""
    if not isinstance(rs, RomSet):
        raise LinkSendError(f"{type(rs).__name__} is not a RomSet")
    return rs.read_i960(L.SEND_CALL, 4) == _call()


def patch_send(rs: RomSet) -> RomSet:
    """`rs` with the send hook. LinkSendError for `rs` not a RomSet, a set without the Course Direction screen
    (dirscreen.patch_direction: the direction's byte), one already patched, a call at link.SEND_CALL that is not the
    stock one, or program bytes at CODE_AT that are not free."""
    if not isinstance(rs, RomSet):
        raise LinkSendError(f"{type(rs).__name__} is not a RomSet")
    if patched(rs):
        raise LinkSendError("the set already has the link's send hook")
    if not D.patched(rs):
        raise LinkSendError("the send hook needs the direction screen (dirscreen.patch_direction) first")
    stock = L.SITES["send_call"][1][:4]
    if rs.read_i960(L.SEND_CALL, 4) != stock:
        raise LinkSendError(f"the call at {L.SEND_CALL:#x} is not the stock call to the send routine")
    body = code().bytes()
    if len(body) > CODE_SIZE or CODE_AT + CODE_SIZE > S.CODE_FREE[1]:
        raise LinkSendError(f"the send code ({len(body)} bytes) does not fit its {CODE_SIZE} bytes")
    if rs.read_i960(CODE_AT, len(body)) != b"\xff" * len(body):
        raise LinkSendError(f"the program bytes at {CODE_AT:#x} (+{len(body)}) are not free")
    return rs.with_patches({C.rom_word_at(CODE_AT): body, C.rom_word_at(L.SEND_CALL): _call()})
