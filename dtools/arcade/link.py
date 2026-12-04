"""The arcade's link between cabinets, as traced on 2 Dec 2026 (v0.5 stage 0; docs/spike/2026-12-link.md).

Every frame a linked cabinet sends a 0x1c0-byte frame through the link board: a 0x40-byte record (RECORD_RAM, with a
checksum in its last word), then its own car, then four bytes per computer-driven car. The records it receives
are copied to RECEIVED_RAM, one slot per cabinet on the ring (slot_of). The cabinets that are in a game form a
group led by a host; the host's record gives the others the course id and the group's list.

Constants and code sites only: nothing here patches a set."""
from __future__ import annotations

RECORD_RAM = 0x00540C00
"""This cabinet's record, filled every frame (SITES "header", "host_fill") and sent by SITES "send"."""
RECORD_SIZE = 0x40
RECEIVED_RAM = 0x00540C40
"""The records received, RECORD_SIZE each, one per cabinet on the ring (SITES "receive": copied when the checksum
holds); the cabinet with link id k is at slot_of(own id, cabinets on the ring, k)."""
RECEIVED = 8
CHECKSUM_AT = 0x3C
"""The record's last word on the board: the sum of its sixteen words as SITES "send" folds them."""
FRAME_SIZE = 0x1C0
"""A cabinet's whole frame on the board (0x01a12000 sent, 0x01a121c0 + FRAME_SIZE * slot received): the record,
0xa8 bytes of its own car from 0x40, four bytes per computer-driven car from 0x120."""

LINK_SETTING = 0x005FE588
"""Byte: the cabinet's link setting; 0 no link, 1 the master (SITES "board_setup" then writes the board's flag)."""
CAR_NUMBER = 0x005FE604
"""Byte: the cabinet's car number, sent as record byte 0x2e; a linked car's number panel comes from it (0xeb94)."""
LINK_ON = 0x00540000
"""Signed byte: 1 once the ring is up, -1 without one."""
RING = 0x00540001
"""Byte: the cabinets on the ring."""
LINK_ID = 0x00540002
"""Byte: this cabinet's id on the ring, from 1 (the master)."""
HOST_RECORD = 0x00540008
"""Pointer to the record of the group's host (this cabinet's own, RECORD_RAM, when it leads)."""
IN_GAME = 0x00540027
"""Byte: the cabinets in this cabinet's game, copied every frame from the host's record byte 0x0b (SITES "group"):
0 with nobody in a game, 1 from the cabinet's own coin, 2 once two play together; the same on both cabinets of a pair
within 60 frames of the second coin (measured: 17 to 55), long before the select's state 7. A free cabinet in the
attract mode shows its partner's count (1) while that game takes entries, then 0 again (frames 653 to 1593 in a
v0.4 run with the coin at 600): "1" alone does not say this cabinet plays."""
GROUP = 0x00540028
"""Eight bytes: the link ids of the group's cabinets in the host's order; a car's ident (car +4) indexes it."""
MEMBERS = 0x00540030
"""Byte: one bit per group position (record byte 0x2f)."""
OWN_POSITION = 0x00501088
"""Byte: this cabinet's position in GROUP, which is its own car's ident: 0 for the host only."""
OWN_CAR = 0x00501220
"""Word: the pointer to this cabinet's own car. Measured on both cabinets of a pair: the first car struct
(0x505180) from frame 27 of the boot on; the ident there (+0x4) becomes OWN_POSITION at the race's set-up."""

USED = {
    **{o: "the host's: a byte per group position, to each car's +0x6d" for o in range(0x00, 0x08)},
    0x08: "0x5010f0, signed half-word: above 0 while the cabinet takes entries", 0x09: "0x5010f0, high byte",
    0x0A: "0x5010b0", 0x0B: "the host's: the cabinets in the group (IN_GAME)",
    **{o: "the host's: the group's link ids (GROUP)" for o in range(0x0C, 0x14)},
    0x14: "this cabinet's course vote (written at 0x225fd0, counted at 0x3510)",
    0x15: "the operator settings sync, 0x5fe59c", 0x16: "0x5010a4 (written by the host; no reader seen)",
    0x17: "the host's course id, 0x501460: the others copy it every frame (SITES \"guest_take\")",
    0x18: "the link id of the host this cabinet follows", 0x19: "0 while the cabinet is free to be joined",
    0x1B: "0x5010a0: the game's main state", 0x1C: "0x5010f8: 2 or more once the cabinet has voted",
    0x1D: "0x5010a4 (no reader seen)", 0x1E: "0x501a80", 0x1F: "the operator settings sync, 0x5fe5e0",
    **{o: "the host's: the group's car numbers" for o in range(0x20, 0x28)},
    **{o: "the host's: 0x5010d0" for o in range(0x28, 0x2C)},
    0x2C: "the host's: the cars' largest +0x60", 0x2D: "the same, high byte",
    0x2E: "this cabinet's car number (CAR_NUMBER)", 0x2F: "the host's: MEMBERS",
    0x30: "the host's: the cars' largest +0x71", 0x31: "0x501a98", 0x32: "0x501ab8",
}
"""Record offset -> what the game keeps there: every offset some instruction reads or writes by itself."""
SPARE = (0x1A, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x3B)
"""Record offsets no instruction touches but the whole-record copies and clears, in the five modes traced
(spike/v05/link_trace.py): they are sent, checksummed and received like the rest."""
CHOICE_CAR, CHOICE_DIR, CHOICE_STATE = 0x33, 0x34, 0x35
CHOICES = (CHOICE_CAR, CHOICE_DIR, CHOICE_STATE)
"""The patch's bytes of a record (v0.5 stage 1, linksend): the cabinet's car (0-4), its direction (0 NORMAL, 1
REVERSE) and the select's state byte (17-19 Course Direction, 20-22 Car Select, 19 and 22 the holds after a
confirm, 8-16 past the screens, 16 through the race). Car and direction are 0 while the state is below 8, and
all three are 0 on a cabinet that is not in a game of its own (linksend.GAME_FROM)."""
OTHER_CAR, OTHER_DIR, OTHER_STATE = RECEIVED_RAM + CHOICE_CAR, RECEIVED_RAM + CHOICE_DIR, RECEIVED_RAM + CHOICE_STATE
"""The other cabinet's car, direction and select state bytes on a pair (its record is slot 0 of RECEIVED_RAM)."""
FREE = tuple(o for o in SPARE if o not in CHOICES)
"""The spare offsets the patch leaves at 0."""
SEND = 0x0001A858
"""The routine that copies the own record to the board and checksums it, every frame."""
SEND_CALL = 0x0001B154
"""Its one call (`call 0x1a858`, then `call 0x1a960`, the receive)."""

SITES = {
    "send": (0x0001A858, bytes.fromhex("0030188c000c5400")),
    "send_call": (SEND_CALL, bytes.fromhex("04f7ff0908f8ff09")),
    "receive": (0x0001A960, bytes.fromhex("0030188cc021a101")),
    "header": (0x0001B0EC, bytes.fromhex("0030508c000c5400")),
    "group": (0x0001AE4C, bytes.fromhex("003018c000005400")),
    "host_fill": (0x0001AFA4, bytes.fromhex("003080c288105000")),
    "guest_take": (0x0001B070, bytes.fromhex("0030808288105000")),
    "members": (0x0001B360, bytes.fromhex("0030508c000c5400")),
    "vote": (0x00003470, bytes.fromhex("0030588c73145000")),
    "board_setup": (0x0001B654, bytes.fromhex("0030508088e55f00")),
    "car_number": (0x0000EB84, bytes.fromhex("0074798c400c5400")),
}
"""Name -> (address, the stock program's eight bytes there): the link's routines this module's facts were read from."""


def sites() -> dict[str, tuple[int, bytes]]:
    """SITES (a copy)."""
    return dict(SITES)


def slot_of(own: int, ring: int, cabinet: int) -> int:
    """The slot of RECEIVED_RAM holding cabinet `cabinet`'s record on the cabinet with link id `own`, `ring`
    cabinets on the ring (ids from 1): (own - (ring - 1) + cabinet) mod ring, the game's own sum (0x1b2f4-0x1b31c).
    ValueError for ids outside 1..ring or a ring outside 1..RECEIVED."""
    if not (isinstance(ring, int) and 1 <= ring <= RECEIVED):
        raise ValueError(f"slot_of: a ring of {ring!r} cabinets is not 1..{RECEIVED}")
    for name, v in (("own", own), ("cabinet", cabinet)):
        if not (isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= ring):
            raise ValueError(f"slot_of: {name} id {v!r} is not 1..{ring}")
    return (own - (ring - 1) + cabinet) % ring
