"""The link's traced facts (dtools/arcade/link.py; docs/spike/2026-12-link.md)."""
import pytest

from dtools.arcade import link as L
from dtools.mame import pair
from tests.test_convert_build import _romset


def test_link_constants():
    assert (L.RECORD_RAM, L.RECORD_SIZE, L.RECEIVED_RAM, L.RECEIVED) == (0x540C00, 0x40, 0x540C40, 8)
    assert L.IN_GAME == 0x540027 and L.LINK_ON == 0x540000 and L.CAR_NUMBER == 0x5FE604
    assert L.LINK_SETTING == pair.LINK_SETTING == 0x5FE588
    assert L.SPARE and all(0 <= o < L.CHECKSUM_AT for o in L.SPARE) and len(set(L.SPARE)) == len(L.SPARE)
    assert not set(L.SPARE) & set(L.USED) and all(0 <= o < L.CHECKSUM_AT for o in L.USED)
    assert L.FRAME_SIZE == 7 * L.RECORD_SIZE and L.GROUP == L.IN_GAME + 1


def test_slot_of():
    """Two cabinets: each finds the other's record in slot 0 and its own echo in slot 1; three: the game's sum."""
    assert L.slot_of(1, 2, 2) == 0 and L.slot_of(1, 2, 1) == 1
    assert L.slot_of(2, 2, 1) == 0 and L.slot_of(2, 2, 2) == 1
    assert [L.slot_of(2, 3, k) for k in (1, 2, 3)] == [1, 2, 0]
    assert L.slot_of(1, 1, 1) == 0
    for own, ring, cab in ((0, 2, 1), (3, 2, 1), (1, 2, 3), (1, 9, 1), (1, 0, 1), (True, 2, 1)):
        with pytest.raises(ValueError):
            L.slot_of(own, ring, cab)


def test_link_sites():
    stock = _romset()
    if stock is None:
        pytest.skip("set DAYTONA_ROMDIR to a directory containing daytona.zip")
    for name, (addr, own) in L.sites().items():
        assert stock.read_i960(addr, 8) == own, name


def test_choice_bytes():
    """v0.5 stage 1: the patch's three bytes are spare ones; FREE is what is left."""
    assert L.CHOICES == (0x33, 0x34, 0x35) == (L.CHOICE_CAR, L.CHOICE_DIR, L.CHOICE_STATE)
    assert set(L.CHOICES) <= set(L.SPARE) and L.FREE == tuple(o for o in L.SPARE if o not in L.CHOICES)
    assert len(L.FREE) == 7 and not set(L.CHOICES) & set(L.USED)
    assert L.SITES["send_call"][0] == L.SEND_CALL == 0x1B154 and L.SEND == 0x1A858 == L.SITES["send"][0]


def test_other_cabinet_bytes():
    """With two cabinets the other's record is slot 0: its select state and its car as stage 1 sends them; the own
    car's pointer; its direction (stage 4)."""
    assert L.OTHER_STATE == 0x540C75 and L.OTHER_CAR == 0x540C73 and L.OWN_CAR == 0x501220
    assert L.OTHER_DIR == 0x540C74 == L.RECEIVED_RAM + L.CHOICE_DIR
