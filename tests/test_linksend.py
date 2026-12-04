"""Offline tests of the link's send hook (v0.5 stage 1; dtools/arcade/linksend.py). Need DAYTONA_ROMDIR and
DAYTONA_DC."""
import pytest

from dtools.arcade import course as C
from dtools.arcade import dirscreen as D
from dtools.arcade import link as L
from dtools.arcade import linksend as LS
from dtools.arcade import select as S
from dtools.arcade.romset import RomSet
from tests.test_convert_tables import disc  # noqa: F401

_SETS: dict = {}


def _release(romset_zip, disc):  # noqa: F811
    key = str(romset_zip)
    if key not in _SETS:
        from dtools.release import release_set
        _SETS[key] = release_set(RomSet.from_zip(romset_zip), disc)
    return _SETS[key]


@pytest.mark.usefixtures("needs_unidasm")
def test_code_shape():
    blk = LS.code()
    body = blk.bytes()
    assert blk.at == LS.CODE_AT == 0x1F700 and 0 < len(body) <= LS.CODE_SIZE and len(body) % 4 == 0
    assert LS.CODE_AT + LS.CODE_SIZE == S.CODE_FREE[1]                  # the end of the select's program run
    d = D.code()
    assert D.CODE_AT + len(d.bytes()) + 2 * 4 * D.STATES <= LS.CODE_AT  # the direction code and its tables end before
    assert LS.SELECT_STATE == 0x5043E2 and LS.SCREENS_FROM == 8
    assert LS.MAIN_STATE == 0x5010A0 and LS.GAME_FROM == 17            # below: the attract mode, all three sent as 0
    from dtools.arcade.disasm import listing_bytes
    text = [ln.text.lower() for ln in listing_bytes(body, LS.CODE_AT)]
    assert any("cmpobg" in t and "17," in t for t in text), text


def test_patch_send_words(romset_zip, disc):  # noqa: F811
    """The one call is re-pointed, the code sits in free bytes, nothing else of the set changes; the code
    disassembles and ends with a branch to the game's send routine."""
    from dtools.arcade.disasm import listing, listing_bytes
    base = _release(romset_zip, disc)
    out = LS.patch_send(base)
    assert not LS.patched(base) and LS.patched(out)
    body = LS.code().bytes()
    assert out.read_i960(LS.CODE_AT, len(body)) == body and base.read_i960(LS.CODE_AT, len(body)) == b"\xff" * len(body)
    for region in ("program", "data", "copro_data", "polygons", "textures"):
        a, b = getattr(base, region), getattr(out, region)
        diff = [i for i in range(0, min(len(a), len(b)), 4096) if a[i:i + 4096] != b[i:i + 4096]]
        if region != "program":
            assert len(a) == len(b) and diff == [], region
            continue
        changed = {i for at in diff for i in range(at, at + 4096) if a[i] != b[i]}
        call, at = C.rom_word_at(L.SEND_CALL)[1], C.rom_word_at(LS.CODE_AT)[1]
        assert changed and changed <= set(range(call, call + 4)) | set(range(at, at + len(body)))
    lines = listing_bytes(out.read_i960(LS.CODE_AT, len(body)), LS.CODE_AT)   # (listing counts instructions)
    assert all(not ln.text.startswith("?") for ln in lines)
    assert lines[-1].text.split()[0] == "b" and "1a858" in lines[-1].text.lower()
    hook = listing(out, L.SEND_CALL, 1)[0].text.lower()
    assert hook.split()[0] == "call" and "1f700" in hook


def test_patch_send_refusals(romset_zip, disc):  # noqa: F811
    with pytest.raises(LS.LinkSendError, match="RomSet"):
        LS.patch_send("x")
    with pytest.raises(LS.LinkSendError, match="direction"):
        LS.patch_send(RomSet.from_zip(romset_zip))               # the stock set: no direction screen, no choice bytes
    out = LS.patch_send(_release(romset_zip, disc))
    with pytest.raises(LS.LinkSendError, match="already"):
        LS.patch_send(out)
