import shutil
from pathlib import Path

import pytest

from dtools import config


def pytest_configure(config):
    """With pytest-xdist (`-n N`), the controller extracts the .7z disc under out/dc once before the workers start:
    workers opening it at the same moment would each extract it into the same `.partial` folder. A disc that cannot
    be opened is left to the tests (they skip or fail as without -n)."""
    if hasattr(config, "workerinput") or not getattr(config.option, "numprocesses", None):
        return
    from dtools import config as dconfig
    from dtools.dc.disc import DcDisc
    p = dconfig.dc_path()
    if p is not None and p.suffix.lower() == ".7z" and p.is_file():
        try:
            DcDisc.open(p).close()
        except Exception:                               # noqa: BLE001 (reported by the tests themselves)
            pass


def pytest_runtest_setup(item):
    """A test marked `mame` starts MAME: skipped when mame is not on PATH. One marked `custom_mame` needs the custom
    build: skipped when dtools.config.custom_mame() finds none (tools/build-mame.sh)."""
    if item.get_closest_marker("mame") and shutil.which("mame") is None:
        pytest.skip("mame is not on PATH")
    if item.get_closest_marker("custom_mame") and config.custom_mame() is None:
        pytest.skip("the custom MAME is not built (tools/build-mame.sh)")


@pytest.fixture
def romset_zip() -> Path:
    d = config.rom_dir()
    if d is None or not (d / "daytona.zip").is_file():
        pytest.skip("set DAYTONA_ROMDIR to a directory containing daytona.zip")
    return d / "daytona.zip"


@pytest.fixture
def dc_path() -> Path:
    p = config.dc_path()
    if p is None or not p.is_file():
        pytest.skip("set DAYTONA_DC to the Dreamcast disc .cue or .7z")
    return p


@pytest.fixture
def needs_unidasm():
    """Skip a test that reads code with MAME's unidasm when it is not built (a fresh install before
    tools/build-mame.sh; DAYTONA_UNIDASM names another)."""
    from dtools.arcade import disasm
    if not disasm.unidasm().exists():
        pytest.skip(f"unidasm not found at {disasm.unidasm()} (tools/build-mame.sh, or DAYTONA_UNIDASM)")
