"""M1 — the released version, the packaged version and the advertised one agree.

The regression this guards: release-please bumped ``version.txt`` on every
release while ``_version.py`` stayed hard-coded at 0.1.0, so the wheel built
from a 0.7.x tree still installed as 0.1.0.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import gsblender
from gsblender._version import CONTRACT_VERSION, DATA_FORMAT_VERSION

ROOT = Path(__file__).resolve().parent.parent


def test_package_version_matches_version_file():
    """``gsblender.__version__`` and ``version.txt`` must be the same string."""
    declared = (ROOT / "version.txt").read_text(encoding="utf-8").strip()
    assert gsblender.__version__ == declared


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+([-+].+)?", gsblender.__version__)


def test_version_source_is_what_hatch_reads():
    """The version string lives in ``_version.py``, the file hatch parses."""
    source = (ROOT / "gsblender" / "_version.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', source, re.MULTILINE)
    assert match is not None, "_version.py must assign __version__ to a literal"
    assert match.group(1) == gsblender.__version__


def test_release_please_bumps_the_version_source():
    """A release has to move ``_version.py``, not just ``version.txt``."""
    config = (ROOT / "release-please-config.json").read_text(encoding="utf-8")
    assert "gsblender/_version.py" in config
    source = (ROOT / "gsblender" / "_version.py").read_text(encoding="utf-8")
    assert "x-release-please-version" in source


def test_hatch_reads_the_version_source():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'path = "gsblender/_version.py"' in pyproject


@pytest.mark.parametrize("value", [CONTRACT_VERSION, DATA_FORMAT_VERSION])
def test_contract_and_data_versions_are_declared(value):
    assert re.fullmatch(r"\d+\.\d+\.\d+", value)
