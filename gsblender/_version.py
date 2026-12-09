"""Version of GSBlender — the one place a release is bumped.

``__version__`` below is the single source of truth:

* hatch reads it (``[tool.hatch.version] path = "gsblender/_version.py"``), so
  the wheel that gets uploaded carries exactly this number;
* release-please rewrites it through ``extra-files`` (``generic`` updater plus
  the ``x-release-please-version`` annotation), so a release bumps this line;
* ``gsblender.__version__`` re-exports it.

Historically release-please only bumped ``version.txt`` while this file stayed
at 0.1.0, so every install reported 0.1.0 no matter which release it came from.
"""

from __future__ import annotations

__version__ = "0.7.1"  # x-release-please-version

#: Bumped by hand when the shape of
#: :func:`gsblender.agent_interface.python_sdk.tool_catalogue` changes in a way
#: downstream consumers have to notice.
CONTRACT_VERSION = "1.0.0"

#: Version of the asset interchange format understood by ``load_*`` / ``save_*``
#: (PLY / .npz / .splat, including the Benchmark ``asset.npz`` layout).
DATA_FORMAT_VERSION = "1.0.0"

__all__ = ["__version__", "CONTRACT_VERSION", "DATA_FORMAT_VERSION"]
