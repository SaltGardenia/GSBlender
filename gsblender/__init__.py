"""GSBlender — AI-native toolkit for 3D Gaussian Splatting assets in Blender.

Layer naming follows the development plan:

- **GSBlender Core**: :mod:`gsblender.core` — data model and low level ops.
- **GSBlender Perception**: :mod:`gsblender.perception` — cameras, rendering,
  Gaussian ID maps.
- **GSBlender Selection**: :mod:`gsblender.selection` — Gaussian / region
  selection.
- **GSBlender Editing**: :mod:`gsblender.material`, :mod:`gsblender.geometry`.
- **GSBlender Rendering**: :mod:`gsblender.renderer` — physical rendering,
  relighting, AOV, IRGS adapter.
- **GSBlender Evaluation**: :mod:`gsblender.evaluation` — metrics and
  diagnostics.
- **GSBlender History**: :mod:`gsblender.history` — transactions, undo,
  checkpoints.
- **GSBlender Agent API**: :mod:`gsblender.agent_interface` — Python SDK, MCP
  server and HTTP API.
"""

from gsblender._version import __version__

__all__ = ["__version__"]
