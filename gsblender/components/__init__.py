"""Component tools (GB-09 .. GB-17): decomposition, hierarchy, pivots, assembly.

The engine lives on :class:`gsblender.surface.surface_graph.SurfaceEngine`
(it shares the surface graph and its caches); this package re-exports the
pieces that other modules call directly.
"""

from gsblender.surface.surface_graph import (
    build_components,
    classify_connection,
    estimate_axis,
    estimate_pivot,
    label_texture,
)

__all__ = ["build_components", "classify_connection", "estimate_axis", "estimate_pivot", "label_texture"]
