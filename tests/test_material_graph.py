"""Plan 2 #8 — material IR and node graphs (NT-01 .. NT-08)."""

from __future__ import annotations

import numpy as np


def test_default_graph_reads_back(sdk):
    tree = sdk.get_material_node_tree()
    assert tree["source"] == "ir"
    assert any(n["type"] == "principled" for n in tree["nodes"])
    assert any(n["type"] == "output" for n in tree["nodes"])
    assert tree["parameters"]["roughness"] == 0.5


def test_create_and_connect_nodes(sdk):
    sdk.get_material_node_tree()
    sdk.create_material_node("noise", name="n1", params={"scale": 8.0})
    out = sdk.connect_material_nodes("n1", "bsdf", from_socket="Fac", to_socket="Roughness")
    assert out["links"] == 2
    assert out["applied_to_blender"] is False        # no bpy in tests
    tree = sdk.get_material_node_tree()
    assert any(n["id"] == "n1" for n in tree["nodes"])
    assert any(l["from"] == "n1" for l in tree["links"])


def test_connect_rejects_a_second_link_from_one_socket(sdk):
    sdk.get_material_node_tree()
    sdk.create_material_node("noise", name="n1")
    sdk.connect_material_nodes("n1", "bsdf", "Fac", "Roughness")
    try:
        sdk.connect_material_nodes("n1", "bsdf", "Fac", "Metallic")
    except Exception as exc:
        assert "already connected" in str(exc)
    else:
        raise AssertionError("expected a duplicate-link error")


def test_modify_shader_parameter(sdk):
    sdk.get_material_node_tree()
    out = sdk.modify_shader_parameter("metallic", 0.9)
    assert out["before"] == 0.0 and out["after"] == 0.9
    assert sdk.get_material_node_tree()["parameters"]["metallic"] == 0.9
    try:
        sdk.modify_shader_parameter("nonsense", 1)
    except Exception:
        pass
    else:
        raise AssertionError("unknown parameter must be rejected")


def test_replace_shader_node(sdk):
    sdk.get_material_node_tree()
    sdk.create_material_node("emission", name="glow")
    out = sdk.replace_shader_node("glow", node_type="principled")
    assert out["was"] == "emission" and out["now"] == "principled"


def test_procedural_material_and_bake(sdk):
    g = sdk.session.get()
    sdk.session.selection.masks[g.name] = np.ones(g.count, dtype=bool)
    sdk.create_region("handle", indices=list(range(6000, 7500)))
    made = sdk.create_procedural_material("metal")
    assert "noise" in made["nodes"]
    baked = sdk.bake_material_to_gaussians(graph_id=made["graph"], region_id="handle")
    assert baked["gaussians"] == 1500
    assert abs(g.metallic[6000] - 0.95) < 1e-5
    assert float(g.metallic[:6000].mean()) < 0.5      # the shell was not touched
    from gsblender.core.gaussian import sh_dc_to_rgb

    # the appearance follows too, so a render shows the baked colour
    assert np.allclose(sh_dc_to_rgb(g.sh_dc[6000:6010]), baked["base_color"], atol=0.02)


def test_validate_graph(sdk):
    sdk.get_material_node_tree()
    ok = sdk.validate_material_graph()
    assert ok["valid"] is True
    # remove the surface link -> invalid
    sdk.session.node_tree.graphs["default"].links = []
    bad = sdk.validate_material_graph()
    assert bad["valid"] is False
    assert any("no surface link" in p for p in bad["problems"])


def test_validate_detects_cycles(sdk):
    sdk.get_material_node_tree()
    sdk.create_material_node("mix", name="a")
    sdk.create_material_node("mix", name="b")
    sdk.connect_material_nodes("a", "b", "Result", "A")
    sdk.connect_material_nodes("b", "a", "Result", "B")
    out = sdk.validate_material_graph()
    assert out["valid"] is False
    assert any("cycle" in p for p in out["problems"])


def test_ir_export_is_renderer_neutral(sdk):
    ir = sdk.session.node_tree.to_ir()
    assert ir["spec"] == "gsblender/material-ir/1"
    assert "blender_nodes" in ir["adapters"] and "gaussian_bake" in ir["adapters"]
    assert set(ir["parameters"]) >= {"base_color", "roughness", "metallic"}
