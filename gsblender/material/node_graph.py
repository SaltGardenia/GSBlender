"""Material IR and node graphs (plan 2, #8 · MG-91 .. MG-98 in the catalogue).

Blender materials are shader node trees; IRGS and the toolkit's own renderer
consume a handful of PBR scalars per gaussian.  Without a common description
every feature ends up bound to one renderer, so this module keeps a small,
renderer-neutral **material IR**: BSDF parameters, textures, node graphs and
the mapping between them, with explicit adapters:

* :class:`EeveeAdapter` / Blender node graphs - reads and writes the node tree
  when Blender is available (``bpy`` importable), and records what would have
  been created otherwise;
* :class:`GaussianAdapter` - bakes IR parameters into the per-gaussian material
  the rasteriser and IRGS use (``bake_material_to_gaussians``).

Graphs edited here can be validated (unconnected inputs, cycles, unsupported
nodes) before they are ever applied to a scene.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from gsblender.core.results import GSBlenderError

#: BSDF parameters the toolkit understands, with neutral defaults
PARAMETERS = ("base_color", "roughness", "metallic", "specular", "emission", "alpha")
DEFAULTS = {
    "base_color": (0.8, 0.8, 0.8),
    "roughness": 0.5,
    "metallic": 0.0,
    "specular": 0.5,
    "emission": (0.0, 0.0, 0.0),
    "alpha": 1.0,
}

#: node types the IR can represent and their Blender equivalents
NODE_TYPES = {
    "principled": "ShaderNodeBsdfPrincipled",
    "output": "ShaderNodeOutputMaterial",
    "attribute": "ShaderNodeAttribute",
    "texture": "ShaderNodeTexImage",
    "noise": "ShaderNodeTexNoise",
    "ramp": "ShaderNodeValToRGB",
    "mix": "ShaderNodeMix",
    "math": "ShaderNodeMath",
    "texcoord": "ShaderNodeTexCoord",
    "bump": "ShaderNodeBump",
    "normal_map": "ShaderNodeNormalMap",
    "emission": "ShaderNodeEmission",
}


@dataclass
class Node:
    id: str
    type: str
    params: Dict[str, Any] = field(default_factory=dict)
    inputs: Dict[str, Any] = field(default_factory=dict)   # socket -> literal value

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "type": self.type, "params": dict(self.params),
                "inputs": dict(self.inputs)}


@dataclass
class MaterialGraph:
    name: str
    nodes: Dict[str, Node] = field(default_factory=dict)
    links: List[Dict[str, str]] = field(default_factory=list)   # {from, from_socket, to, to_socket}

    @classmethod
    def default(cls, name: str = "GSB_Material") -> "MaterialGraph":
        g = cls(name=name)
        g.nodes["bsdf"] = Node("bsdf", "principled", inputs=dict(DEFAULTS))
        g.nodes["out"] = Node("out", "output", inputs={"surface": None})
        g.links.append({"from": "bsdf", "from_socket": "BSDF", "to": "out", "to_socket": "surface"})
        return g

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "nodes": [n.to_dict() for n in self.nodes.values()],
                "links": list(self.links)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MaterialGraph":
        g = cls(name=d.get("name", "GSB_Material"))
        for n in d.get("nodes", []):
            g.nodes[n["id"]] = Node(n["id"], n["type"], dict(n.get("params", {})),
                                    dict(n.get("inputs", {})))
        g.links = [dict(x) for x in d.get("links", [])]
        return g

    def clone(self, name: Optional[str] = None) -> "MaterialGraph":
        out = copy.deepcopy(self)
        if name:
            out.name = name
        return out


class MaterialNodeTree:
    """MG-* material node graphs for one session."""

    def __init__(self, session):
        self.session = session
        self.graphs: Dict[str, MaterialGraph] = {}
        #: node-tree graphs backed by a real Blender material name
        self.blender_materials: Dict[str, str] = {}

    # ------------------------------------------------------------ plumbing
    def _graph(self, graph_id: Optional[str]) -> MaterialGraph:
        if graph_id is None:
            if not self.graphs:
                self.graphs["default"] = MaterialGraph.default()
            return self.graphs.get("default")
        if graph_id not in self.graphs:
            raise GSBlenderError(f"material graph {graph_id!r} not found", code="not_found")
        return self.graphs[graph_id]

    def _blender(self):
        try:
            import bpy  # type: ignore

            return bpy
        except Exception:
            return None

    def _principled(self, graph: MaterialGraph) -> Optional[Node]:
        for node in graph.nodes.values():
            if node.type == "principled":
                return node
        return None

    # ------------------------------------------------------------ MAT-01
    def get_material_node_tree(self, material=None, graph_id: Optional[str] = None) -> Dict[str, Any]:
        """The IR graph of a material, read from Blender when one is named."""
        if material is not None:
            bpy = self._blender()
            if bpy is not None:
                mat = bpy.data.materials.get(material)
                if mat is not None and mat.use_nodes:
                    return self._read_blender(mat)
            if material in self.graphs:
                graph_id = material
        graph = self._graph(graph_id)
        params = self._principled(graph).inputs if self._principled(graph) else {}
        return {"graph": graph.name, "nodes": graph.to_dict()["nodes"], "links": graph.links,
                "parameters": {k: params.get(k, DEFAULTS[k]) for k in PARAMETERS if k in DEFAULTS},
                "source": "ir"}

    def _read_blender(self, mat) -> Dict[str, Any]:
        nodes = []
        links = []
        bsdf = None
        for node in mat.node_tree.nodes:
            ntype = next((t for t, b in NODE_TYPES.items() if b == node.bl_idname), "unsupported")
            entry = {"id": node.name, "type": ntype, "blender": node.bl_idname}
            if node.bl_idname == "ShaderNodeBsdfPrincipled":
                bsdf = node
                entry["inputs"] = {k: self._socket_value(node.inputs.get(k)) for k in
                                   ("Base Color", "Roughness", "Metallic", "Alpha")}
            nodes.append(entry)
        for link in mat.node_tree.links:
            links.append({"from": link.from_node.name, "from_socket": link.from_socket.name,
                          "to": link.to_node.name, "to_socket": link.to_socket.name})
        params = dict(DEFAULTS)
        if bsdf is not None:
            params["base_color"] = tuple(bsdf.inputs["Base Color"].default_value[:3])
            params["roughness"] = float(bsdf.inputs["Roughness"].default_value)
            params["metallic"] = float(bsdf.inputs["Metallic"].default_value)
        return {"graph": mat.name, "nodes": nodes, "links": links, "parameters": params,
                "source": "blender"}

    def _socket_value(self, socket) -> Any:
        if socket is None:
            return None
        if socket.is_linked:
            return {"linked": True}
        value = getattr(socket, "default_value", None)
        if value is None:
            return None
        try:
            return list(value) if hasattr(value, "__len__") else float(value)
        except Exception:
            return None

    # ------------------------------------------------------------ MAT-02
    def create_material_node(self, node_type: str, params: Optional[Dict[str, Any]] = None,
                             inputs: Optional[Dict[str, Any]] = None,
                             graph_id: Optional[str] = None, name: Optional[str] = None) -> Dict[str, Any]:
        graph = self._graph(graph_id)
        if node_type not in NODE_TYPES:
            raise GSBlenderError(f"unknown node type {node_type!r}; supported: {sorted(NODE_TYPES)}",
                                 code="bad_node_type")
        node_id = name or f"{node_type}_{uuid.uuid4().hex[:4]}"
        if node_id in graph.nodes:
            raise GSBlenderError(f"node {node_id!r} already exists", code="exists")
        graph.nodes[node_id] = Node(node_id, node_type, dict(params or {}), dict(inputs or {}))
        return {"graph": graph.name, "node": node_id, "type": node_type,
                "nodes": sorted(graph.nodes)}

    # ------------------------------------------------------------ MAT-03
    def connect_material_nodes(self, from_node: str, to_node: str, from_socket: str = "Color",
                               to_socket: str = "Base Color", graph_id: Optional[str] = None) -> Dict[str, Any]:
        graph = self._graph(graph_id)
        for n in (from_node, to_node):
            if n not in graph.nodes:
                raise GSBlenderError(f"node {n!r} does not exist", code="not_found")
        # one socket has at most one outgoing link in the IR, like Blender
        if any(l["from"] == from_node and l["from_socket"] == from_socket for l in graph.links):
            raise GSBlenderError(f"{from_node}.{from_socket} is already connected", code="exists")
        graph.links.append({"from": from_node, "from_socket": from_socket,
                            "to": to_node, "to_socket": to_socket})
        bpy = self._blender()
        applied = False
        if bpy is not None and graph.name in self.blender_materials:
            mat = bpy.data.materials.get(self.blender_materials[graph.name])
            if mat is not None:
                self._apply_links(mat, graph)
                applied = True
        return {"graph": graph.name, "link": graph.links[-1], "links": len(graph.links),
                "applied_to_blender": applied}

    # ------------------------------------------------------------ MAT-04
    def modify_shader_parameter(self, parameter: str, value, node: Optional[str] = None,
                                graph_id: Optional[str] = None) -> Dict[str, Any]:
        graph = self._graph(graph_id)
        if parameter not in DEFAULTS:
            raise GSBlenderError(f"unknown parameter {parameter!r}; supported: {list(PARAMETERS)}",
                                 code="bad_parameter")
        node_id = node or ("bsdf" if "bsdf" in graph.nodes else next(
            (n.id for n in graph.nodes.values() if n.type == "principled"), None))
        if node_id is None:
            raise GSBlenderError("graph has no BSDF node to modify", code="no_bsdf")
        before = graph.nodes[node_id].inputs.get(parameter, DEFAULTS[parameter])
        graph.nodes[node_id].inputs[parameter] = value
        applied = self._push_to_blender(graph, node_id, parameter, value)
        return {"graph": graph.name, "node": node_id, "parameter": parameter,
                "before": before, "after": value, "applied_to_blender": applied}

    def _push_to_blender(self, graph, node_id, parameter, value) -> bool:
        bpy = self._blender()
        if bpy is None or graph.name not in self.blender_materials:
            return False
        mat = bpy.data.materials.get(self.blender_materials[graph.name])
        node = getattr(mat, "node_tree", None) and mat.node_tree.nodes.get(node_id)
        if node is None:
            return False
        socket_name = {"base_color": "Base Color", "roughness": "Roughness", "metallic": "Metallic",
                       "alpha": "Alpha", "specular": "Specular IOR Level",
                       "emission": "Emission Color"}.get(parameter)
        socket = node.inputs.get(socket_name) if socket_name else None
        if socket is None:
            return False
        try:
            if parameter in ("base_color", "emission"):
                socket.default_value = (*[float(v) for v in np.asarray(value, float)[:3]], 1.0)
            else:
                socket.default_value = float(value)
            return True
        except Exception:
            return False

    def _apply_links(self, mat, graph) -> None:
        tree = mat.node_tree
        for link in graph.links:
            src = tree.nodes.get(link["from"])
            dst = tree.nodes.get(link["to"])
            if src is None or dst is None:
                continue
            out = src.outputs.get(link["from_socket"])
            inp = dst.inputs.get(link["to_socket"])
            if out is not None and inp is not None:
                tree.links.new(out, inp)

    # ------------------------------------------------------------ MAT-05
    def replace_shader_node(self, node: str, node_type: str = "principled",
                            params: Optional[Dict[str, Any]] = None,
                            graph_id: Optional[str] = None) -> Dict[str, Any]:
        graph = self._graph(graph_id)
        if node not in graph.nodes:
            raise GSBlenderError(f"node {node!r} does not exist", code="not_found")
        if node_type not in NODE_TYPES:
            raise GSBlenderError(f"unknown node type {node_type!r}", code="bad_node_type")
        old = graph.nodes[node]
        graph.nodes[node] = Node(node, node_type, dict(params or old.params), dict(old.inputs))
        return {"graph": graph.name, "node": node, "was": old.type, "now": node_type}

    # ------------------------------------------------------------ MAT-06
    def create_procedural_material(self, preset: str = "metal", name: Optional[str] = None,
                                   graph_id: Optional[str] = None) -> Dict[str, Any]:
        """A small, standard node graph for a common material family."""
        presets = {
            "metal": {"base_color": (0.85, 0.72, 0.35), "metallic": 0.95, "roughness": 0.25},
            "matte": {"base_color": (0.55, 0.55, 0.58), "metallic": 0.0, "roughness": 0.9},
            "plastic": {"base_color": (0.9, 0.15, 0.15), "metallic": 0.0, "roughness": 0.35,
                        "specular": 0.5},
            "ceramic": {"base_color": (0.95, 0.95, 0.9), "metallic": 0.0, "roughness": 0.15},
        }
        if preset not in presets:
            raise GSBlenderError(f"unknown preset {preset!r}; supported: {sorted(presets)}", code="bad_preset")
        graph = MaterialGraph.default(name=name or f"procedural_{preset}")
        graph.nodes["bsdf"].inputs.update(presets[preset])
        graph.nodes["noise"] = Node("noise", "noise", params={"scale": 12.0, "detail": 2.0})
        graph.nodes["rough_ramp"] = Node("rough_ramp", "ramp",
                                         params={"from": presets[preset]["roughness"] * 0.7,
                                                 "to": min(1.0, presets[preset]["roughness"] * 1.3)})
        graph.links += [
            {"from": "noise", "from_socket": "Fac", "to": "rough_ramp", "to_socket": "Fac"},
            {"from": "rough_ramp", "from_socket": "Color", "to": "bsdf", "to_socket": "Roughness"},
        ]
        graph_id = graph.name
        self.graphs[graph_id] = graph
        bpy = self._blender()
        applied = False
        if bpy is not None:
            try:
                mat = bpy.data.materials.new(graph.name)
                mat.use_nodes = True
                tree = mat.node_tree
                bsdf = tree.nodes.get("Principled BSDF") or next(
                    n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
                bsdf.inputs["Base Color"].default_value = (*presets[preset]["base_color"], 1.0)
                bsdf.inputs["Metallic"].default_value = presets[preset]["metallic"]
                bsdf.inputs["Roughness"].default_value = presets[preset]["roughness"]
                noise = tree.nodes.new("ShaderNodeTexNoise")
                noise.name = "noise"
                noise.inputs["Scale"].default_value = 12.0
                ramp = tree.nodes.new("ShaderNodeValToRGB")
                ramp.name = "rough_ramp"
                ramp.color_ramp.elements[0].position = 0.0
                ramp.color_ramp.elements[0].color = (presets[preset]["roughness"] * 0.7,) * 3 + (1.0,)
                ramp.color_ramp.elements[1].color = (min(1.0, presets[preset]["roughness"] * 1.3),) * 3 + (1.0,)
                tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
                tree.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
                self.blender_materials[graph_id] = mat.name
                applied = True
            except Exception:
                applied = False
        return {"graph": graph_id, "preset": preset, "nodes": sorted(graph.nodes),
                "links": len(graph.links), "applied_to_blender": applied}

    # ------------------------------------------------------------ MAT-07
    def bake_material_to_gaussians(self, graph_id: Optional[str] = None, object_id: Optional[str] = None,
                                   region_id: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate the graph's parameters into the per-gaussian material arrays."""
        g = self.session.get(object_id)
        graph = self._graph(graph_id)
        bsdf = self._principled(graph)
        if bsdf is None:
            raise GSBlenderError("graph has no BSDF node to bake", code="no_bsdf")
        params = bsdf.inputs
        rows = (np.nonzero(self.session.region_manager.set_for(g.name).mask(region_id) & ~g.deleted)[0]
                if region_id is not None else np.nonzero(~g.deleted)[0])
        # a texture/noise drive on roughness is evaluated at the centroid colour
        rough = float(params.get("roughness", DEFAULTS["roughness"]))
        for link in graph.links:
            if link["to"] == bsdf.id and link["to_socket"] == "Roughness":
                src = graph.nodes.get(link["from"])
                if src is not None and src.type == "ramp":
                    rough = float(np.mean([src.params.get("from", rough), src.params.get("to", rough)]))
        metallic = float(params.get("metallic", DEFAULTS["metallic"]))
        base = np.asarray(params.get("base_color", DEFAULTS["base_color"]), dtype=np.float32)[:3]
        from gsblender.core.gaussian import rgb_to_sh_dc

        def fn():
            albedo = np.array(g.albedo)
            albedo[rows] = base
            g.albedo = albedo
            sh = g.sh_dc.copy()
            sh[rows] = rgb_to_sh_dc(base)
            g.sh_dc = sh
            r = np.array(g.roughness)
            r[rows] = np.clip(rough, 0.0, 1.0)
            g.roughness = r
            m = np.array(g.metallic)
            m[rows] = np.clip(metallic, 0.0, 1.0)
            g.metallic = m
            g.metadata["material_status"] = "baked_from_graph"

        # through the action log: a bake rewrites albedo, SH, roughness and
        # metallic and used to leave no record, so undo could not bring it back
        actions = self.session.actions
        before = actions.snapshot()
        fn()
        rec = actions.commit("bake_material_to_graph", region_id or g.name,
                             {"indices": rows, "graph": graph.name}, before, indices=rows)
        return {"object": g.name, "region": region_id, "graph": graph.name, "gaussians": int(len(rows)),
                "base_color": base.tolist(), "roughness": rough, "metallic": metallic,
                "action_id": rec.action_id, "state_version": self.session.version,
                "mapping": "Principled BSDF -> per-gaussian albedo / roughness / metallic"}

    # ------------------------------------------------------------ MAT-08
    def validate_material_graph(self, graph_id: Optional[str] = None) -> Dict[str, Any]:
        """Structural check before a graph is applied anywhere."""
        graph = self._graph(graph_id)
        problems: List[str] = []
        warnings: List[str] = []
        if any(n.type == "unsupported" for n in graph.nodes.values()):
            warnings.append("graph came from Blender and contains unsupported nodes")
        outputs = [n for n in graph.nodes.values() if n.type == "output"]
        if not outputs:
            problems.append("no material output node")
        for out in outputs:
            linked = [l for l in graph.links if l["to"] == out.id]
            if not linked:
                problems.append(f"output {out.id!r} has no surface link")
        if self._principled(graph) is None:
            problems.append("no BSDF node")
        ids = set(graph.nodes)
        for link in graph.links:
            if link["from"] not in ids or link["to"] not in ids:
                problems.append(f"link {link['from']}->{link['to']} references a missing node")
        # cycles
        adj: Dict[str, List[str]] = {}
        for link in graph.links:
            adj.setdefault(link["from"], []).append(link["to"])
        state: Dict[str, int] = {}

        def visit(n: str) -> bool:
            state[n] = 1
            for m in adj.get(n, []):
                if state.get(m) == 1:
                    return True
                if state.get(m) is None and visit(m):
                    return True
            state[n] = 2
            return False

        for node in ids:
            if state.get(node) is None and visit(node):
                problems.append("graph contains a cycle")
                break
        return {"graph": graph.name, "valid": not problems, "problems": problems,
                "warnings": warnings, "nodes": len(graph.nodes), "links": len(graph.links)}

    # ------------------------------------------------------------ IR export
    def to_ir(self, graph_id: Optional[str] = None) -> Dict[str, Any]:
        """The renderer-neutral IR: parameters + the graph + its source."""
        tree = self.get_material_node_tree(graph_id=graph_id)
        return {
            "spec": "gsblender/material-ir/1",
            "graph": tree["graph"],
            "parameters": tree["parameters"],
            "nodes": tree["nodes"],
            "links": tree["links"],
            "adapters": ["blender_nodes", "gaussian_bake", "irgs_brdf"],
        }
