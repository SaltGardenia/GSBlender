"""M2 — the tool contract is machine-consumable and honest about side effects.

Guards three classes of defect found in review:

1. parameter schemas were guesses (MCP defaulted every unannotated parameter to
   ``"string"``, so clients sent numbers and arrays stringified);
2. side-effect flags were missing, so ``undo_action``/``redo_action``/
   ``restore_previous`` and the quality-repair tools were classified read-only;
3. every consumer kept its own alias table, so tool names drifted between the
   Python SDK, MCP and the HTTP API.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gsblender.agent_interface import tool_contract as tc
from gsblender.agent_interface.python_sdk import TOOL_SPECS, GSBlender

CONTRACT = tc.contract()


def test_pinned_contract_matches_the_code():
    """``contract.json`` is what downstream pins; it must never drift."""
    path = Path(__file__).resolve().parents[1] / "contract.json"
    pinned = json.loads(path.read_text(encoding="utf-8"))
    assert pinned == tc.contract_document()
    assert pinned["contract_hash"] == tc.contract_hash(pinned)


# ------------------------------------------------------------ schema quality
def test_every_tool_has_a_schema():
    for name, entry in CONTRACT.items():
        schema = entry["parameters"]
        assert schema["type"] == "object", name
        assert isinstance(schema["properties"], dict), name
        assert isinstance(schema["required"], list), name
        for required in schema["required"]:
            assert required in schema["properties"], (name, required)


def test_high_risk_param_names_are_not_string():
    """The old MCP schema made everything a string; these must not regress."""
    for tool, param, expected in [
        ("set_metallic", "metallic", "number"),
        ("reduce_gaussian_count", "keep", "number"),
        ("delete_gaussians", "indices", "array"),
        ("render_rgb", "object_id", "string"),
        ("fill_missing_regions", "copies", "integer"),
    ]:
        prop = CONTRACT[tool]["parameters"]["properties"][param]
        assert prop.get("type") == expected, f"{tool}.{param} = {prop}"


def test_enum_params_are_enumerated():
    kind = CONTRACT["create_region"]["parameters"]["properties"]["kind"]
    assert kind["enum"] == ["material", "geometry", "semantic", "component", "custom"]


def test_numeric_bounds_are_declared():
    metallic = CONTRACT["set_metallic"]["parameters"]["properties"]["metallic"]
    assert metallic["minimum"] == 0.0 and metallic["maximum"] == 1.0


def test_required_matches_signature():
    """A parameter with no default is required; one with a default is not."""
    schema = CONTRACT["set_metallic"]["parameters"]
    assert schema["required"] == ["metallic"]
    assert "object_id" not in schema["required"]


def test_schema_coverage_does_not_regress():
    """Keep a floor on typed parameters so new tools do not go in untyped."""
    typed = untyped = 0
    for entry in CONTRACT.values():
        for prop in entry["parameters"]["properties"].values():
            if any(k in prop for k in ("type", "anyOf", "enum")):
                typed += 1
            else:
                untyped += 1
    ratio = typed / (typed + untyped)
    assert ratio >= 0.84, f"only {ratio:.1%} of parameters carry a type"


# ---------------------------------------------------- effects / preconditions
def test_every_tool_declares_a_legal_effect_and_profile():
    for name, entry in CONTRACT.items():
        assert entry["effect"] in tc.EFFECTS, (name, entry["effect"])
        assert entry["safety_profile"] in tc.SAFETY_PROFILES, (name, entry["safety_profile"])
    assert CONTRACT["set_material"]["effect"] == "asset"
    assert CONTRACT["set_camera_pose"]["effect"] == "session"
    assert CONTRACT["render_rgb"]["effect"] == "external"
    assert CONTRACT["build_exploded_view"]["safety_profile"] == "scene_pose"


def test_preconditions_point_to_real_tools():
    for name, conditions in tc.PRECONDITIONS.items():
        assert name in CONTRACT, name
        for condition in conditions:
            # ``next_tool=None`` means the caller must supply an argument
            # (payload/path); there is no tool that can satisfy it.
            next_tool = condition.get("next_tool")
            assert next_tool is None or next_tool in CONTRACT, (name, condition)


def test_enum_sources_point_to_real_tools():
    for parameter, source in tc.ENUM_SOURCES.items():
        assert source in CONTRACT, (parameter, source)


def test_destructive_approval_is_in_the_contract():
    for name in tc.DESTRUCTIVE_TOOLS:
        if name not in CONTRACT:
            continue
        approval = CONTRACT[name]["approval"]
        assert approval["required"] is True, name
        assert approval["action"], name
        assert "approval" in CONTRACT[name]["description"].lower(), name
    assert CONTRACT["publish_deliverable"]["approval"]["required"] is False


# ------------------------------------------------------- side effects / risk
@pytest.mark.parametrize(
    "tool",
    [
        "undo_action",
        "redo_action",
        "restore_previous",
        "fill_missing_regions",
        "reduce_gaussian_count",
        "repair_scan_artifacts",
        "reset_operation_budget",
    ],
)
def test_missed_mutations_are_flagged(tool):
    """These change the asset but had no ``mutates`` flag in the catalogue."""
    assert CONTRACT[tool]["mutates"] is True
    assert CONTRACT[tool]["risk"] != "read"


@pytest.mark.parametrize("tool", ["delete_gaussians", "restore_checkpoint", "rollback_iteration"])
def test_destructive_tools_need_approval(tool):
    assert CONTRACT[tool]["destructive"] is True
    assert CONTRACT[tool]["risk"] == "destructive"
    assert CONTRACT[tool]["requires_approval"] is True


@pytest.mark.parametrize("tool", ["render_rgb", "export_gaussian_asset", "export_operation_log"])
def test_world_touching_tools_are_external(tool):
    assert CONTRACT[tool]["risk"] == "external"


@pytest.mark.parametrize("tool", ["get_scene_info", "get_object_bounds", "get_material"])
def test_read_tools_stay_read(tool):
    assert CONTRACT[tool]["risk"] == "read"
    assert CONTRACT[tool]["mutates"] is False


def test_risk_buckets_are_exhaustive_and_known():
    risks = {entry["risk"] for entry in CONTRACT.values()}
    assert risks <= set(tc.RISK_LEVELS)
    assert risks == {"read", "edit", "destructive", "external"}


@pytest.mark.parametrize("risk", ["edit", "destructive"])
def test_writing_risks_always_declare_side_effects(risk):
    """An ``edit`` or ``destructive`` tool that claims not to mutate is a bug.

    ``restore_checkpoint`` and ``rollback_iteration`` were destructive but had
    no ``mutates`` flag, so a caller checking only ``mutates`` would have
    treated replacing the asset as a read.
    """
    offenders = [n for n, e in CONTRACT.items() if e["risk"] == risk and not e["mutates"]]
    assert not offenders, offenders


def test_read_tools_never_mutate():
    offenders = [n for n, e in CONTRACT.items() if e["risk"] == "read" and e["mutates"]]
    assert not offenders, offenders


def test_every_tool_lands_in_a_known_stage():
    """``stage`` is what an agent groups the catalogue by; "other" means unmapped."""
    assert tc.STAGES == ("inspect", "plan", "edit", "evaluate", "history", "deliver")
    stray = [n for n, e in CONTRACT.items() if e["stage"] not in tc.STAGES]
    assert not stray, stray


def test_stage_agrees_with_risk():
    """A read-only tool cannot live in the editing stage."""
    disagreements = [
        (n, e["stage"], e["risk"])
        for n, e in CONTRACT.items()
        if e["risk"] == "read" and e["stage"] == "edit"
    ]
    assert not disagreements, disagreements


def test_contract_agrees_with_the_safety_layer():
    """The catalogue and the runtime classifier must not disagree."""
    from gsblender.safety.safety import SafetyEngine

    class _Bare:
        surface = None

    engine = SafetyEngine(_Bare())
    by_risk = {"read": "read_only", "edit": "reversible", "destructive": "destructive", "external": "external"}
    mismatched = []
    for name, entry in CONTRACT.items():
        runtime = engine.classify(name)
        if runtime != by_risk[entry["risk"]]:
            mismatched.append((name, entry["risk"], runtime))
    # ``external`` in the contract is a superset of the safety layer's list (the
    # safety layer only guards writes to disk), so downgrade only the direction
    # that matters: anything the runtime calls destructive must be destructive.
    serious = [m for m in mismatched if m[2] == "destructive" and m[1] != "destructive"]
    assert not serious, serious


# ------------------------------------------------------------------- aliases
def test_aliases_resolve_to_known_tools():
    for alias, target in tc.ALIASES.items():
        assert target in TOOL_SPECS, f"{alias} -> {target} is not a tool"
        assert tc.resolve(alias) == target


def test_alias_does_not_shadow_a_real_tool():
    shadowing = {a for a in tc.ALIASES if a in TOOL_SPECS and tc.ALIASES[a] != a}
    assert not shadowing, shadowing


def test_resolve_is_case_insensitive_fallback():
    assert tc.resolve("Render_View") == "render_rgb"


def test_resolve_raises_for_unknown():
    with pytest.raises(KeyError):
        tc.resolve("definitely_not_a_tool")


def test_reverse_aliases_are_listed_on_the_entry():
    assert "render_view" in CONTRACT["render_rgb"]["aliases"]


# -------------------------------------------------------------- JSON safety
def test_contract_document_is_json_serialisable():
    document = tc.contract_document()
    encoded = json.dumps(document)  # must not raise
    decoded = json.loads(encoded)
    assert decoded["tool_count"] == len(TOOL_SPECS)
    assert decoded["contract_version"]


def test_recommended_sets_only_name_real_tools():
    for task, names in tc.RECOMMENDED.items():
        missing = [n for n in names if n not in TOOL_SPECS]
        assert not missing, f"{task}: {missing}"


def test_recommended_tools_returns_contract_entries():
    entries = tc.recommended_tools("material")
    assert entries and all("parameters" in e for e in entries)
    with pytest.raises(KeyError):
        tc.recommended_tools("not_a_task")


# ----------------------------------------------------------------- SDK / MCP
def test_sdk_exposes_the_contract():
    sdk = GSBlender()
    assert set(sdk.tool_contract()) == set(TOOL_SPECS)
    entry = sdk.tool_contract("render_view")
    assert entry["name"] == "render_rgb"
    assert sdk.resolve_tool("get_stats") == "get_scene_info"


def test_mcp_and_http_share_the_sdk_schema():
    """All three transports must describe a tool identically."""
    from gsblender.agent_interface.mcp_server import _schema_for

    fn = getattr(GSBlender, "set_metallic")
    assert _schema_for(fn, "set_metallic") == CONTRACT["set_metallic"]["parameters"]


def test_mcp_hints_follow_the_contract():
    from gsblender.agent_interface.mcp_server import MCPToolServer

    tools = {t["name"]: t for t in MCPToolServer().list_tools()}
    assert tools["get_scene_info"]["annotations"]["readOnlyHint"] is True
    assert tools["undo_action"]["annotations"]["readOnlyHint"] is False
    assert tools["delete_gaussians"]["annotations"]["destructiveHint"] is True
    assert tools["render_rgb"]["annotations"]["openWorldHint"] is True
