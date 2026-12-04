"""A tiny agent-style loop: observe -> decide -> edit -> verify -> accept/rollback.

The "decision" here is a simple rule (make every achromatic region slightly
rougher); a real agent would call a VLM on the rendered views instead.  The
value is the *contract*: every edit is validated, executed transactionally,
verified against a metric and rolled back automatically if it does not help.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


import numpy as np  # noqa: E402

from gsblender.agent_interface.python_sdk import GSBlender  # noqa: E402

sdk = GSBlender(workdir="runs/agent_loop")
sdk.load_asset("data/3DGS/teapot_yellow_iter30000.ply", name="teapot")
sdk.focus_object()
sdk.set_iteration_limit(3)
sdk.set_operation_budget(40)

for it in range(3):
    sdk.session.control.begin()
    rgb_before = sdk.render_rgb()["files"]["rgb"]
    info = sdk.get_gaussian_material()
    chroma = float(np.mean(np.ptp(info["albedo"]["mean"])))
    plan = {"action": "set_roughness", "args": {"roughness": 0.35}} if chroma < 0.1 else {
        "action": "set_albedo", "args": {"albedo": [0.9, 0.85, 0.7]}}
    check = sdk.validate_action(plan["action"], plan["args"])
    if not check["valid"]:
        print("skipped", check)
        continue
    result = sdk.execute_action(plan["action"], plan["args"], verify=lambda res, s: res["updated"] > 0)
    print(f"iteration {it}: {plan['action']} verified={result.verified} accepted={result.accepted}")
    if not result.accepted:
        continue
    after = sdk.evaluate_novel_view()
    print("novel view coverage", round(after["coverage"], 3), "render_before", rgb_before)
    if it == 1:
        sdk.undo_action()
        print("undone iteration 1")

print("history:", sdk.get_operation_history()["total"], "actions")
print("status:", sdk.get_task_status()["state"])
