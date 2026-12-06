"""Command line interface.

::

    gsblender render kettle.ply --out runs/kettle --views 8
    gsblender turntable kettle.ply --frames 60 --out runs/tt
    gsblender mcp --asset kettle.ply          # stdio MCP server
    gsblender serve --asset kettle.ply --port 8765   # HTTP API
    gsblender tools                           # tool catalogue
"""

from __future__ import annotations

import argparse
import json
from typing import List, Optional

from gsblender.agent_interface.python_sdk import GSBlender, tool_specs
from gsblender.core.results import to_jsonable


def _sdk(args) -> GSBlender:
    sdk = GSBlender(workdir=args.workdir)
    if getattr(args, "asset", None):
        sdk.load_asset(args.asset, name=getattr(args, "name", None))
        sdk.focus_object()
    return sdk


def _print(payload) -> None:
    print(json.dumps(to_jsonable(payload), indent=2, ensure_ascii=False))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="gsblender", description="GSBlender command line")
    sub = parser.add_subparsers(dest="cmd")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workdir", default="runs")

    p = sub.add_parser("tools", help="list the tool catalogue")
    p.add_argument("--layer", default=None)
    p.add_argument("--group", default=None)

    p = sub.add_parser("info", parents=[common], help="describe an asset")
    p.add_argument("asset")
    p.add_argument("--name", default=None)

    p = sub.add_parser("render", parents=[common], help="render views of an asset")
    p.add_argument("asset")
    p.add_argument("--name", default=None)
    p.add_argument("--views", type=int, default=1)
    p.add_argument("--resolution", type=int, nargs=2, default=[512, 512])
    p.add_argument("--channels", nargs="*", default=["rgb"])
    p.add_argument("--physical", action="store_true", help="physically shaded render (BRDF + environment)")

    p = sub.add_parser("turntable", parents=[common], help="render a turntable")
    p.add_argument("asset")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--elevation", type=float, nargs=2, default=[-30, 30])

    p = sub.add_parser("mcp", parents=[common], help="run the MCP server")
    p.add_argument("--asset", default=None)
    p.add_argument("--transport", default="stdio", choices=["stdio", "sse"])

    p = sub.add_parser("serve", parents=[common], help="run the HTTP API")
    p.add_argument("--asset", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--allow-python", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "tools":
        _print(tool_specs(args.group, args.layer))
        return 0
    if args.cmd == "info":
        sdk = _sdk(args)
        _print(sdk.get_object_info())
        return 0
    if args.cmd == "render":
        sdk = _sdk(args)
        cam = sdk.session.views.get_camera(None)
        cam.width, cam.height = args.resolution
        sdk.focus_object()
        if args.views > 1:
            sdk.generate_orbit_views(num_views=args.views, resolution=args.resolution)
        outs = []
        names = [c for c in sdk.session.cameras if c.startswith("orbit_")] or [cam.name]
        for cid in names:
            if args.physical:
                outs.append(sdk.session.pipeline.render(cid, None, channels=args.channels + ["alpha"], save=True,
                                                        prefix=cid))
                outs[-1] = outs[-1].describe()
            else:
                obs = sdk.session.perception.render(sdk.session.views.get_camera(cid), None,
                                                    channels=args.channels, save=False)
                sdk.session.perception.save_observation(obs, prefix=cid)
                outs.append(obs.describe())
        _print(outs)
        return 0
    if args.cmd == "turntable":
        sdk = _sdk(args)
        out = sdk.generate_turntable_video(num_frames=args.frames, elevation_range=tuple(args.elevation))
        _print({"frames": out["num_frames"], "directory": out["directory"], "video": out["video"]})
        return 0
    if args.cmd == "mcp":
        from gsblender.agent_interface.mcp_server import main as mcp_main

        mcp_args = ["--workdir", args.workdir, "--transport", args.transport]
        if args.asset:
            mcp_args += ["--asset", args.asset]
        return mcp_main(mcp_args)
    if args.cmd == "serve":
        from gsblender.agent_interface.http_api import GSBlenderHTTP

        sdk = GSBlender(workdir=args.workdir)
        if args.asset:
            # HTTP clients address the object by name; print the name so a
            # caller knows what to send as object_id (it defaults to the stem).
            sdk.load_asset(args.asset)
            sdk.focus_object()
        server = GSBlenderHTTP(sdk=sdk, allow_python=args.allow_python).serve(args.host, args.port)
        print(f"GSBlender HTTP API on http://{args.host}:{args.port}  (state version {sdk.session.version})")
        for obj in sdk.session.list_objects():
            print(f"  object {obj['id']!r}: POST /tools/<name> with "
                  + json.dumps({"object_id": obj["id"]}), flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
