"""Export the machine-consumable tool contract.

Usage::

    python -m gsblender.contract export --out contract.json
    python -m gsblender.contract check --file contract.json

The contract is generated from :mod:`gsblender.agent_interface.tool_contract`;
this module is only the CLI so a CI job can pin it without importing the SDK.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def build() -> Dict[str, Any]:
    from gsblender.agent_interface.tool_contract import contract_document

    return contract_document()


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m gsblender.contract")
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="write the contract as JSON")
    export.add_argument("--out", type=Path, default=None, help="output path (default: stdout)")
    check = sub.add_parser("check", help="fail when a pinned contract differs from the code")
    check.add_argument("--file", type=Path, required=True)
    args = parser.parse_args(argv)

    document = build()
    encoded = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True)

    if args.command == "export":
        if args.out is None:
            print(encoded)
        else:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(encoded + "\n", encoding="utf-8")
        return 0

    if args.command == "check":
        if not args.file.is_file():
            print(f"contract file not found: {args.file}", file=sys.stderr)
            return 2
        pinned = json.loads(args.file.read_text(encoding="utf-8"))
        if pinned != document:
            print("contract drift: regenerate contract.json", file=sys.stderr)
            return 1
        print(f"contract ok ({document['tool_count']} tools, v{document['contract_version']})")
        return 0

    return 2


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
