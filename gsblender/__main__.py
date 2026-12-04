"""``python -m gsblender`` entry point (same as the ``gsblender`` command)."""

from gsblender.agent_interface.cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
