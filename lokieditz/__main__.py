"""python -m lokieditz. The commands that keep the app itself in order work even when a package is broken."""
import sys


def main():
    first = sys.argv[1] if len(sys.argv) > 1 else ""
    if first in ("version", "--version", "-V"):
        from . import __version__
        print("LOKIEDITZ", __version__)
        return 0
    if first in ("update", "uninstall", "add-to-menu"):
        from . import upkeep
        return upkeep.main(sys.argv[1:])
    from .cli import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
