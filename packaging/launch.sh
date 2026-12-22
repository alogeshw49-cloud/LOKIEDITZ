#!/bin/sh
# Starts LOKIEDITZ from its own folder, wherever that is.
here="$(dirname "$(readlink -f "$0")")"
if [ $# -eq 0 ]; then set -- gui; fi
exec "$here/python/bin/python3.12" -I -c 'import sys; sys.path.insert(0, sys.argv.pop(1)); sys.argv[0] = "lokieditz"; from lokieditz.__main__ import main; sys.exit(main())' "$here" "$@"
