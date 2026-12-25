#!/bin/sh
# full pass of the union: ground (only for a section), readings, graphite steps, classes, sheet. usage: sh pipeline/82_giro.sh --sheet NAME [options of 82_unione.py]
[ "$1" = "--sheet" ] && { export SHEET="$2"; shift 2; }
cd "$(dirname "$0")/.." && export PYTHONUTF8=1 && T="$(python -I pipeline/tavola.py)" && { [ "$(python -I pipeline/tavola.py drawing.cut_section)" != "true" ] || python -I "$T/scripts/82a_terreno.py"; } && python -I pipeline/82_unione.py --niente-fogli --toni && python -I pipeline/82b_toni.py && python -I pipeline/82c_classi.py && python -I pipeline/82_unione.py "$@"
