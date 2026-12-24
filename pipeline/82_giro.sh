#!/bin/sh
# full pass of the union: ground, readings, graphite steps, classes, sheet. usage: sh pipeline/82_giro.sh [options of 82_unione.py]
cd "$(dirname "$0")/.." && export PYTHONUTF8=1 && python -I pipeline/82a_terreno.py && python -I pipeline/82_unione.py --niente-fogli --toni && python -I pipeline/82b_toni.py && python -I pipeline/82c_classi.py && python -I pipeline/82_unione.py "$@"
