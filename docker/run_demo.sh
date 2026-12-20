#!/bin/sh
# Default entry point: runs docker/demo.py (see its docstring for the stages).
#   run_demo.sh                 table1 eval        (about 5 min)
#   run_demo.sh table1 eval train                 (+ max-margin IRL, ~35 min more)
#   run_demo.sh all             table1 eval train effort (effort stage: hours)
set -e
exec python3 "$(dirname "$0")/demo.py" "$@"
