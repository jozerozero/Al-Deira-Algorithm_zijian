#!/usr/bin/env bash
set -euo pipefail
###############################################################################
# Script: run_all.sh
# Description:
#   This script sequentially executes the causal graph modules in the project.
#   It runs 'kg1/kg2' first, followed by 'g1' through 'g12',
#   for each of the methods: "init_mvpc", "init_mvges", and "init_mvfci".
#   All grades are now handled by a unified Python script: run_grade.py
#
# Usage:
#   1. Open Git Bash.
#   2. From the project root directory, run:
#        Windows: bash modules/module1_causal_graph/run_all.sh
#        Mac: export JAVA_HOME=/opt/homebrew/opt/openjdk@17
#                 export PATH="$JAVA_HOME/bin:$PATH"
#                 /opt/homebrew/bin/bash modules/module1_causal_graph/run_all.sh
#
# Notes:
#   - Ensure that the Python environment has all required dependencies installed.
#   - Execute the script from the project root directory to maintain correct module paths.

###############################################################################

# 方法数组
methods=("init_mvges")
# methods=("init_mvpc" "init_mvges" "init_mvfci")

run_one() {
  local grade="$1" method="$2"
  python -m modules.module1_causal_graph.run_grade \
    --grade="$grade" \
    --methods="$method"
}

# # KG1, KG2
# for grade in kg1 kg2; do
#   for method in "${methods[@]}"; do
#     run_one "$grade" "$method"
#   done
# done

# G1..G12
for i in {8..8}; do
  grade="g$i"
  for method in "${methods[@]}"; do
    run_one "$grade" "$method"
  done
done