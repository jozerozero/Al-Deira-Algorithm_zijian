#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: main.py
@time: 06/30/2025 18:30
@desc:
Personalized Suggestion Generator (v2)
------------------------------------------------
Implemented per 2025/06/30 spec:
1.  CLI arguments ``--student_id``, ``--dataset``, ``--bic_penalties`` (+ ``--iteration``)
2.  `prepare_paths(iteration, student_id)` -> ``latest_grade``, ``input_csv`` (grade-level cohort), ``student_to_grade_path``
3.  Identify IVs = all non-demographic columns; allow exclusion list.
4.  Pick 5 worst-percentile IVs for the student and pair each with a question template.
5.  Overall Status tiers based on intra-grade percentile: 0-30 ➜ *At Risk*, 30-80 ➜ *Needs Attention*, 80-100 ➜ *Good Condition*.
6.  Locate causal-graph image for each requested BIC-penalty value.

The module purposely avoids expensive causal computations; it only prepares the
inputs (IV list, status, graph paths) that downstream UI / notebook cells can
consume.
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import argparse
import random
import json
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent # Get the project root directory
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from module1_causal_graph.m1_utils.utils_main import prepare_paths, load_kbza  # type: ignore
from module2_personalized_suggestion.m2_utils.utils_main import locate_graph, prepare_iv_table


def main() -> None:
    parser = argparse.ArgumentParser("Generate personalized suggestion inputs")
    parser.add_argument("--student_id", type=str, default="100000")
    parser.add_argument("--dataset", type=str, default="kbza", choices=["kbza", "cusp"])
    parser.add_argument('--iteration', type=str, default='template', help='dataset iteration folder name, e.g. 3rd_iteration')
    parser.add_argument("--exclusion_json", type=Path, default=None, help="Optional JSON array of extra IV exclusions")
    parser.add_argument("--out_dir", type=Path, default=None, help="Folder to save JSON files used by downstream modules.")
    parser.add_argument('--bic_penalty', type=float, default=2.0, help='BIC L0 penalty value')
    args = parser.parse_args()

    # Load the causal graph for the specified student
    latest_grade, class_csv, _, _ = prepare_paths(args.iteration, args.student_id)
    cohort_df, _, _, _, _ = load_kbza(args.dataset, latest_grade, class_csv, module='module2')
    dot_path = locate_graph(args.dataset, latest_grade, args.bic_penalty)
    
    # ------------------------------------------------------------------
    # PREPARE IV TABLE (with key factors)
    # ------------------------------------------------------------------
    iv_table, pst_list = prepare_iv_table(cohort_df, args.student_id, dot_path)

    # ------------------------------------------------------------------
    # SERIALISE → JSON
    # ------------------------------------------------------------------
    if args.out_dir is None:
        args.out_dir = Path(f"./result/{args.dataset}/suggestions")
        args.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.out_dir / f"personalized_{args.student_id}.json"
    json_payload = {
        "student_id":      args.student_id,
        "dataset":         args.dataset,
        "iteration":       args.iteration,
        "latest_grade":    latest_grade,
        "graph_path":      str(dot_path),
        "iv_suggestions":  iv_table,
    }
    out_file.write_text(
        json.dumps(json_payload, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
