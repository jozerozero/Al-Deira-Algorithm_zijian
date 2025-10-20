#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: run_g1.py
@time: 08/15/2025 16:12
@desc: This script processes the dataset 'G1.csv' (shape: 21 rows × 50 columns),
which contains a LARGE amount of missing values.

Key points:
1. The dataset can be initialized using either:
   - MVPC method (init → run rank), which allows adding background knowledge.
   - MVGES method (init → run rank), which does NOT allow adding background knowledge.
2. The data spans the 2324~2425 academic years, covering four terms, so the temporal effects need to be considered.
3. The features from the 2324 academic year are all related to KG, while the data from the 2425 academic year are all related to CYCLE1.
4. 8 out of 21 students are transfers, so they do not have data for the 2324 academic year.

Run command example:
python -m modules.module1_causal_graph.run_g1 --methods="init_mvpc"
python -m modules.module1_causal_graph.run_g1 --methods="init_mvges"
python -m modules.module1_causal_graph.run_g1 --methods="init_mvfci" # fillin with median
"""
import argparse
import json
import traceback
import logging, sys
from pathlib import Path
from modules.module1_causal_graph.rlcd.rlcd_pipeline import run_kbza, run_cusp
from modules.module1_causal_graph.m1_utils.utils_main import (
    prepare_paths, setup_logging, seed_everything
)

# ================== Grade-specific configuration ==================
GRADE_CONFIG = {
    # "kg1": {"student_id": "100244", "iteration": "8th_iteration", "mvges_init_penalty": 1.2, "pc_init_alpha": 0.6},
    # "kg2": {"student_id": "100152", "iteration": "8th_iteration", "mvges_init_penalty": 0.8, "pc_init_alpha": 0.6},
    # "g1":  {"student_id": "100177", "iteration": "8th_iteration", "mvges_init_penalty": 0.9, "pc_init_alpha": 0.4},
    # "g2":  {"student_id": "100179", "iteration": "8th_iteration", "mvges_init_penalty": 0.6, "pc_init_alpha": 0.5},
    # "g3":  {"student_id": "100011", "iteration": "8th_iteration", "mvges_init_penalty": 0.8, "pc_init_alpha": 0.4},
    # "g4":  {"student_id": "100094", "iteration": "8th_iteration", "mvges_init_penalty": 0.6, "pc_init_alpha": 0.4},
    # "g5":  {"student_id": "100009", "iteration": "8th_iteration", "mvges_init_penalty": 0.8, "pc_init_alpha": 0.5},
    # "g6":  {"student_id": "100117", "iteration": "8th_iteration", "mvges_init_penalty": 0.5, "pc_init_alpha": 0.5},
    # "g7":  {"student_id": "100209", "iteration": "8th_iteration", "mvges_init_penalty": 0.6, "pc_init_alpha": 0.5},
    "g8":  {"student_id": "100076", "iteration": "template", "mvges_init_penalty": 10, "pc_init_alpha": 0.6},
    # "g9":  {"student_id": "100001", "iteration": "8th_iteration", "mvges_init_penalty": 0.5, "pc_init_alpha": 0.6},
    # "g10": {"student_id": "100215", "iteration": "8th_iteration", "mvges_init_penalty": 0.5, "pc_init_alpha": 0.7},
    # "g11": {"student_id": "100083", "iteration": "8th_iteration", "mvges_init_penalty": 0.6, "pc_init_alpha": 0.7},
    # "g12": {"student_id": "100148", "iteration": "8th_iteration", "mvges_init_penalty": 0.6, "pc_init_alpha": 0.7},
}

# ================== Argument parser ==================
def parse_args():
    parser = argparse.ArgumentParser(description="Run RLCD on education datasets")
    parser.add_argument("--grade", type=str, required=True, help="Grade name (kg1, kg2, g1...g12)")
    parser.add_argument('--dataset', type=str, default='kbza', choices=['kbza', 'cusp'])
    parser.add_argument('--methods', type=str, nargs='+', default=['init_mvpc', 'init_mvges'], choices=['init_mvges', 'init_mvpc', 'init_mvfci', 'init_supergraph'], help="Which initialization methods to enable")
    parser.add_argument('--alphas', type=float, nargs='+', default=[0.001], help="RLCD alpha values")
    parser.add_argument('--pc_init_alpha', type=float, default=0.3, help="Alpha for PC/FCI initialization")
    parser.add_argument('--mvges_init_penalty', type=float, default=None, help="Penalty for MVGES initialization")
    parser.add_argument('--fges_init_penalty', type=float, default=3.0, help="Penalty for FGES initialization")
    parser.add_argument("--background_knowledge", action="store_false", help="Whether to enable background knowledge (default: False)")
    parser.add_argument('--log_dir', type=str, help="Directory to store training and evaluation logs")
    parser.add_argument('--output_dir', type=str,  help="Directory to save final outputs, including results, models, and figures")
    return parser.parse_args()

# ================== Main logic ==================
def main():
    args = parse_args()
    grade_cfg = GRADE_CONFIG.get(args.grade.lower())
    if not grade_cfg:
        raise ValueError(f"Unknown grade: {args.grade}")
    
    # Override args with grade-specific defaults if not given
    for k, v in grade_cfg.items():
        if getattr(args, k, None) in (None, []):
            setattr(args, k, v)
            
    args.log_dir = f'./modules/module1_causal_graph/result/{args.dataset}/logs/rlcd'
    args.output_dir = f'./modules/module1_causal_graph/result/{args.dataset}/rlcd_result'
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    latest_grade, class_csv, student_to_grade_path, _ = prepare_paths(args.iteration, args.student_id)
    args.input_dir = class_csv
    args.student_to_grade = student_to_grade_path
    log_path = setup_logging(Path(args.log_dir), args.student_id, latest_grade)
    logging.info(f"Logging to: {log_path}")
    
    run_kbza(
        student_id=args.student_id,
        iteration=args.iteration,
        dataset=args.dataset,
        latest_grade=latest_grade,
        input_dir=Path(args.input_dir),
        enabled_methods=args.methods,
        alpha_list=args.alphas,
        use_bk=args.background_knowledge,
        pc_init_alpha=args.pc_init_alpha,
        fges_init_penalty=args.fges_init_penalty,
        mvges_init_penalty=args.mvges_init_penalty,
        output_dir=args.output_dir
    )

if __name__ == "__main__":
    main()
