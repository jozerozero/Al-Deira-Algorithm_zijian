#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: main.py
@time: 10/08/2025
@desc:
My Child Performance Module
This script keeps the "header-only" runtime (no heavy per-subject pipelines),
but adds several compact analytics written into the final JSON:
1) discipline_time_series
- For each academic subject, list time-stamped raw scores for the student
and the % change from the previous timestamp to the latest one.
2) engagement
- attendance_rate & punctuality_rate (if available in data),
- 3-bin engagement classification of subjects based on latest Top-X percentile
(smaller is better), and an overall "engagement_indicator" %.
3) health
- Sleep, Physical Activity, Screen Time: latest usage/time, rating
(Excellent/Good/Monitor) by common standards, and short recommendations
split into "continue" and "increase".
4) comparative_benchmarks
- For each academic subject: current raw score, current Top-X percentile
(if available), % change vs previous timestamp, and class average
(Grade+Class grouping if possible, else by Grade only).
Outputs are appended to the header JSON and saved to
./result/{dataset}/my_child_performance/my_child_performance_{student_id}.json
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, date
import argparse
import sys
import json
import re
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from module1_causal_graph.m1_utils.utils_main import prepare_paths, grade_to_cycle
from module2_personalized_suggestion.m2_utils.utils_main import locate_graph
from module4_actual_performance.m4_utils.utils_main import (
    CATEGORIES,
    COLMAP_PATH,
    load_kbza_trend,
    build_student_meta,
    make_output_skeleton,
    save_output,
    load_colmap,
    compute_radar_scores,
    build_key_insights,
    compute_age_years,
    build_category_block,
    build_academic_intro,
    build_strengths_and_interests_intro,
    FEATURE_SUMMARY_PATH
)
from module5_my_child_performance.m5_utils.utils_main import (
    build_discipline_time_series,
    build_engagement,
    build_health_block,
    build_comparative_benchmarks,
)

# -----------------------------
# CLI / Main
# -----------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Diagnose student performance (header-only) with compact analytics")
    parser.add_argument("--student_id", type=str, default="100001")
    parser.add_argument("--dataset", type=str, default="kbza", choices=["kbza", "cusp"])
    parser.add_argument("--iteration", type=str, default="template", help="dataset iteration folder name, e.g. 3rd_iteration")
    parser.add_argument("--bic_penalty", type=float, default=2.0, help="BIC L0 penalty value")
    parser.add_argument("--out_dir", type=Path, default=None, help="Folder to save JSON files used by downstream modules.")
    parser.add_argument("--pred_model", type=str, default="quantile", choices=["quantile", "linear", "random_forest", "xgboost"], help="Model used for next-term prediction (only for intros if needed).")
    parser.add_argument("--pred_quantile", type=float, default=0.5, help="Quantile (0-1) for Quantile Regression; effective if --pred_model=quantile.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Step 1: Load cohort & metadata
    latest_grade, grade_csvpath, _, _ = prepare_paths(args.iteration, args.student_id)
    cycle = grade_to_cycle(latest_grade)
    causal_df, all_df, _, _, _ = load_kbza_trend(grade_csvpath)
    # Keep dot_path for parity, though we do not compute full results here
    dot_path = locate_graph(args.dataset, latest_grade, args.bic_penalty)
    colmap_df = load_colmap(COLMAP_PATH)

    # Step 2: Slice the target student row
    student_row = causal_df[causal_df["Student_ID"] == int(args.student_id)]
    if student_row.empty:
        raise ValueError(f"Student_ID {args.student_id} not found in dataset.")
    observed_data = student_row.iloc[0:1].reset_index(drop=True)

    # Step 3: Key insights (radar)
    radar_scores, _raw_values = compute_radar_scores(observed_data, colmap_df, CATEGORIES)
    key_insights = build_key_insights(radar_scores)
    age_years = compute_age_years(observed_data)

    # Step 4: Header skeleton (shared across modules)
    student_meta = build_student_meta(
        observed_data,
        student_id=args.student_id,
        dataset=args.dataset,
        iteration=args.iteration,
        cycle=cycle,
        latest_grade=latest_grade,
    )
    if age_years is not None:
        student_meta["age"] = age_years

    output = make_output_skeleton(student_meta, key_insights)

    # Step 5: Derive intros via minimal Academics block (in-memory)
    output["results"]["Academics"] = build_category_block(
        category="Academics",
        latest_grade=latest_grade,
        cycle=cycle,
        student_id=args.student_id,
        causal_df=causal_df,
        all_df=all_df,
        colmap_df=colmap_df,
        dot_path=dot_path,
        pred_model=args.pred_model,
        pred_quantile=args.pred_quantile,
    )

    academics_block = output["results"].get("Academics")
    academic_intro = build_academic_intro(academics_block)
    if academic_intro:
        output["academic_performance_intro"] = academic_intro

    strengths_intro = build_strengths_and_interests_intro(output["results"], top_k=3)
    if strengths_intro:
        output["strengths_and_interests_intro"] = strengths_intro

    # -----------------------
    # NEW ANALYTICS SECTIONS
    # -----------------------

    # 1) Discipline time series
    output["discipline_time_series"] = build_discipline_time_series(
        all_df=all_df,
        student_id=args.student_id,
        colmap_df=colmap_df,
        latest_grade=latest_grade,
        summary_path=FEATURE_SUMMARY_PATH,
    )

    # 2) Engagement (attendance, punctuality, 3-bin, indicator)
    output["engagement"] = build_engagement(
        observed=observed_data,
        all_df=all_df,
        student_id=args.student_id,
        colmap_df=colmap_df,
        latest_grade=latest_grade,
        summary_path=FEATURE_SUMMARY_PATH,
    )

    # 3) Health summary
    output["health"] = build_health_block(observed=observed_data)

    # 4) Comparative benchmarks
    output["comparative_benchmarks"] = build_comparative_benchmarks(
        all_df=all_df,
        observed=observed_data,
        student_id=args.student_id,
        latest_grade=latest_grade,
        colmap_df=colmap_df,
        summary_path=FEATURE_SUMMARY_PATH,
    )

    # IMPORTANT: We no longer persist the heavy 'results' section
    output["results"] = {}

    # Step 6: Save
    out_dir = args.out_dir or Path(f"./result/{args.dataset}/my_child_performance")
    output_path = save_output(
        output, out_dir=out_dir, filename=f"my_child_performance_{args.student_id}.json"
    )
    print(f"\n>>> All outputs saved to: {output_path}")


if __name__ == "__main__":
    main()
