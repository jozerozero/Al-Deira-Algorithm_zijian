#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: main.py
@time: 07/31/2025 22:08
@desc:
Actual Performance Design
"""
from __future__ import annotations
from pathlib import Path
import argparse
import sys, pdb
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
    build_category_block,
    compute_age_years,
    build_academic_intro,
    build_strengths_and_interests_intro
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Diagnose student performance and generate causal suggestions")
    parser.add_argument("--student_id", type=str, default="100001")
    parser.add_argument("--dataset", type=str, default="kbza", choices=["kbza", "cusp"])
    parser.add_argument("--iteration", type=str, default="template", help="dataset iteration folder name, e.g. 3rd_iteration")
    parser.add_argument("--bic_penalty", type=float, default=2.0, help="BIC L0 penalty value")
    parser.add_argument("--out_dir", type=Path, default=None, help="Folder to save JSON files used by downstream modules.")
    parser.add_argument("--pred_model", type=str, default="quantile", choices=["quantile", "linear", "random_forest", "xgboost"], help="Model used for next-term prediction.")
    parser.add_argument("--pred_quantile", type=float, default=0.5, help="Quantile (0-1) for Quantile Regression; effective if --pred_model=quantile.")
    return parser.parse_args()

def main() -> None:
    args = parse_args()

    # Step 1: Load cohort & metadata
    latest_grade, grade_csvpath, _, _  = prepare_paths(args.iteration, args.student_id)
    cycle = grade_to_cycle(latest_grade)
    causal_df, all_df, _, _, _ = load_kbza_trend(grade_csvpath)
    dot_path = locate_graph(args.dataset, latest_grade, args.bic_penalty)
    colmap_df = load_colmap(COLMAP_PATH)
    
    # Step 2: Slice the target student row
    student_row = causal_df[causal_df['Student_ID'] == int(args.student_id)]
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

    # Step 5: Per-category results
    for cat in CATEGORIES:
        output["results"][cat] = build_category_block(
            category=cat,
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

    # Academic performance intro
    academics_block = output["results"].get("Academics")
    academic_intro = build_academic_intro(academics_block)
    if academic_intro:
        output["academic_performance_intro"] = academic_intro

    # Strengths & Interest intro
    strengths_intro = build_strengths_and_interests_intro(output["results"], top_k=3)
    if strengths_intro:
        output["strengths_and_interests_intro"] = strengths_intro

    # Step 6: Save
    out_dir = args.out_dir or Path(f"./result/{args.dataset}/actual_performance")
    output_path = save_output(output, out_dir=out_dir, filename=f"actual_performance_{args.student_id}.json")
    print(f"\n>>> All outputs saved to: {output_path}")

if __name__ == "__main__":
    main()
