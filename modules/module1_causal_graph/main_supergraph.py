#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Haoyue
@file: main.py
@time: 3/31/23 19:54
"""
import logging, sys
import argparse
from pathlib import Path
import random, pickle
import json, os
import numpy as np
import pandas as pd
from itertools import combinations
import networkx as nx
from scipy.stats import norm, logistic
import warnings
warnings.filterwarnings("ignore")
import matplotlib.colors as mcolors
from matplotlib import colormaps
# comment out the following lines if you just want to run the algorithms with existing simulated data
import igraph as ig
import magic
from networkx.drawing.nx_agraph import graphviz_layout
from matplotlib import pyplot as plt
import matplotlib.image as mpimg
import seaborn as sns
sns.set_theme()
from modules.module1_causal_graph.mvges.csl.graph.SHD import SHD
from modules.module1_causal_graph.mvges.csl.utils.DAG2CPDAG import dag2cpdag
from modules.module1_causal_graph.mvges.csl.utils.TXT2GeneralGraph import dagadjmat2generalgraph
from modules.module1_causal_graph.mvges.csl.search.ConstraintBased.PC import pc
from modules.module1_causal_graph.mvges.csl.search.ScoreBased.GES import ges
from modules.module1_causal_graph.mvges.csl.utils import cit
from modules.module1_causal_graph.mvges.mvges_pipeline import *
from modules.module1_causal_graph.m1_utils.utils_clean import get_category_mapping
from modules.module1_causal_graph.m1_utils.utils_main import prepare_paths, prepare_super_paths, setup_logging, grade_to_cycle
from modules.module1_causal_graph.m1_utils.utils_main import load_kbza, seed_everything


def drop_highly_correlated_features(df, threshold=0.95):
    """
    Delete highly correlated features
    """
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return df.drop(columns=to_drop), to_drop

def main(args, latest_grade, bic_l0_penal):
    dataset = args.dataset
    super_path = Path(args.super_path)
    out_dir = super_path.parent
    stem = super_path.stem
    
    if dataset == 'kbza':
        cycle = grade_to_cycle(latest_grade)
        super_df = pd.read_csv(args.super_path)
        df = super_df.query("Cycle == @cycle").copy()
        df.replace({r'^\s*$': np.nan, '-': np.nan, 'NA': np.nan, 'N/A': np.nan}, regex=True, inplace=True)
        df.dropna(axis=1, how='all', inplace=True)
        DROP_COLS = ['name', 'surname', 'dob', 'cycle', 'email', 'grade_level', 'student_id']
        df = df.drop(columns=[col for col in df.columns if col.lower() in DROP_COLS], errors="ignore")
        out_path = out_dir / f"Cycle_{cycle}.csv"
        
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        df, dropped_cols = drop_highly_correlated_features(df, threshold=0.95) # option 1: drop high-correlated features
        before_cols = set(df.columns)
        df = df.dropna(axis=1, thresh=int(0.8 * len(df))) # option 2: drop large missing features
        missing_cols = before_cols - set(df.columns)
        print("Number of columns dropped:", len(missing_cols))
        print("Dropped columns:", missing_cols)
        print("Delete highly correlated features:", dropped_cols)
        print(f'The shape of current data in CYCYLE-{cycle} GRADE-{latest_grade} is: {df.shape}')
        
        save_path = str(args.output_dir / f"init_{bic}" / f'{cycle}_mvges_bic{bic_l0_penal}.png')
        dot_path = str(Path(save_path).with_suffix('.dot'))
        
        labels_all = df.columns.tolist()
        your_own_data = df.to_numpy()
        category_to_features = get_category_mapping(dataset, labels_all)

        n_colors = len(category_to_features)
        base_cmap = colormaps["Pastel2"]
        cmap = base_cmap.resampled(n_colors)  
        category_to_color = {category: mcolors.to_hex(cmap(i)) for i, category in enumerate(category_to_features)}
        feature_to_color = {
            feature: category_to_color[category]
            for category, features in category_to_features.items()
            for feature in features
        }
        
        if Path(dot_path).exists():
            return df, feature_to_color, dot_path

        tester = cit.CIT(your_own_data, method="zerodel_fisherz")
        _, cg, _ = ges(your_own_data, tester, bic_l0_penal=bic_l0_penal, phases=['forward', 'backward'], iterate=False)
        visualize_causal_graph(cg, labels_all, feature_to_color, save_path, method='mvges')
    
    return df, feature_to_color, dot_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run mvGES on specified dataset.")
    parser.add_argument('--dataset', type=str, default='kbza', choices=['kbza', 'cusp'])
    parser.add_argument('--student_id', type=str, default='100244')
    parser.add_argument("--iteration", type=str, default="6th_iteration", help="dataset iteration folder name, e.g. 3rd_iteration")
    parser.add_argument("--super_path", type=str, default=None, help="the file path for the merged data")
    parser.add_argument('--bic_penalties', type=float, nargs='+', default=[1.0], help='BIC L0 penalty value')
    parser.add_argument('--log_dir', type=str)  # ⬅️ 新增参数
    parser.add_argument('--output_dir', type=str)  # ⬅️ 新增参数

    args = parser.parse_args()
    args.log_dir = Path(f'./modules/module1_causal_graph/result/{args.dataset}/logs/supergraph')
    args.output_dir = Path(f'./modules/module1_causal_graph/result/{args.dataset}/supergraph_result')
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    latest_grade, class_csv, student_to_grade_path, _ = prepare_paths(args.iteration, args.student_id)
    cycle = grade_to_cycle(latest_grade)
    args.super_path = prepare_super_paths(args.iteration, args.student_id)
    log_path = setup_logging(Path(args.log_dir), args.student_id, latest_grade)
    logging.info(f"Logging to: {log_path}")
    seed_everything()
    
    for bic in args.bic_penalties:
        args.bic_penalty = bic
        output_dir = args.output_dir / f"init_{bic}"
        output_dir.mkdir(parents=True, exist_ok=True)
    
        df, feature_to_color, dot_path = main(args, latest_grade, bic)
        parameter_path = args.output_dir / f"init_{bic}" / f"{cycle}_parameters_mvges_bic{bic}.png"
        parameter_path = str(parameter_path)

        from modules.module1_causal_graph.m1_utils.utils_transform import transform_dot_file
        from modules.module1_causal_graph.rlcd.rlcd_runner import run_parameters
        new_path = dot_path.replace('.dot', '_new.dot') if dot_path.endswith('.dot') else dot_path + '_new'
        new_path = transform_dot_file(dot_path, new_path)
        # Here we have to fillin the nan value to estimate the parameters
        df.fillna(df.median(numeric_only=True), inplace=True)
        
        run_parameters(
            df, new_path,
            feature_to_color,
            lr_to_search=[0.001, 0.005],
            epochs_each_lr=300,
            restart_num_each_lr=25,
            max_sample_dag_num=1,
            save_png_path=parameter_path,
            orient_as_pag_by_fci=True,
        )