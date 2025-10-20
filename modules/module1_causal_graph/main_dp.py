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
from causallearn.search.ScoreBased.ExactSearch import bic_exact_search
from causallearn.search.PermutationBased.GRaSP import grasp
from modules.module1_causal_graph.mvges.csl.graph.SHD import SHD
from modules.module1_causal_graph.mvges.csl.utils.DAG2CPDAG import dag2cpdag
from modules.module1_causal_graph.mvges.csl.utils.TXT2GeneralGraph import dagadjmat2generalgraph
from modules.module1_causal_graph.mvges.csl.search.ConstraintBased.PC import pc
from modules.module1_causal_graph.mvges.csl.search.ScoreBased.GES import ges
from modules.module1_causal_graph.mvges.csl.utils import cit
from modules.module1_causal_graph.mvges.mvges_pipeline import *
from modules.module1_causal_graph.m1_utils.utils_main import prepare_paths, StreamToLogger, setup_logging
from modules.module1_causal_graph.m1_utils.utils_main import load_kbza, seed_everything
from modules.module1_causal_graph.m1_utils.utils_rlcd import read_dotfile


def main(args, latest_grade, bic_l0_penal):
    dataset = args.dataset
    
    if dataset == 'kbza':
        data_path = args.input_dir
        save_path = str(args.output_dir / f"init_{bic_l0_penal}" / f'{latest_grade}_boss_bic{bic_l0_penal}.png')
        dot_path = str(Path(save_path).with_suffix('.dot'))
        
        df, df_fill, _, feature_to_color, dropped_cols = load_kbza(dataset, latest_grade, data_path)

        labels_all = df.columns.tolist()
        var_to_id = {var: i for i, var in enumerate(labels_all)}
        your_own_data = df.to_numpy()
        
        if Path(dot_path).exists():
            return df, feature_to_color, dot_path
        
        # tester = cit.CIT(your_own_data, method="zerodel_fisherz")
        # _, cg, _ = ges(your_own_data, tester, bic_l0_penal=bic_l0_penal, phases=['forward', 'backward'], iterate=False)
        
        ## generated the initial graph from previous methods
        stage1_preload_result_dot_path = f'./modules/module1_causal_graph/result/{dataset}/mvpc_result/rank_prior/{latest_grade}/fisherz_0.800.dot'
        edgesdict, _ = read_dotfile(stage1_preload_result_dot_path)
        super_graph = np.zeros((len(labels_all), len(labels_all)))
        for xfrom, xto in edgesdict["directed"]:
            assert xfrom in labels_all and xto in labels_all
            super_graph[var_to_id[xfrom], var_to_id[xto]] = -1
            super_graph[var_to_id[xto], var_to_id[xfrom]] = 1
        for xfrom, xto in edgesdict["undirected"]:
            assert xfrom in labels_all and xto in labels_all
            super_graph[var_to_id[xfrom], var_to_id[xto]] = -1
            super_graph[var_to_id[xto], var_to_id[xfrom]] = -1

        cg, search_stats = bic_exact_search(your_own_data, super_graph, search_method='dp')
        import pdb; pdb.set_trace()
        visualize_causal_graph(cg, labels_all, feature_to_color, save_path, method='boss')
    
    return df, feature_to_color, dot_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run BOSS on specified dataset.")
    parser.add_argument('--dataset', type=str, default='kbza', choices=['kbza', 'cusp'])
    parser.add_argument('--student_id', type=str, default='100152')
    parser.add_argument("--iteration", type=str, default="6th_iteration", help="dataset iteration folder name, e.g. 3rd_iteration")
    parser.add_argument('--bic_penalties', type=float, nargs='+', default=[2.0], help='BIC L0 penalty value')
    parser.add_argument('--log_dir', type=str)  # ⬅️ 新增参数
    parser.add_argument('--output_dir', type=str)  # ⬅️ 新增参数
    
    args = parser.parse_args()
    args.log_dir = Path(f'./modules/module1_causal_graph/result/{args.dataset}/logs/boss')
    args.output_dir = Path(f'./modules/module1_causal_graph/result/{args.dataset}/boss_result')
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    latest_grade, class_csv, student_to_grade_path, _ = prepare_paths(args.iteration, args.student_id)
    args.input_dir = class_csv
    args.student_to_grade = student_to_grade_path
    log_path = setup_logging(Path(args.log_dir), args.student_id, latest_grade)
    logging.info(f"Logging to: {log_path}")
    seed_everything()
    
    for bic in args.bic_penalties:
        args.bic_penalty = bic
        output_dir = args.output_dir / f"init_{bic}"
        output_dir.mkdir(parents=True, exist_ok=True)
    
        df, feature_to_color, dot_path = main(args, latest_grade, bic)
        parameter_path = args.output_dir / f"init_{bic}" / f"{latest_grade}_parameters_boss_bic{bic}.png"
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