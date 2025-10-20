#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: rlcd_pipeline.py
@time: 06/22/2025 22:19
@desc: 
"""
import subprocess, sys, logging
from pathlib import Path
from modules.module1_causal_graph.m1_utils.utils_main import load_kbza, load_cusp, seed_everything, visualize_ci_and_plots, grade_to_cycle
from modules.module1_causal_graph.rlcd.rlcd_runner import generate_initial_graph, run_experiment
from modules.module1_causal_graph.m1_config.config_rlcd import create_init_methods, convert_dot_files


def run_kbza(student_id, iteration, dataset, latest_grade, input_dir, enabled_methods, alpha_list, use_bk,
                 pc_init_alpha=None, fges_init_penalty=None, mvges_init_penalty=None, output_dir=None, super_csv=None):
    seed_everything()
    init_methods = create_init_methods(
        dataset=dataset,
        enabled_methods=enabled_methods,
        pc_init_alpha=pc_init_alpha,
        fges_init_penalty=fges_init_penalty,
        mvges_init_penalty=mvges_init_penalty
    )

    for method_cfg in init_methods:
        method_cfg["_orig_dot_path"] = method_cfg["dot_path"]
        method_cfg["_orig_png_path"] = method_cfg["png_path"]

    df, df_fill, _, feature_to_color, dropped_cols = load_kbza(dataset, latest_grade, input_dir, fillna='median')
    assert df.shape == df_fill.shape, f"Shape mismatch: df.shape={df.shape} != df_fill.shape={df_fill.shape}"

    # visualize_ci_and_plots(df=df_fill, dataset=dataset, latest_grade=latest_grade)
    features_to_use = list(feature_to_color.keys())
    
    for method_cfg in init_methods:
        method_name = method_cfg["name"]
        base_dot = Path(method_cfg["_orig_dot_path"])
        base_png = Path(method_cfg["_orig_png_path"])
        if method_name == "init_mvges":        # ← 想跳过就用 continue
            prior_path = base_dot.parent / f"{latest_grade}_{base_dot.name}" 
            if prior_path.exists():
                method_cfg["dot_path"] = str(prior_path)
            else:
                # 没 prior：回退执行 mvges 初始化
                cmd = [
                    sys.executable, "-m", "modules.module1_causal_graph.main_mvges",
                    "--student_id", str(student_id),
                    "--iteration", str(iteration),
                    "--bic_penalties", str(mvges_init_penalty),
                    "--background_knowledge", "true" if use_bk else "false",
                ]
                subprocess.run(cmd, check=True)
                method_cfg["dot_path"] = str(prior_path)
                continue  # 跳过本轮，进入下一项 method_name
        
        elif method_name == "init_mvfci": # cannot run mvfisherz on fci
            method_cfg["dot_path"] = str(base_dot.parent / latest_grade / base_dot.name)
            method_cfg["png_path"] = str(base_png.parent / latest_grade / base_png.name)
            generate_initial_graph(df, features_to_use, method_cfg, feature_to_color, background_knowledge=use_bk)
        
        elif method_name == "init_supergraph": # use the embeded cycle file as the initial graph
            cycle = grade_to_cycle(latest_grade)
            prior_path = base_dot.parent / f"{cycle}_{base_dot.name}" 
            # import pdb; pdb.set_trace()
            if prior_path.exists():
                method_cfg["dot_path"] = str(prior_path)
            else:
                cmd = [
                    sys.executable, "-m", "modules.module1_causal_graph.main_supergraph",
                    "--student_id", str(student_id),
                    "--iteration", str(iteration),
                    "--bic_penalties", str(mvges_init_penalty),
                ]
                subprocess.run(cmd, check=True)
                method_cfg["dot_path"] = str(prior_path)
                continue  
        
        else:
            method_cfg["dot_path"] = str(base_dot.parent / latest_grade / base_dot.name)
            method_cfg["png_path"] = str(base_png.parent / latest_grade / base_png.name)
            generate_initial_graph(df, features_to_use, method_cfg, feature_to_color, background_knowledge=use_bk)

    for rlcd_alpha in alpha_list:
        for init_cfg in init_methods:
            if not init_cfg.get("enabled", True):
                continue
            run_experiment(
                df=df_fill,
                dataset=dataset,
                feature_to_color=feature_to_color,
                rlcd_alpha=rlcd_alpha,
                init_method=init_cfg["method"],
                init_config=init_cfg,
                latest_grade=latest_grade,
                output_dir=output_dir
            )


def run_cusp(dataset, input_dir, enabled_methods, alpha_list,
                 pc_init_alpha=None, fges_init_penalty=None, mvges_init_penalty=None, output_dir=None):
    seed_everything()
    init_methods = create_init_methods(
        dataset=dataset,
        enabled_methods=enabled_methods,
        pc_init_alpha=pc_init_alpha,
        fges_init_penalty=fges_init_penalty,
        mvges_init_penalty=mvges_init_penalty
    )

    df, _, feature_to_color = load_cusp(dataset, input_dir)
    if df.isna().values.any():
        df = df.fillna(df.median(numeric_only=True))
    features_to_use = list(feature_to_color.keys())
    
    # import pdb; pdb.set_trace()
    for method_cfg in init_methods:
        method_name = method_cfg["name"]
        if method_name == "init_mvges":        # ← 想跳过就用 continue
            # prior_path = base_dot.parent / f"{latest_grade}_{base_dot.name}" 
            # out_path = base_dot.parent / "rank_prior" / latest_grade / base_dot.name
            # out_path.parent.mkdir(parents=True, exist_ok=True)
            # out_path.write_text(convert_dot_files(prior_path), encoding="utf-8")
            # method_cfg["dot_path"] = str(out_path)
            pass  
        else:
            generate_initial_graph(df, features_to_use, method_cfg, feature_to_color, background_knowledge=True)

    for rlcd_alpha in alpha_list:
        for init_cfg in init_methods:
            if not init_cfg.get("enabled", True):
                continue
            run_experiment(
                df=df,
                dataset=dataset,
                feature_to_color=feature_to_color,
                rlcd_alpha=rlcd_alpha,
                init_method=init_cfg["method"],
                init_config=init_cfg,
                latest_grade=None,
                output_dir=output_dir
            )
