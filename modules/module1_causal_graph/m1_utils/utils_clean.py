#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: utils_clean.py
@time: 06/23/2025 15:58
@desc: 
"""
import re

def get_category_mapping(dataset, labels):
    if dataset.upper() == "CUSP":
        from modules.module1_causal_graph.m1_config.cusp import categorize_columns_cusp
        CATEGORY_TO_FEATURES = categorize_columns_cusp(labels)
    elif dataset.upper() == "KBZA":
        from modules.module1_causal_graph.m1_config.kbza import categorize_columns_kbza
        CATEGORY_TO_FEATURES = categorize_columns_kbza(labels)
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return CATEGORY_TO_FEATURES
