import sys
import os
import torch
import pandas as pd
from scipy.stats import percentileofscore
import numpy as np
from pathlib import Path
import argparse
from munch import Munch
from typing import Union, Sequence, List, Dict, Tuple, Literal, Optional, Iterable
from collections import deque
from modules.module3_counterfactual_machine.counterfactual_lib.utils import get_config, set_seed, random_sample_configs
import time
import math
import networkx as nx
from modules.module3_counterfactual_machine.counterfactual_lib.trainer import ITETrainer, CFRTrainer, Trainer, ToyTrainer
from modules.module3_counterfactual_machine.counterfactual_lib.sentence import generate_simple_counterfactual_sentence, render_teacher_feedback_batch

COLUMN_MAPPING_CSV = Path("./result/kbza/metadata/column_mappings.csv")

# Global column translation cache (lazy loaded)
_column_translation_cache = {}
_column_mappings_df = None

def get_column_translation_maps(dataset: str = "kbza"):
    """
    Get column translation maps with caching for backward compatibility.
    Returns empty maps if column mappings are not available.
    """
    global _column_translation_cache, _column_mappings_df
    
    cache_key = f"{dataset}_translations"
    if cache_key in _column_translation_cache:
        return _column_translation_cache[cache_key]
    
    # Try to load column mappings with multiple path attempts
    if _column_mappings_df is None:
        potential_paths = [
            f"./result/{dataset.upper()}/metadata/column_mappings.csv",  # KBZA
            f"./result/{dataset.lower()}/metadata/column_mappings.csv",  # kbza
            f"result/{dataset.upper()}/metadata/column_mappings.csv",
            f"result/{dataset.lower()}/metadata/column_mappings.csv"
        ]
        
        for path in potential_paths:
            if Path(path).exists():
                try:
                    _column_mappings_df = pd.read_csv(path, dtype=str)
                    print(f"[INFO] Loaded column mappings from: {path}")
                    break
                except Exception as e:
                    continue
    
    # Build translation maps
    node_to_df = {}
    df_to_node = {}
    
    if _column_mappings_df is not None:
        update_col = None
        for col in _column_mappings_df.columns:
            if 'update' in col.lower():
                update_col = col
                break
        
        if update_col is not None:
            for _, row in _column_mappings_df.iterrows():
                original = row.get('Column_Name', '')
                updated = row.get(update_col, '')
                
                if pd.notna(original) and pd.notna(updated) and original and updated:
                    node_to_df[updated] = original  # Graph node -> DataFrame column
                    df_to_node[original] = updated  # DataFrame column -> Graph node
    
    _column_translation_cache[cache_key] = (node_to_df, df_to_node)
    return node_to_df, df_to_node

def safe_column_access(df: pd.DataFrame, cols: List[str], dataset: str = "kbza", allow_missing: bool = False):
    """
    Safely access DataFrame columns with backward-compatible column name translation.
    Falls back to original behavior if translation fails.
    
    Args:
        df: DataFrame to access columns from
        cols: List of column names to access
        dataset: Dataset name for column translation mapping
        allow_missing: If True, return subset of available columns instead of raising error
    """
    # Debug logging
    print(f"[DEBUG] Requesting columns: {cols}")
    
    try:
        # First try: original behavior (maintains compatibility)
        return df[cols].copy()
    except KeyError as original_error:
        # Second try: column translation and missing column handling
        node_to_df_map, _ = get_column_translation_maps(dataset)
        
        translated_cols = []
        missing_cols = []
        
        for col in cols:
            found_col = None
            
            # Try translation first
            if col in node_to_df_map and node_to_df_map[col] in df.columns:
                found_col = node_to_df_map[col]
                print(f"[DEBUG] Translated '{col}' -> '{found_col}'")
            # Try original column name
            elif col in df.columns:
                found_col = col
                print(f"[DEBUG] Found original column '{col}'")
            else:
                missing_cols.append(col)
                print(f"[DEBUG] Missing column '{col}' (translated: {node_to_df_map.get(col, 'N/A')})")
            
            if found_col:
                translated_cols.append(found_col)
        
        # Handle missing columns based on allow_missing flag
        if missing_cols:
            if allow_missing and translated_cols:
                # Return subset of available columns
                print(f"[WARN] Using {len(translated_cols)} available columns, skipping {len(missing_cols)} missing: {missing_cols}")
                return df[translated_cols].copy()
            else:
                # Provide detailed error information
                available_similar = []
                for col in missing_cols:
                    # Find similar column names
                    similar = [c for c in df.columns if col.lower().replace('_', '').replace('-', '') 
                              in c.lower().replace('_', '').replace('-', '')]
                    if similar:
                        available_similar.extend(similar)
                
                error_details = {
                    'requested_columns': cols,
                    'missing_columns': missing_cols,
                    'available_columns': len(df.columns),
                    'translated_available': translated_cols,
                    'similar_columns': available_similar[:5]  # Show up to 5 similar
                }
                
                enhanced_msg = (f"Column access failed. Missing columns: {missing_cols}. "
                              f"Found {len(translated_cols)} of {len(cols)} requested. "
                              f"Similar available: {error_details['similar_columns']}")
                raise KeyError(enhanced_msg) from original_error
        
        # All columns found (with translation)
        print(f"[INFO] Successfully translated {len(translated_cols)} columns")
        return df[translated_cols].copy()


def filter_available_confounders(confounders: List[str], df: pd.DataFrame, dataset: str = "kbza") -> List[str]:
    """
    Filter confounders to only include those that exist in the DataFrame.
    Uses column translation mapping to check for alternative names.
    
    Args:
        confounders: List of confounder column names
        df: DataFrame to check column availability
        dataset: Dataset name for column translation mapping
        
    Returns:
        List of available confounders (translated to DataFrame column names if needed)
    """
    if not confounders:
        return []
    
    node_to_df_map, _ = get_column_translation_maps(dataset)
    available_confounders = []
    missing_confounders = []
    
    for confounder in confounders:
        found_col = None
        
        # Try translation first
        if confounder in node_to_df_map and node_to_df_map[confounder] in df.columns:
            found_col = node_to_df_map[confounder]
        # Try original column name
        elif confounder in df.columns:
            found_col = confounder
            
        if found_col:
            available_confounders.append(found_col)
        else:
            missing_confounders.append(confounder)
    
    if missing_confounders:
        print(f"[WARN] Filtered out {len(missing_confounders)} unavailable confounders: {missing_confounders}")
        print(f"[INFO] Using {len(available_confounders)} available confounders: {available_confounders}")
    
    return available_confounders


def build_causal_graph(causal_matrix, variable_names, skip_nodes=None, enforce_dag=True):
    import networkx as nx
    G = nx.DiGraph()
    skip_nodes = set(skip_nodes or [])

    # 确保所有变量都添加到图中，即使它们没有边
    G.add_nodes_from(variable_names)

    for i, row in enumerate(causal_matrix):
        for j, val in enumerate(row):
            if val != 1:
                continue
            u, v = variable_names[i], variable_names[j]
            if u in skip_nodes or v in skip_nodes:
                continue
            G.add_edge(u, v)
            if enforce_dag and not nx.is_directed_acyclic_graph(G):
                G.remove_edge(u, v)

    return G


def direct_parents_children(G, node, skip_nodes=None):
    skip_nodes = set(skip_nodes or [])
    if node not in G:
        raise ValueError(f"Node '{node}' not in graph.")

    parents  = [u for u in G.predecessors(node) if u not in skip_nodes]
    children = [v for v in G.successors(node) if v not in skip_nodes]
    return parents, children


def all_descendants(
    G: nx.DiGraph,
    node: str,
    skip_nodes: Optional[Iterable[str]] = None,
) -> List[str]:
    """
    返回 `node` 的所有孩子节点（直接子节点及更远的后代）。
    `skip_nodes` 中的节点不会出现在结果里，但遍历仍会穿过它们去找更下层的节点。
    """
    if node not in G:
        raise ValueError(f"Node '{node}' not in graph.")

    skip = set(skip_nodes or [])
    visited = {node}
    descendants = []
    queue = deque([node])

    while queue:
        current = queue.popleft()
        for child in G.successors(current):
            if child in visited:
                continue
            visited.add(child)

            if child not in skip:
                descendants.append(child)

            queue.append(child)

    return descendants



def all_ancestors(G: nx.DiGraph, node: str, skip_nodes: Optional[Iterable[str]] = None) -> List[str]:
    """
    返回 `node` 的全部祖先节点（直接父节点及更高层祖先），排除 skip_nodes。
    如果 skip_nodes 中有某个祖先，它不会出现在结果里，但仍会继续向上遍历它的父节点。
    """
    skip = set(skip_nodes or [])
    if node not in G:
        raise ValueError(f"Node '{node}' not in graph.")

    visited = {node}
    ancestors = []
    queue = deque([node])

    while queue:
        current = queue.popleft()
        for parent in G.predecessors(current):
            if parent in visited:
                continue
            visited.add(parent)
            if parent not in skip:
                ancestors.append(parent)
            queue.append(parent)
    return ancestors


def check_is_ancestor(
    G: nx.DiGraph,
    treatment: str,
    outcome: str,
    skip_nodes: Optional[Iterable[str]] = None,
) -> bool:
    """
    判断 treatment 是否为 outcome 的祖先节点；skip_nodes 中的节点既不计入结果，也不阻断继续向上遍历。
    """
    if outcome not in G:
        raise ValueError(f"Node '{outcome}' not in graph.")
    if treatment not in G:
        raise ValueError(f"Node '{treatment}' not in graph.")
    if treatment == outcome:
        return False

    skip = set(skip_nodes or [])
    if treatment in skip:
        return False  # 被排除的节点直接视为“不是祖先”

    visited = {outcome}
    queue = deque([outcome])

    while queue:
        current = queue.popleft()
        for parent in G.predecessors(current):
            if parent in visited:
                continue
            visited.add(parent)

            if parent == treatment:
                return True

            # 即使 parent 在 skip 中，也继续向上搜索它的祖先
            queue.append(parent)

    return False


def check_is_descendant(
    G: nx.DiGraph,
    treatment: str,
    outcome: str,
    skip_nodes: Optional[Iterable[str]] = None,
) -> bool:
    """
    判断 outcome 是否为 treatment 的后代节点；
    skip_nodes 中的节点既不计入结果，也不阻断继续向下遍历。
    """
    if outcome not in G:
        raise ValueError(f"Node '{outcome}' not in graph.")
    if treatment not in G:
        raise ValueError(f"Node '{treatment}' not in graph.")
    if treatment == outcome:
        return False

    skip = set(skip_nodes or [])
    if treatment in skip:
        return False  # 被排除的节点不作为起点

    visited = {treatment}
    queue = deque([treatment])

    while queue:
        current = queue.popleft()
        for child in G.successors(current):  # 注意这里改成 successors
            if child in visited:
                continue
            visited.add(child)

            if child == outcome:
                return True

            # 即使 child 在 skip 中，也继续向下搜索它的后代
            queue.append(child)

    return False


def find_direct_confounders(G: nx.DiGraph, treatment_name: str, outcome_name: str, skip_nodes=None):
    """
    返回既是 treatment 的直接父节点、又是 outcome 的直接父节点的变量列表（按字母序）。
    """
    if treatment_name not in G.nodes or outcome_name not in G:
        print(treatment_name, outcome_name)
        raise ValueError("treatment_name 或 outcome_name 不在图中。")

    skip = set(skip_nodes or [])
    # 直接父节点（predecessors）= 指向该节点的入边的起点
    pa_t = set(G.predecessors(treatment_name))
    pa_y = set(G.predecessors(outcome_name))

    # 去掉自身、对方以及 skip_nodes
    pa_t -= {treatment_name, outcome_name} | skip
    pa_y -= {treatment_name, outcome_name} | skip

    direct_confounders = sorted(pa_t & pa_y)
    return direct_confounders


def load_scalers_from_csv(csv_path: Path) -> dict:
    """
    Load column-specific (ymin, ymax) scaling ranges from column_mappings.csv.
    Keys are taken from Feature_in_Dot.
    """
    df_map = pd.read_csv(csv_path)

    if "Feature_in_Dot" not in df_map.columns:
        raise ValueError("column_mappings.csv is missing Feature_in_Dot column")
    if "ymin" not in df_map.columns or "ymax" not in df_map.columns:
        raise ValueError("column_mappings.csv is missing ymin/ymax columns")

    scalers = {}
    for _, r in df_map.iterrows():
        if pd.notna(r["Feature_in_Dot"]) and pd.notna(r["ymin"]) and pd.notna(r["ymax"]):
            col_name = str(r["Feature_in_Dot"]).strip()
            ymin = float(r["ymin"])
            ymax = float(r["ymax"])
            scalers[col_name] = (ymin, ymax)
    return scalers



def build_example_from_df_split(
    full_data: pd.DataFrame,
    treatment_name: str,
    outcome_name: str,
    covariate_list: list,
    test_size: float = 0.05,
    val_size: float = 0.05,
    random_state: int = 42,
    dropna: bool = True,
):
    # Collect columns to be included: covariates + treatment + outcome
    cols = list(covariate_list) + [treatment_name, outcome_name]
    df = full_data[cols].copy()
    if dropna:
        df = df.dropna(subset=cols)

    # Load predefined (ymin, ymax) ranges from metadata CSV
    external_scalers = load_scalers_from_csv(COLUMN_MAPPING_CSV)

    # print("train data:", df["GL_NGRT_FORMA_2324"])
    # print(df["Arabic_Language_2324_Term1"])
    # exit()

    scaling_info = {}
    for col in cols:
        if col not in external_scalers:
            raise KeyError(f"Column '{col}' not found in {COLUMN_MAPPING_CSV}")
        cmin, cmax = external_scalers[col]

        # Normalize the column to [0, 1]
        if cmax == cmin:
            df[col] = 0.0
        else:
            df[col] = (df[col].astype(float) - cmin) / (cmax - cmin)
        scaling_info[col] = (cmin, cmax)

    # import pdb; pdb.set_trace()

    # to numpy
    X = df[covariate_list].to_numpy(dtype=np.float32) if len(covariate_list) > 0 else np.zeros((len(df), 0), dtype=np.float32)
    T = df[[treatment_name]].to_numpy(dtype=np.float32)  # [n,1]
    Y = df[[outcome_name]].to_numpy(dtype=np.float32)    # [n,1]

    # print(T)
    # print(Y)
    # exit()
    n = len(df)
    if n == 0:
        raise ValueError("No data remaining after filtering. Please check for missing values or column names.")

    # 计算各 split 大小
    n_test = max(1, int(round(n * test_size))) if n >= 20 else max(1, int(n * test_size))
    n_val  = max(1, int(round(n * val_size)))  if n >= 20 else max(1, int(n * val_size))
    # 避免总数超过 n
    n_test = min(n_test, n - 1) if n > 1 else 0
    n_val  = min(n_val,  n - n_test - 1) if n - n_test > 1 else 0
    n_train = n - n_test - n_val
    if n_train <= 0:
        # 极小样本时兜底：至少保证 train 有 1 条
        n_train = 1
        leftover = n - n_train
        n_test = leftover // 2
        n_val  = leftover - n_test

    # 打乱并切片
    rng = np.random.RandomState(random_state)
    idx = np.arange(n)
    rng.shuffle(idx)

    idx_test  = idx[:n_test]
    idx_val   = idx[n_test:n_test + n_val]
    idx_train = idx[n_test + n_val:]

    def pick(a, idc): 
        return a[idc] if len(idc) > 0 else a[:0]

    X_train, T_train, Y_train = pick(X, idx_train), pick(T, idx_train), pick(Y, idx_train)
    X_val,   T_val,   Y_val   = pick(X, idx_val),   pick(T, idx_val),   pick(Y, idx_val)
    X_test,  T_test,  Y_test  = pick(X, idx_test),  pick(T, idx_test),  pick(Y, idx_test)

    example = {
        "x_train": torch.from_numpy(X_train).float(),
        "t_train": torch.from_numpy(T_train).float(),
        "y_f_train": torch.from_numpy(Y_train).float(),

        "x_val": torch.from_numpy(X_val).float(),
        "t_val": torch.from_numpy(T_val).float(),
        "y_f_val": torch.from_numpy(Y_val).float(),

        "x_test": torch.from_numpy(X_test).float(),
        "t_test": torch.from_numpy(T_test).float(),
        "y_f_test": torch.from_numpy(Y_test).float(),

        "scaling_info": scaling_info  # 保存每一列的 (min,max)
    }

    # 一致性检查
    for split in ["train", "val", "test"]:
        assert example[f"x_{split}"].shape[0] == example[f"t_{split}"].shape[0] == example[f"y_f_{split}"].shape[0]
        assert example[f"t_{split}"].ndim == 2 and example[f"t_{split}"].shape[1] == 1
        assert example[f"y_f_{split}"].ndim == 2 and example[f"y_f_{split}"].shape[1] == 1

    return example


# def build_test_example_from_observation(
#     observed_data: pd.DataFrame,
#     treatment_name: str,
#     outcome_name: str,
#     confounders: List[str],
#     treatment_values: Union[float, int, Sequence[float]],
#     scaling_info: Dict[str, Tuple[float, float]],
#     dropna: bool = True,
# ):
    
#     # Filter confounders to only those available in the data
#     available_confounders = filter_available_confounders(confounders, observed_data, dataset="kbza")
    
#     # Check if required treatment and outcome columns are available
#     node_to_df_map, _ = get_column_translation_maps("kbza")
    
#     treatment_col = None
#     if treatment_name in node_to_df_map and node_to_df_map[treatment_name] in observed_data.columns:
#         treatment_col = node_to_df_map[treatment_name]
#     elif treatment_name in observed_data.columns:
#         treatment_col = treatment_name
    
#     outcome_col = None  
#     if outcome_name in node_to_df_map and node_to_df_map[outcome_name] in observed_data.columns:
#         outcome_col = node_to_df_map[outcome_name]
#     elif outcome_name in observed_data.columns:
#         outcome_col = outcome_name
    
#     if not treatment_col:
#         raise KeyError(f"Treatment variable '{treatment_name}' not found in data")
#     if not outcome_col:
#         raise KeyError(f"Outcome variable '{outcome_name}' not found in data")
    
#     cols = available_confounders + [treatment_col, outcome_col]
#     print(f"[DEBUG] Using columns for counterfactual: {cols}")
#     df_row = safe_column_access(observed_data, cols, dataset="kbza")
#     tv_value = float(treatment_values)

#     # 直接替换 treatment 值 (use translated column name)
#     df_row.loc[:, treatment_col] = tv_value
#     df = df_row  

#     for col in cols:
#         col_min, col_max = scaling_info.get(col, (None, None))
#         if col_min is None or col_max is None:
#             raise ValueError(f"缺少 {col} 的缩放信息，请确保 scaling_info 中包含该列的缩放范围。")
#         if col_max == col_min:
#             df[col] = 0.0  # 避免除零，全设为 0
#         else:
#             df[col] = (df[col] - col_min) / (col_max - col_min)
    
#     X = df[confounders].to_numpy(dtype=np.float32)
#     T = df[[treatment_name]].to_numpy(dtype=np.float32)  # [1,1]
#     Y = df[[outcome_name]].to_numpy(dtype=np.float32)    # [1,1]

#     # print(T)
#     exit()

#     m = len(df)  # 测试样本条数
#     d = X.shape[1]

#     # 只保留 test 数据，train/val 置为空张量
#     example = {
#         # train (empty)
#         "x_train": torch.from_numpy(X).float(),
#         "t_train": torch.from_numpy(T).float(),
#         "y_f_train": torch.from_numpy(Y).float(),

#         # val (empty)
#         "x_val": torch.from_numpy(X).float(),
#         "t_val": torch.from_numpy(T).float(),
#         "y_f_val": torch.from_numpy(Y).float(),

#         # test (filled with 1 sample)
#         "x_test": torch.from_numpy(X).float(),
#         "t_test": torch.from_numpy(T).float(),
#         "y_f_test": torch.from_numpy(Y).float(),  # 当前实现：使用 observed outcome 的原值（已缩放）

#         "scaling_info": scaling_info,
#     }

#     # 一致性检查（与原函数相同）
#     for split in ["train", "val", "test"]:
#         assert example[f"t_{split}"].ndim == 2 and example[f"t_{split}"].shape[1] == 1
#         assert example[f"y_f_{split}"].ndim == 2 and example[f"y_f_{split}"].shape[1] == 1
#         assert example[f"x_{split}"].shape[0] == example[f"t_{split}"].shape[0] == example[f"y_f_{split}"].shape[0]

#     return example

def build_test_example_from_observation(
    observed_data: pd.DataFrame,
    treatment_name: str,
    outcome_name: str,
    confounders: List[str],
    treatment_values: Union[float, int, Sequence[float]],
    scaling_info: Dict[str, Tuple[float, float]],
    dropna: bool = True,
):
    # 1) 过滤可用混杂项，并取得列名映射
    available_confounders = filter_available_confounders(confounders, observed_data, dataset="kbza")
    node_to_df_map, _ = get_column_translation_maps("kbza")

    # 2) 解析 treatment / outcome 的真实列名（优先使用映射）
    def _resolve_col(name: str) -> str:
        if name in node_to_df_map and node_to_df_map[name] in observed_data.columns:
            return node_to_df_map[name]
        if name in observed_data.columns:
            return name
        raise KeyError(f"Variable '{name}' not found in data")

    treatment_col = _resolve_col(treatment_name)
    outcome_col   = _resolve_col(outcome_name)

    # 3) 选出所需列（注意：这里使用“已翻译”的列名）
    cols = available_confounders + [treatment_col, outcome_col]
    df_row = safe_column_access(observed_data, cols, dataset="kbza")

    if dropna:
        df_row = df_row.dropna(subset=cols)

    # 仅取一行模板（如需也可改为多行模板批量展开）
    if len(df_row) == 0:
        raise ValueError("No valid rows after filtering/NA handling.")
    df_row = df_row.iloc[[0]].copy()  # 保留为 DataFrame 形状

    # 4) 从 scaling_info 获取 treatment 的最小/最大值（用翻译后的列名取）
    if treatment_col not in scaling_info or scaling_info[treatment_col] == (None, None):
        raise ValueError(f"缺少 {treatment_col} 的缩放信息，请确保 scaling_info 中包含该列的缩放范围。")
    t_min, t_max = scaling_info[treatment_col]
    if t_min is None or t_max is None:
        raise ValueError(f"缺少 {treatment_col} 的缩放信息，请确保 scaling_info 中包含该列的缩放范围。")

    # 5) 生成步长为 1 的取值序列，并在最后拼接传入的 treatment_values
    #    注意：不做去重，严格“最后拼上”传入的值
    import numpy as np
    base_grid = list(range(int(np.floor(t_min)), int(np.ceil(t_max)) + 1))

    if isinstance(treatment_values, (list, tuple, np.ndarray)):
        extra_vals = list(treatment_values)
    else:
        extra_vals = [treatment_values]

    candidate_treatments = base_grid + [float(v) for v in extra_vals]

    # 6) 复制模板行，并仅替换 treatment 列值
    df_list = []
    for tv in candidate_treatments:
        tmp = df_row.copy()
        tmp.loc[:, treatment_col] = float(tv)
        df_list.append(tmp)

    df = pd.concat(df_list, ignore_index=True)

    # 7) 对所需列进行缩放（使用“已翻译”的列名）
    for col in cols:
        col_min, col_max = scaling_info.get(col, (None, None))
        if col_min is None or col_max is None:
            raise ValueError(f"缺少 {col} 的缩放信息，请确保 scaling_info 中包含该列的缩放范围。")
        if col_max == col_min:
            df[col] = 0.0  # 避免除零
        else:
            df[col] = (df[col] - col_min) / (col_max - col_min)

    # 8) 组装张量（注意 X/T/Y 都使用“已翻译”的列名）
    X = df[available_confounders].to_numpy(dtype=np.float32)
    T = df[[treatment_col]].to_numpy(dtype=np.float32)   # 形状 [n, 1]
    Y = df[[outcome_col]].to_numpy(dtype=np.float32)     # 形状 [n, 1]
    
    # 9) 返回 dataset（这里让 train/val/test 都等于同一批，以简化下游接口）
    example = {
        # train
        "x_train": torch.from_numpy(X).float(),
        "t_train": torch.from_numpy(T).float(),
        "y_f_train": torch.from_numpy(Y).float(),

        # val
        "x_val": torch.from_numpy(X).float(),
        "t_val": torch.from_numpy(T).float(),
        "y_f_val": torch.from_numpy(Y).float(),

        # test
        "x_test": torch.from_numpy(X).float(),
        "t_test": torch.from_numpy(T).float(),
        "y_f_test": torch.from_numpy(Y).float(),

        "scaling_info": scaling_info,
        "treatment_grid_raw": candidate_treatments,  # 可选：保留未缩放的treatment取值便于追踪
        "treatment_col": treatment_col,
        "outcome_col": outcome_col,
        "confounder_cols": available_confounders,
    }

    # 一致性检查
    for split in ["train", "val", "test"]:
        assert example[f"t_{split}"].ndim == 2 and example[f"t_{split}"].shape[1] == 1
        assert example[f"y_f_{split}"].ndim == 2 and example[f"y_f_{split}"].shape[1] == 1
        assert example[f"x_{split}"].shape[0] == example[f"t_{split}"].shape[0] == example[f"y_f_{split}"].shape[0]

    return example


def build_flow_inverse_example(
    full_data: pd.DataFrame,
    observed_data: pd.DataFrame,
    treatment_name: str,
    outcome_name: str,
    confounders: List[str],
    scaling_info: Dict[str, Tuple[float, float]],
    treatment_lower: float = 0.0,  # 默认 treatment 下限
    treatment_upper: float = 100.0,  # 默认 treatment 上限
    target_variables=None):
    
    # Filter confounders and translate column names
    available_confounders = filter_available_confounders(confounders, observed_data, dataset="kbza")
    node_to_df_map, _ = get_column_translation_maps("kbza")
    
    treatment_col = treatment_name
    if treatment_name in node_to_df_map and node_to_df_map[treatment_name] in observed_data.columns:
        treatment_col = node_to_df_map[treatment_name]
    
    outcome_col = outcome_name  
    if outcome_name in node_to_df_map and node_to_df_map[outcome_name] in observed_data.columns:
        outcome_col = node_to_df_map[outcome_name]
    
    scale_cols = available_confounders + [treatment_col, outcome_col]
    df_row = safe_column_access(observed_data, scale_cols, dataset="kbza")
    if df_row.empty:
        raise ValueError("No rows available in observed_data for the requested columns.")
    df_row = df_row.dropna(subset=scale_cols)
    if df_row.empty:
        raise ValueError("All candidate rows contain NaN values for required columns.")

    # 构造训练样本：保留原观测行，并追加一行目标值为 target_variables 的数据
    base_full = full_data[scale_cols].copy()
    base_full = base_full.dropna(subset=scale_cols)
    if base_full.empty:
        raise ValueError("No valid rows in full_data for required columns.")

    observed_original = df_row.copy()
    target_val = float(target_variables)
    target_row = observed_original.iloc[[0]].copy()
    target_row.loc[:, outcome_col] = target_val

    train_rows = pd.concat([base_full, target_row], ignore_index=True)

    # 测试集：full_data 行 + 原始观测行
    df = pd.concat([base_full, observed_original], ignore_index=True)

    # 缩放 df 与 train_rows（使用实际列名）
    for col in scale_cols:
        col_min, col_max = scaling_info.get(col, (None, None))
        if col_min is None or col_max is None:
            raise ValueError(f"Missing scaling information for column '{col}'. Please ensure 'scaling_info' contains the min and max for this column.")
        if col_max == col_min:
            df[col] = 0.0
            train_rows[col] = 0.0
        else:
            df[col] = (df[col] - col_min) / (col_max - col_min)
            train_rows[col] = (train_rows[col] - col_min) / (col_max - col_min)

    # 将列重命名为统一的节点名，确保 df 和 train_rows 列一致
    if treatment_name != treatment_col:
        df[treatment_name] = df.pop(treatment_col)
        train_rows[treatment_name] = train_rows.pop(treatment_col)
    if outcome_name != outcome_col:
        df[outcome_name] = df.pop(outcome_col)
        train_rows[outcome_name] = train_rows.pop(outcome_col)

    final_cols = available_confounders + [treatment_name, outcome_name]
    df = df[final_cols].dropna(subset=final_cols)
    train_rows = train_rows[final_cols].dropna(subset=final_cols)
    if df.empty:
        raise ValueError("No valid rows remain after removing NaN values for test set.")
    if train_rows.empty:
        raise ValueError("No valid rows remain after removing NaN values for train set.")

    # 将数据转换为 numpy 数组
    X = df[available_confounders].to_numpy(dtype=np.float32)
    T = df[[treatment_name]].to_numpy(dtype=np.float32)  # [m,1]
    Y = df[[outcome_name]].to_numpy(dtype=np.float32)    # [m,1]
    d = X.shape[1]

    X_train = train_rows[available_confounders].to_numpy(dtype=np.float32)
    T_train = train_rows[[treatment_name]].to_numpy(dtype=np.float32)
    Y_train = train_rows[[outcome_name]].to_numpy(dtype=np.float32)

    example = {
        # train：包含原观测行 + 目标值替换行
        "x_train": torch.from_numpy(X_train).float(),
        "t_train": torch.from_numpy(T_train).float(),
        "y_f_train": torch.from_numpy(Y_train).float(),

        # val (empty)
        "x_val": torch.zeros((0, d), dtype=torch.float32),
        "t_val": torch.zeros((0, 1), dtype=torch.float32),
        "y_f_val": torch.zeros((0, 1), dtype=torch.float32),

        # test (filled with generated samples)
        "x_test": torch.from_numpy(X).float(),
        "t_test": torch.from_numpy(T).float(),
        "y_f_test": torch.from_numpy(Y).float(),  # 当前实现：使用 observed outcome 的原值（已缩放）

        "scaling_info": scaling_info,
    }


    # 一致性检查（与原函数相同）
    for split in ["train", "val", "test"]:
        assert example[f"t_{split}"].ndim == 2 and example[f"t_{split}"].shape[1] == 1
        assert example[f"y_f_{split}"].ndim == 2 and example[f"y_f_{split}"].shape[1] == 1
        assert example[f"x_{split}"].shape[0] == example[f"t_{split}"].shape[0] == example[f"y_f_{split}"].shape[0]

    return example


def build_inverse_example(
    observed_data: pd.DataFrame,
    treatment_name: str,
    outcome_name: str,
    confounders: List[str],
    scaling_info: Dict[str, Tuple[float, float]],
    treatment_lower: float = 0.0,  # 默认 treatment 下限
    treatment_upper: float = 100.0,  # 默认 treatment 上限
    n: int = 100,  # 默认分为 n 份
    dropna: bool = True):
    
    # Filter confounders and translate column names
    available_confounders = filter_available_confounders(confounders, observed_data, dataset="kbza")
    node_to_df_map, _ = get_column_translation_maps("kbza")
    
    treatment_col = treatment_name
    if treatment_name in node_to_df_map and node_to_df_map[treatment_name] in observed_data.columns:
        treatment_col = node_to_df_map[treatment_name]
    
    outcome_col = outcome_name  
    if outcome_name in node_to_df_map and node_to_df_map[outcome_name] in observed_data.columns:
        outcome_col = node_to_df_map[outcome_name]
    
    cols = available_confounders + [treatment_col, outcome_col]
    df_row = safe_column_access(observed_data, cols, dataset="kbza")
    treatment_values = np.linspace(treatment_lower, treatment_upper, n)

    df_list = []
    for tv_value in treatment_values:
        df_temp = df_row.copy()
        df_temp.loc[:, treatment_name] = int(tv_value)  # update the value of treatment
        df_list.append(df_temp)

    df = pd.concat(df_list, axis=0, ignore_index=True)
    # print(observed_data)
    # exit()
    # 根据传入的 scaling_info 进行缩放
    for col in cols:
        col_min, col_max = scaling_info.get(col, (None, None))
        if col_min is None or col_max is None:
            raise ValueError(f"Missing scaling information for column '{col}'. Please ensure 'scaling_info' contains the min and max for this column.")
        if col_max == col_min:
            df[col] = 0.0  # 避免除零，全设为 0
        else:
            df[col] = (df[col] - col_min) / (col_max - col_min)

    # 将数据转换为 numpy 数组
    X = df[confounders].to_numpy(dtype=np.float32)
    T = df[[treatment_name]].to_numpy(dtype=np.float32)  # [m,1]
    Y = df[[outcome_name]].to_numpy(dtype=np.float32)    # [m,1]

    m = len(df)  # 测试样本条数
    d = X.shape[1]  # 特征维度

    # 只保留 test 数据，train/val 置为空张量
    example = {
        # train (empty)
        "x_train": torch.zeros((0, d), dtype=torch.float32),
        "t_train": torch.zeros((0, 1), dtype=torch.float32),
        "y_f_train": torch.zeros((0, 1), dtype=torch.float32),

        # val (empty)
        "x_val": torch.zeros((0, d), dtype=torch.float32),
        "t_val": torch.zeros((0, 1), dtype=torch.float32),
        "y_f_val": torch.zeros((0, 1), dtype=torch.float32),

        # test (filled with generated samples)
        "x_test": torch.from_numpy(X).float(),
        "t_test": torch.from_numpy(T).float(),
        "y_f_test": torch.from_numpy(Y).float(),  # 当前实现：使用 observed outcome 的原值（已缩放）

        "scaling_info": scaling_info,
    }

    # 一致性检查（与原函数相同）
    for split in ["train", "val", "test"]:
        assert example[f"t_{split}"].ndim == 2 and example[f"t_{split}"].shape[1] == 1
        assert example[f"y_f_{split}"].ndim == 2 and example[f"y_f_{split}"].shape[1] == 1
        assert example[f"x_{split}"].shape[0] == example[f"t_{split}"].shape[0] == example[f"y_f_{split}"].shape[0]

    return example
    pass



def inverse_scale(values: np.ndarray, col_name: str, scaling_info: Dict[str, Tuple[float, float]]):
    """
    逆缩放：将 [0,1] 区间的值恢复到原始范围。
    values: numpy array，表示需要逆缩放的数据。
    col_name: 列名，用于查找缩放范围。
    scaling_info: 包含每列缩放信息的字典
    """
    col_min, col_max = scaling_info.get(col_name, (None, None))
    if col_min is None or col_max is None:
        raise ValueError(f"Scaling information for column '{col_name}' is missing. Please ensure 'scaling_info' contains the min and max values for this column.")

    # 如果 min 和 max 相等，直接返回常数值
    if col_max == col_min:
        return np.full_like(values, fill_value=col_min, dtype=np.float32)
    
    # 恢复原始数据
    return values * (col_max - col_min) + col_min


def inverse_scaling_ema_result(ema_result_dict, scaling_info, treatment_name):
    """
    根据 scaling_info 对 ema_result_dict 中的 yf_hat 和 ycf_hat 进行逆缩放。
    :param ema_result_dict: 包含预测结果的字典
    :param scaling_info: 用于逆缩放的缩放信息字典
    :param treatment_name: 需要逆缩放的 treatment_name
    :return: 逆缩放后的 ema_result_dict
    """
    yf_hat_scaled = ema_result_dict['yf_hat'].numpy()  # 获取预测的 yf_hat
    ycf_hat_scaled = ema_result_dict['ycf_hat'].numpy()  # 获取预测的 ycf_hat

    # 逆缩放 yf_hat 和 ycf_hat
    yf_hat_original = inverse_scale(yf_hat_scaled, treatment_name, scaling_info)
    ycf_hat_original = inverse_scale(ycf_hat_scaled, treatment_name, scaling_info)

    # 更新 ema_result_dict
    ema_result_dict['yf_hat'] = torch.from_numpy(yf_hat_original).float()
    ema_result_dict['ycf_hat'] = torch.from_numpy(ycf_hat_original).float()

    return ema_result_dict


def get_all_nonroot_ancestors(G: nx.DiGraph):
    """
    遍历所有非根节点，返回 {节点: 祖先集合} 的字典。
    根节点定义：入度为 0。
    """
    result = {}
    for node in G.nodes:
        if G.in_degree(node) == 0:  # 根节点，跳过
            continue
        # nx.ancestors(G, node) 会返回所有祖先节点（不包括自己）
        ancestors = nx.ancestors(G, node)
        result[node] = ancestors
    return result


def find_closest_value(values: np.ndarray, target_values: np.ndarray):
    """
    找到与 target_values 最接近的值及其索引。
    """
    # 计算与目标值的绝对差异
    diff = np.abs(values - target_values)
    
    # 找到最小差异的位置（即最接近目标值的位置）
    closest_idx = np.argmin(diff)
    
    return values[closest_idx], closest_idx


def inverse_scaling_and_find_closest(ema_result_dict, target_values, scaling_info, treatment_name, outcome_name):
    ycf_hat_scaled = ema_result_dict['ycf_hat'].numpy()

    # ycf_hat_original = inverse_scale(ycf_hat_scaled, outcome_name, scaling_info)
    ycf_hat_original = ycf_hat_scaled

    target_values = np.array(target_values, dtype=np.float32)

    closest_outcome_value, closest_idx = find_closest_value(ycf_hat_original, target_values)

    treatment_values = np.linspace(scaling_info[treatment_name][0], scaling_info[treatment_name][1], len(ycf_hat_scaled))
    closest_treatment_value = treatment_values[closest_idx]

    return closest_treatment_value, closest_outcome_value


def compute_slope(full_data: pd.DataFrame, treatment_name: str, outcome_name: str) -> float:
    x = full_data[treatment_name].values
    y = full_data[outcome_name].values
    
    # 按公式：b = cov(x, y) / var(x)
    slope = np.cov(x, y, ddof=0)[0, 1] / np.var(x)
    return slope


def get_trainer(full_data, variables_names, treatment_name, outcome_name, treatment_values, causal_matrix, observed_data, stuid):
    G = build_causal_graph(causal_matrix, variables_names, skip_nodes=[], enforce_dag=True)
    confounders = find_direct_confounders(G, treatment_name, outcome_name, skip_nodes=["L1", "L2", "L3"])  

    dataset_dict = build_example_from_df_split(full_data=full_data, treatment_name=treatment_name, outcome_name=outcome_name, covariate_list=confounders)

    slope = compute_slope(full_data=full_data, treatment_name=treatment_name, outcome_name=outcome_name)

    all_config = Munch.fromDict(get_config("modules/module3_counterfactual_machine/counterfactual_lib/configs/toy1.yaml"))
    config = random_sample_configs(all_config)[0]
    config.exp_num = 0
    config.data.max_samples = 1e99
    # config.checkpoint_dir = config.checkpoint_dir + "_" + treatment_name + "_" + outcome_name
    config.checkpoint_dir = config.checkpoint_dir + "_" + str(stuid) + "_" + treatment_name + "_" + outcome_name
    test_metric = config.test_metric.split(',')

    config.data.covariate_dim = len(confounders)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    trainer = ITETrainer(dataset_dict, config, device).to(device)
    if not os.path.exists(os.path.join(config.checkpoint_dir, "exp0000_run000_best_model.pth")):
        trainer.run()
    return trainer


# def load_model_list(full_data, variables_names, treatment_outcome_list, treatment_values, causal_matrix, observed_data):
#     model_list = {}
#     for treatment_name, outcome_name in treatment_outcome_list:
#         # print("treatment", treatment_name)
#         # print("outcome", outcome_name)
#         model_list[treatment_name + "->" + outcome_name] = get_trainer(full_data, variables_names, treatment_name, outcome_name, treatment_values, causal_matrix, observed_data)
#         pass
#     return model_list

def load_model_list(full_data, variables_names, treatment_outcome_list, treatment_values, causal_matrix, observed_data, stuid_list):
    model_list = {}
    
    for stuid in stuid_list:
        for treatment_name, outcome_name in treatment_outcome_list:
            # print("treatment", treatment_name)
            # print("outcome", outcome_name)
            model_list[treatment_name + "->" + outcome_name] = get_trainer(full_data, variables_names, treatment_name, outcome_name, treatment_values, causal_matrix, observed_data, stuid=stuid)
            pass
    return model_list


def get_percentile_rank(full_data: pd.DataFrame, a, outcome_name: str, tie_method: str = "average") -> float:
    clean_values = full_data[outcome_name].dropna()
    
    # 计算百分位
    pct_good = float(percentileofscore(clean_values, float(a), kind="mean"))
    # print(full_data[outcome_name])
    # print(a)
    rank_pct = min(100.0, max(1.0, round(101.0 - pct_good, 1)))
 
    return rank_pct
    # if outcome_name not in full_data.columns:
    #     raise ValueError(f"列 {outcome_name} 不存在")

    # if outcome_name not in full_data.columns:
    #     raise ValueError(f"列 {outcome_name} 不存在")
    # if pd.isna(a):
    #     raise ValueError("a 为 NaN，无法进行排名。")

    # # 取数值列并去除 NaN
    # s = pd.to_numeric(full_data[outcome_name], errors="coerce").dropna()

    # # 把 a 追加进去
    # s_with_a = pd.concat([s, pd.Series([a])], ignore_index=True)
    # N = len(s_with_a)
    # if N == 0:
    #     # 理论上不会发生，因为至少包含 a
    #     raise ValueError("没有可用于排名的样本。")

    # # 从大到小排名（1 = 最大/最靠前）
    # ranks = s_with_a.rank(method=tie_method, ascending=False)
    # rank_a = ranks.iloc[-1]  # 追加的 a 在最后

    # # 名次百分比 = rank/N * 100
    # pct = rank_a / N * 100.0

    # # 数值稳定：限制到 [0, 100]
    # return float(max(0.0, min(100.0, pct)))


def basic_counterfactual(full_data, variables_names, treatment_name, outcome_name, treatment_values, causal_matrix, observed_data, model_list, stuid):

    G = build_causal_graph(causal_matrix, variables_names, skip_nodes=[], enforce_dag=True)
    
    confounders = find_direct_confounders(G, treatment_name, outcome_name)  

    dataset_dict = build_example_from_df_split(full_data=full_data, treatment_name=treatment_name, outcome_name=outcome_name, covariate_list=confounders)
    # print(dataset_dict)
    # exit(0)
    
    all_config = Munch.fromDict(get_config("modules/module3_counterfactual_machine/counterfactual_lib/configs/toy1.yaml"))
    config = random_sample_configs(all_config)[0]
    config.exp_num = 0
    config.data.max_samples = 1e99
    # config.checkpoint_dir = config.checkpoint_dir + "_" + treatment_name + "_" + outcome_name
    config.checkpoint_dir = config.checkpoint_dir + "_" + str(stuid) + "_" + treatment_name + "_" + outcome_name
    test_metric = config.test_metric.split(',')
    
    config.data.covariate_dim = len(confounders)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # start_time = time.time()
    test_datadict = build_test_example_from_observation(observed_data=observed_data, 
                                                        treatment_name=treatment_name,
                                                        outcome_name=outcome_name,
                                                        confounders=confounders,
                                                        treatment_values=treatment_values,
                                                        scaling_info=dataset_dict["scaling_info"])

    trainer = ITETrainer(dataset_dict, config, device).to(device)

    # model_name = treatment_name + "->" + outcome_name
    # trainer = model_list[model_name]

    if not os.path.exists(os.path.join(config.checkpoint_dir, "exp0000_run000_best_model.pth")):
        trainer.run()
    
    result_dict = trainer.evaluate_and_record(config, test_datadict, test_metric, run_id=0, outcome_name=outcome_name, model_type="forward")

    rank = get_percentile_rank(full_data=full_data, a=result_dict["ycf_hat"][-1][0], outcome_name=outcome_name)

    rank = round(rank, 2)
    result = {"original_treatment": observed_data[[treatment_name]].to_numpy(dtype=np.float32),
              "original_outcome": observed_data[[outcome_name]].to_numpy(dtype=np.float32),
              "intervened_treatment":  treatment_values, 
              "counterfactual_outcome": result_dict["ycf_hat"][-1][0], 
              "rank": rank}
    return result


def inverse_counterfactual(full_data, variables_names, treatment_name, outcome_name, target_values, causal_matrix, observed_data, 
                           node2range=None, model_type="flow", stuid=100004):

    G = build_causal_graph(causal_matrix, variables_names, skip_nodes=[], enforce_dag=True)

    confounders = find_direct_confounders(G, treatment_name, outcome_name)  

    dataset_dict = build_example_from_df_split(full_data=full_data, treatment_name=treatment_name, outcome_name=outcome_name, covariate_list=confounders)

    all_config = Munch.fromDict(get_config("modules/module3_counterfactual_machine/counterfactual_lib/configs/toy1.yaml"))
    config = random_sample_configs(all_config)[0]
    config.exp_num = 0
    config.data.max_samples = 1e99
    # config.checkpoint_dir = config.checkpoint_dir + "_" + treatment_name + "_" + outcome_name
    config.checkpoint_dir = config.checkpoint_dir + "_" + str(stuid) + "_" + treatment_name + "_" + outcome_name
    test_metric = config.test_metric.split(',')

    config.data.covariate_dim = len(confounders)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    trainer = ITETrainer(dataset_dict, config, device).to(device)
    if not os.path.exists(os.path.join(config.checkpoint_dir, "exp0000_run000_best_model.pth")):
        trainer.run()

    if node2range is not None:
        # SetMin, SetMax = node2range.get(n, (None, None))
        treatment_upper, treatment_lower = node2range.get(treatment_name, (None, None))
        pass
    else:
        treatment_upper, treatment_lower = 100.0, 0.0
        pass
    
    if model_type != "flow":
        inverse_datadict = build_inverse_example(observed_data=observed_data, treatment_name=treatment_name, outcome_name=outcome_name, confounders=confounders, scaling_info=dataset_dict["scaling_info"], treatment_upper=treatment_upper, treatment_lower=treatment_lower)
        
        inverse_result_dict = trainer.evaluate_and_record(config, inverse_datadict, test_metric, run_id=0, outcome_name=outcome_name, model_type=model_type)

        closest_treatment_value, closest_outcome_value = inverse_scaling_and_find_closest(inverse_result_dict, target_values, 
                                                                                      dataset_dict["scaling_info"], treatment_name, outcome_name)
        
        result = {"current_treatment": observed_data[[treatment_name]].to_numpy(dtype=np.float32),
              "current_outcome": observed_data[[outcome_name]].to_numpy(dtype=np.float32),
              "required_treatment":  closest_treatment_value, 
              "achieved_outcome": closest_outcome_value, 
              "treatment_name": treatment_name,
              "outcome_name": outcome_name, 
              "rank1": 10.0,"rank2": 10.0, "error": None}

    else:
        
        inverse_datadict = build_flow_inverse_example(
            full_data=full_data,
            observed_data=observed_data,
            treatment_name=treatment_name,
            outcome_name=outcome_name,
            confounders=confounders,
            scaling_info=dataset_dict["scaling_info"],
            treatment_upper=treatment_upper,
            treatment_lower=treatment_lower,
            target_variables=target_values,
        )

        inverse_result_dict = trainer.evaluate_and_record(
            config,
            inverse_datadict,
            test_metric,
            run_id=0,
            outcome_name=treatment_name,
            model_type=model_type,
        )


        predicted_treatment = float(inverse_result_dict["yf_hat"][-1][-1])

        # print(predicted_treatment)
        # exit()
        rank1 = get_percentile_rank(full_data=full_data, a=predicted_treatment, outcome_name=treatment_name)
        rank2 = get_percentile_rank(full_data=full_data, a=target_values, outcome_name=outcome_name)

        rank1 = round(rank1, 2)
        rank2 = round(rank2, 2)
        result = {"current_treatment": observed_data[[treatment_name]].to_numpy(dtype=np.float32),
              "current_outcome": observed_data[[outcome_name]].to_numpy(dtype=np.float32),
              "required_treatment":  predicted_treatment, 
              "achieved_outcome": target_values, 
              "treatment_name": treatment_name,
              "outcome_name": outcome_name,
              "rank1": rank1, "rank2":rank2, "error": None}

    
    # return closest_treatment_value, closest_outcome_value
    
    return result


def tensor2value(val):
    scalar_value = val.item()  # 转换为标量
    rounded_value = round(scalar_value, 1)
    return rounded_value
    pass


def lowest_cost_treatment(data_list):
    min_diff = float('inf') 
    closest_treatment_name = data_list[0]["treatment_name"]
    for item in data_list:
        if item["error"] is not None:
            continue
        # 提取原始治疗和结果
        original_treatment= item["current_treatment"].item()  # 提取标量
        intervened_treatment = item["required_treatment"]
        
        # 计算差值
        diff = abs(intervened_treatment - original_treatment)
        
        # 更新最小差值
        if diff < min_diff:
            min_diff = diff
            closest_treatment_name = item["treatment_name"]

    return closest_treatment_name



def get_treatment_effect_pairs(causal_matrix, variable_names, skip_nodes=None):
    # 生成因果图
    G = causal_matrix
    
    treatment_effect_pairs = []

    # 遍历所有节点，寻找非根节点
    for effect in G.nodes():
        # 如果 effect 是根节点，则跳过
        if G.in_degree(effect) == 0:
            continue
        
        # 获取该 effect 的所有父节点 (treatment)
        treatments = list(G.predecessors(effect))
        
        # 对于每个父节点，记录 (treatment, effect)
        for treatment in treatments:
            if treatment in skip_nodes:
                continue
            treatment_effect_pairs.append((treatment, effect))
    
    return treatment_effect_pairs

# def get_treatment_effect_pairs(causal_matrix, variable_names, skip_nodes=None):
#     if skip_nodes is None:
#         skip_nodes = []

#     treatment_effect_pairs = []
#     # print(dir(causal_matrix))
    
#     # 遍历所有不同的两个节点
#     for i, treatment in enumerate(causal_matrix.nodes):
#         if treatment in skip_nodes:
#             continue
#         for j, effect in enumerate(causal_matrix.nodes):
#             if i == j:  # 跳过相同的节点
#                 continue
#             if effect in skip_nodes:
#                 continue
#             treatment_effect_pairs.append((treatment, effect))
#     # print(len(treatment_effect_pairs))
#     # exit()
    
#     return treatment_effect_pairs


Number = Union[int, float]

def bmi_from_weight_height(weight_kg: Number, height_m: Number) -> float:
    """
    已知体重(kg)与身高(m)，计算 BMI = weight_kg / height_m^2
    """
    if weight_kg <= 0:
        raise ValueError("weight_kg 必须为正数。")
    if height_m <= 0:
        raise ValueError("height_m 必须为正数（单位：米）。")
    height_m = height_m * 0.01
    return float(weight_kg) / (float(height_m) ** 2)


def weight_from_bmi_height(bmi: Number, height_m: Number) -> float:
    """
    已知 BMI 与身高(m)，反推体重(kg)：
    weight_kg = BMI * height_m^2
    """
    print("daasfasdfadfasdfsdf")
    if bmi <= 0:
        raise ValueError("bmi 必须为正数。")
    if height_m <= 0:
        raise ValueError("height_m 必须为正数（单位：米）。")
    height_m = height_m * 0.01
    return float(bmi) * (float(height_m) ** 2)


def height_from_bmi_weight(bmi: Number, weight_kg: Number) -> float:
    """
    已知 BMI 与体重(kg)，反推身高(m)：
    height_m = sqrt(weight_kg / BMI)
    """
    if bmi <= 0:
        raise ValueError("bmi 必须为正数。")
    if weight_kg <= 0:
        raise ValueError("weight_kg 必须为正数。")
    return 100 * math.sqrt(float(weight_kg) / float(bmi))


def compute_outcome(
    treatment_name: Literal["Height", "Weight", "BMI"],
    other_name:     Literal["Height", "Weight", "BMI"],
    outcome_name:   Literal["Height", "Weight", "BMI"],
    observed_data:  Union[pd.DataFrame, pd.Series],
    treatment_value: Union[Number, Sequence[Number], pd.Series, np.ndarray],
) -> pd.Series:
    all_keys = {"Height", "Weight", "BMI"}
    triplet = {treatment_name, other_name, outcome_name}
    if triplet != all_keys:
        raise ValueError("三个名字必须正好是 {'Height','Weight','BMI'} 且互不相同。")

    # --- 规范 observed_data：若为 Series，则转成一行 DataFrame ---
    if isinstance(observed_data, pd.Series):
        observed_df = observed_data.to_frame().T
    else:
        observed_df = observed_data
    if other_name not in observed_df.columns:
        raise KeyError(f"observed_data 缺少列: {other_name}")

    idx = observed_df.index

    # --- 规范 treatment_value -> 与 DataFrame 对齐的 Series（标量可广播） ---
    if isinstance(treatment_value, pd.Series):
        tv = pd.to_numeric(treatment_value.reindex(idx), errors="coerce")
    elif isinstance(treatment_value, (np.ndarray, list, tuple)):
        arr = np.asarray(treatment_value)
        if arr.size == 1:
            tv = pd.Series([float(arr.item())] * len(idx), index=idx, dtype="float")
        elif arr.size == len(idx):
            tv = pd.Series(arr, index=idx, dtype="float")
        else:
            raise ValueError("treatment_value 长度必须为 1 或与 observed_data 行数一致。")
        tv = pd.to_numeric(tv, errors="coerce")
    else:
        tv = pd.Series([float(treatment_value)] * len(idx), index=idx, dtype="float")

    # 另一已知量按列取成 Series（这里是一行，所以长度为 1）
    ov = pd.to_numeric(observed_df[other_name], errors="coerce")

    def _safe_apply(f, *cols) -> pd.Series:
        def _one(*xs):
            if any(pd.isna(x) for x in xs):
                return np.nan
            try:
                return f(*xs)
            except Exception:
                return np.nan
        return pd.Series((_one(*xs) for xs in zip(*cols)), index=idx, dtype="float")

    if outcome_name == "BMI":
        # 需要 Height & Weight -> BMI(weight, height)
        if treatment_name == "Height" and other_name == "Weight":
            height, weight = tv, ov
        elif treatment_name == "Weight" and other_name == "Height":
            weight, height = tv, ov
        else:
            raise ValueError("要计算 BMI 时，已知必须是 Height 与 Weight。")
        return _safe_apply(bmi_from_weight_height, weight, height)

    if outcome_name == "Weight":
        # 需要 BMI & Height -> Weight(bmi, height)
        if treatment_name == "BMI" and other_name == "Height":
            bmi, height = tv, ov
        elif treatment_name == "Height" and other_name == "BMI":
            height, bmi = tv, ov
        else:
            raise ValueError("要计算 Weight 时，已知必须是 BMI 与 Height。")
        return _safe_apply(weight_from_bmi_height, bmi, height)

    # outcome_name == "Height"：需要 BMI & Weight -> Height(bmi, weight)
    if treatment_name == "BMI" and other_name == "Weight":
        bmi, weight = tv, ov
    elif treatment_name == "Weight" and other_name == "BMI":
        weight, bmi = tv, ov
    else:
        raise ValueError("要计算 Height 时，已知必须是 BMI 与 Weight。")
    return _safe_apply(height_from_bmi_weight, bmi, weight)


def build_missing_msg(missing_vars):
    if len(missing_vars) == 1:
        return f"The variable '{missing_vars[0]}' is missing. Please provide its value to proceed."
    else:
        vars_str = ", ".join(missing_vars)
        return f"The following variables are missing: {vars_str}. Please provide their values to proceed."


# ---------- Grade -> Age(months) ----------
GRADE_TO_AGE_YEARS = {
    "KG1": 5.5, "KG2": 6.5,
    "G1": 7.5, "G2": 8.5, "G3": 9.5, "G4": 10.5, "G5": 11.5, "G6": 12.5,
    "G7": 13.5, "G8": 14.5, "G9": 15.5, "G10": 16.5, "G11": 17.5, "G12": 18.5,
}
def grade_to_age_months(latest_grade: str) -> int:
    g = str(latest_grade).upper().strip()
    if g not in GRADE_TO_AGE_YEARS:
        raise KeyError(f"Unknown grade: {latest_grade}")
    return int(round(GRADE_TO_AGE_YEARS[g] * 12))

# ---------- 互算 BMI / 身高 / 体重 ----------
def bmi_from_weight_height(weight_kg: float, height_cm: float) -> float:
    return float(weight_kg / (height_cm / 100.0) ** 2)

def weight_from_bmi_height(bmi: float, height_cm: float) -> float:
    return float(bmi * (height_cm / 100.0) ** 2)

def height_from_bmi_weight(bmi: float, weight_kg: float) -> float:
    h_m = (weight_kg / max(bmi, 1e-8)) ** 0.5
    return float(h_m * 100.0)

# ---------- 取 LMS 参数：优先用 WHO 表；否则用 full_data 近似拟合（按性别分组） ----------
def _resolve_lms(gender, latest_grade, who_lms_table: pd.DataFrame, full_data: pd.DataFrame):
    # 1) 尝试用 WHO LMS 表（严格、可复现）
    if who_lms_table is not None and len(who_lms_table) > 0:
        # 兼容常见列名
        cols = {c.lower(): c for c in who_lms_table.columns}
        sex_col = cols.get("sex") or cols.get("gender")
        age_col = cols.get("age_months") or cols.get("agemonths") or cols.get("age_in_months")
        L_col = cols.get("l") or "L"
        M_col = cols.get("m") or "M"
        S_col = cols.get("s") or "S"

        if sex_col and age_col and L_col in who_lms_table.columns and M_col in who_lms_table.columns and S_col in who_lms_table.columns:
            age_m = grade_to_age_months(latest_grade)
            # 先同性别、同月龄精确匹配；否则在同性别内找最近的月龄
            sub = who_lms_table[who_lms_table[sex_col] == gender]
            if len(sub) == 0:
                sub = who_lms_table  # 万一编码不同，放宽到全体
            if age_col in sub.columns:
                idx = (sub[age_col] - age_m).abs().astype(float).idxmin()
                row = sub.loc[idx]
            else:
                row = sub.iloc[0]
            L, M, S = float(row[L_col]), float(row[M_col]), float(row[S_col])
            return L, M, S

    # 2) 退路：用 full_data 中 (BMI, WHO_Zscore) 的关系按性别拟合（令 L≈0）
    df = full_data.copy()
    if "BMI" not in df.columns or "WHO_Zscore" not in df.columns:
        # 再退路，尽量给温和的默认值
        return 0.0, 17.0, 0.12

    df["BMI"] = pd.to_numeric(df["BMI"], errors="coerce")
    df["WHO_Zscore"] = pd.to_numeric(df["WHO_Zscore"], errors="coerce")
    if "Gender" in df.columns:
        sub = df[df["Gender"] == gender]
        if sub["BMI"].notna().sum() >= 3 and sub["WHO_Zscore"].notna().sum() >= 3:
            x = np.log(sub["BMI"].dropna().to_numpy())
            y = sub.loc[sub["BMI"].notna(), "WHO_Zscore"].to_numpy()
            if len(x) >= 2 and np.std(x) > 1e-8:
                m, b = np.polyfit(x, y, 1)    # z = m ln(BMI) + b
                if abs(m) > 1e-10:
                    S = 1.0 / m
                    M = float(np.exp(-b * S))
                    return 0.0, M, S

    # 最末退路：全体拟合
    x = np.log(df["BMI"].dropna().to_numpy())
    y = df.loc[df["BMI"].notna(), "WHO_Zscore"].to_numpy()
    if len(x) >= 2 and np.std(x) > 1e-8:
        m, b = np.polyfit(x, y, 1)
        if abs(m) > 1e-10:
            S = 1.0 / m
            M = float(np.exp(-b * S))
            return 0.0, M, S

    return 0.0, 17.0, 0.12

def who_z_from_bmi(bmi: float, gender, latest_grade, who_lms_table, full_data) -> float:
    L, M, S = _resolve_lms(gender, latest_grade, who_lms_table, full_data)
    if abs(L) < 1e-10:
        return float(np.log(bmi / M) / S)
    else:
        return float((((bmi / M) ** L) - 1.0) / (L * S))

def bmi_from_who_z(z: float, gender, latest_grade, who_lms_table, full_data) -> float:
    L, M, S = _resolve_lms(gender, latest_grade, who_lms_table, full_data)
    if abs(L) < 1e-10:
        return float(M * np.exp(S * z))
    else:
        return float(M * (1.0 + L * S * z) ** (1.0 / L))

def return_msg(types, full_data, latest_grade, variables_names, causal_matrix, observed_data, treatment_name, outcome_name, target_value, 
               node2range=None, stuid=10000, stu_list=None, skip_list = ["L1", "L2", "L3", "L4", "L5", "L6", "Gender", "Cycle", "Email", "DOB", "Name", "Student_ID", "Surname"], spec_child=None):
    G = build_causal_graph(causal_matrix, variables_names, skip_nodes=[], enforce_dag=True)
    
    # need to be changed
    if latest_grade is not None:
        full_data = full_data.copy()  
        full_data["Grade_Level"] = latest_grade
    special_case_list = ["Height", "Weight", "BMI"]

    if types == "pretrain":
        treatment_outcome_pair = []
        treatment_outcome_pair = get_treatment_effect_pairs(causal_matrix=G, variable_names=variables_names, skip_nodes=skip_list)
        # load_model_list(full_data, variables_names, treatment_outcome_pair, target_value, causal_matrix, observed_data)
        load_model_list(full_data, variables_names, treatment_outcome_pair, target_value, causal_matrix, observed_data, stuid_list=stu_list)

        return ""
        pass
    
    parents, children = direct_parents_children(G, outcome_name, skip_nodes=skip_list)
    
    start_time = time.time()
    # treatment_outcome_pair = get_treatment_effect_pairs(causal_matrix=G, variable_names=variables_names, skip_nodes=skip)

    end_time = time.time()
    elapsed_time = end_time - start_time
    print(f"Function runtime: {elapsed_time:.5f} seconds")

    model_list = None
    if types == "forward":
        spec_child_flag = 0
        # print(check_is_descendant(G, outcome_name, spec_child, skip_list))
        print(spec_child)
        print(outcome_name)
        print("\n\n\n\n\n")
        if spec_child != None:
            children = [spec_child]
            
            if not check_is_descendant(G, outcome_name, spec_child, skip_list):
                spec_child_flag = 1
                text  = spec_child + " is unchanged since " + outcome_name + " is not the descendant"
                print(text)
                print("\n\n\n\n\n\n")

        child_result_list = []
        start_time = time.time()
        for chi in children:
            # start_time = time.time()
            # observed_data[outcome_name] = np.nan # just for test Nan cases
            if observed_data[outcome_name].isna().any() or observed_data[chi].isna().any():
                # text = outcome_name + " or " + chi + " have not been recorded in the system!"
                missing_vars = []
                if observed_data[outcome_name].isna().any():
                    missing_vars.append(outcome_name)
                if observed_data[chi].isna().any():
                    missing_vars.append(chi)
                text = build_missing_msg(missing_vars)
                child_result_list.append({"error": text})
            else:
                if chi in special_case_list and outcome_name in special_case_list:
                    missing = (set(special_case_list) - {chi, outcome_name}).pop()
                    result = compute_outcome(treatment_name=outcome_name, other_name=missing, outcome_name=chi, observed_data=observed_data, treatment_value=target_value)
                    result = float(result.iloc[0])
                    result = torch.tensor(result, dtype=torch.float32)

                    rank = get_percentile_rank(full_data=full_data, a=result, outcome_name=chi)
                    rank = round(rank, 2)

                    child_result_list.append({"observed_value": observed_data[outcome_name].iloc[0], "counterfactual_value": result, "treatment_name": outcome_name, "outcome_name": chi,
                    "rank": rank, "error": None})


                # --- 新增：当 child 是 WHO_Zscore，且 treatment 是 Height/Weight/BMI ---
                elif chi == "WHO_Zscore" and outcome_name in {"BMI", "Height", "Weight"}:
                    need_cols = ["Gender"]
                    if outcome_name == "Height": need_cols.append("Weight")
                    if outcome_name == "Weight": need_cols.append("Height")
                    missing_vars = [c for c in need_cols if (c not in observed_data.columns) or observed_data[c].isna().any()]
                    if missing_vars:
                        text = build_missing_msg(missing_vars)
                        child_result_list.append({"error": text})
                    elif latest_grade is None:
                        child_result_list.append({"error": build_missing_msg(["latest_grade"])})
                    else:
                        # 先得到干预后 BMI
                        if outcome_name == "BMI":
                            bmi_cf = float(target_value)
                        elif outcome_name == "Height":
                            w = float(observed_data["Weight"].iloc[0])
                            bmi_cf = bmi_from_weight_height(w, float(target_value))
                        else:  # Weight
                            h = float(observed_data["Height"].iloc[0])
                            bmi_cf = bmi_from_weight_height(float(target_value), h)

                        gender = observed_data["Gender"].iloc[0]
                        z_cf = who_z_from_bmi(bmi=bmi_cf, gender=gender, latest_grade=latest_grade, who_lms_table=None, full_data=full_data)
                        result = torch.tensor(float(z_cf), dtype=torch.float32)
                        rank = get_percentile_rank(full_data=full_data, a=float(result), outcome_name=chi)
                        rank = round(rank, 2)
                        child_result_list.append({"observed_value": observed_data[outcome_name].iloc[0], "counterfactual_value": result, "treatment_name": outcome_name, "outcome_name": chi, "rank": rank, "error": None})


                else:
                    # child_result_list.append({"observed_value": result["original_treatment"], "counterfactual_value": result["counterfactual_outcome"], "treatment_name": outcome_name, "outcome_name": chi, "rank": result["rank"], "error": None})
                    if spec_child_flag == 0:
                        result = basic_counterfactual(full_data, variables_names, treatment_name=outcome_name, outcome_name=chi, treatment_values=target_value, causal_matrix=causal_matrix, observed_data=observed_data, model_list=model_list, stuid=stuid)
                        child_result_list.append({"observed_value": result["original_treatment"], "counterfactual_value": result["counterfactual_outcome"], "treatment_name": outcome_name, "outcome_name": chi, "rank": result["rank"], "error": None, "spec_child_flag":spec_child_flag})
                        pass
                    else:
                        child_result_list.append({"error": text, "spec_child_flag":spec_child_flag})
                        pass
            
        end_time = time.time()
        elapsed_time = end_time - start_time
        print(f"Elapsed time: {elapsed_time:.5f} seconds")

        sentence = {}
        for idx, child_result in enumerate(child_result_list):
            # sen = generate_simple_counterfactual_sentence(treatment_new=tensor2value(child_result["observed_value"]), outcome_new=tensor2value(child_result["counterfactual_value"]), treatment_name=child_result["treatment_name"], outcome_name=child_result["outcome_name"], unit="points")
            if child_result["error"] is not None:
                sentence[children[idx]] = "potential threats:" + child_result["error"]
            elif child_result["spec_child_flag"] == 1:
                sentence = {"error": text}
            else:
                sen = generate_simple_counterfactual_sentence(treatment_new=target_value, outcome_new=tensor2value(child_result["counterfactual_value"]), treatment_name=child_result["treatment_name"], outcome_name=child_result["outcome_name"], unit=" ", rank=child_result["rank"])
                obs = torch.as_tensor(child_result["observed_value"], dtype=child_result["counterfactual_value"].dtype)
                cf = child_result["counterfactual_value"]

                if obs > cf:
                    sen = "potential threats:" + sen
                else:
                    sen = "success scenario:" + sen
                sentence[children[idx]] = sen
             
        print("\n\n\n")
        for k, v in sentence.items():
            print(k, ":", v)

        return sentence

    # 多个outcome分情况讨论
    
    elif types == "inverse":
        result = inverse_counterfactual(full_data=full_data, variables_names=variables_names, treatment_name=treatment_name, outcome_name=outcome_name, target_values=target_value, causal_matrix=causal_matrix, observed_data=observed_data, node2range=node2range, stuid=stuid)
        sentence = render_teacher_feedback_batch([result], unit="", seed=7)
        # print("\n\n\n")
        # print(sentence)
        return sentence

    elif types == "cost":
        parsent_result_list = []
        # treatment_name = "GL_NGRT_FORMA_2324"
        # outcome_name = "Arabic_Language_2324_Term1"
        # print("tedafd", full_data["GL_NGRT_FORMA_2324"])
        # exit()
        ancestors = all_ancestors(G, outcome_name, skip_nodes=skip_list)

        unchange_flag = 0

        for par in ancestors:
            if not check_is_ancestor(G, treatment_name, outcome_name, skip_list):
                unchange_flag = 1
                text  = outcome_name + " is unchanged since " + treatment_name + " is not the ancestor"
                # result = {"treatment_name": par, "outcome_name": outcome_name, "error": text}
                result = {"error": text}
                parsent_result_list.append(result)
            elif observed_data[outcome_name].isna().any() or observed_data[par].isna().any():
                missing_vars = []
                if observed_data[outcome_name].isna().any():
                    missing_vars.append(outcome_name)
                if observed_data[par].isna().any():
                    missing_vars.append(par)
                text = build_missing_msg(missing_vars)
                result = {"treatment_name": par, "outcome_name": outcome_name, "error": text}
                parsent_result_list.append(result)
            else:
                if par in special_case_list and outcome_name in special_case_list:
                    missing = (set(special_case_list) - {par, outcome_name}).pop()
                    print(par, outcome_name)
                    print(par, observed_data[par].iloc[0], "next\n", missing, observed_data[missing].iloc[0], "next\n", outcome_name, observed_data[outcome_name].iloc[0])
                    print("end")
                    outcome_result = compute_outcome(treatment_name=outcome_name, other_name=missing, outcome_name=par, observed_data=observed_data, treatment_value=target_value)
                    outcome_result = float(outcome_result.iloc[0])
                    
                    rank1 = get_percentile_rank(full_data=full_data, a=outcome_result, outcome_name=par)
                    rank2 = get_percentile_rank(full_data=full_data, a=target_value, outcome_name=outcome_name)

                    rank1 = round(rank1, 2)
                    rank2 = round(rank2, 2)

                    result = {"current_treatment": observed_data[[treatment_name]].to_numpy(dtype=np.float32),
                            "current_outcome": observed_data[[outcome_name]].to_numpy(dtype=np.float32),
                            "required_treatment":  outcome_result, 
                            "achieved_outcome": target_value, 
                            "treatment_name": treatment_name,
                            "outcome_name": outcome_name,
                            "rank1": rank1, "rank2":rank2, "error": None}
                    parsent_result_list.append(result)


                # --- 新增：目标是 WHO_Zscore，反求 Height/Weight/BMI 的所需值 ---
                elif outcome_name == "WHO_Zscore" and par in {"BMI", "Height", "Weight"}:
                    need_cols = ["Gender"]
                    if par == "Height": need_cols.append("Weight")
                    if par == "Weight": need_cols.append("Height")
                    missing_vars = [c for c in need_cols if (c not in observed_data.columns) or observed_data[c].isna().any()]
                    if missing_vars:
                        text = build_missing_msg(missing_vars)
                        result = {"treatment_name": par, "outcome_name": outcome_name, "error": text}
                        parsent_result_list.append(result)
                    elif latest_grade is None:
                        result = {"treatment_name": par, "outcome_name": outcome_name, "error": build_missing_msg(["latest_grade"])}
                        parsent_result_list.append(result)
                    else:
                        gender = observed_data["Gender"].iloc[0]
                        bmi_req = bmi_from_who_z(z=float(target_value), gender=gender, latest_grade=latest_grade, who_lms_table=None, full_data=full_data)
                        if par == "BMI":
                            outcome_result = float(bmi_req)
                        elif par == "Weight":
                            h = float(observed_data["Height"].iloc[0])
                            outcome_result = weight_from_bmi_height(bmi_req, h)
                        else:  # Height
                            w = float(observed_data["Weight"].iloc[0])
                            outcome_result = height_from_bmi_weight(bmi_req, w)

                        rank1 = get_percentile_rank(full_data=full_data, a=float(outcome_result), outcome_name=par)
                        rank2 = get_percentile_rank(full_data=full_data, a=float(target_value), outcome_name=outcome_name)
                        result = {"current_treatment": observed_data[[treatment_name]].to_numpy(dtype=np.float32),
                                  "current_outcome": observed_data[[outcome_name]].to_numpy(dtype=np.float32),
                                  "required_treatment":  outcome_result,
                                  "achieved_outcome":     target_value,
                                  "treatment_name": treatment_name,
                                  "outcome_name":   outcome_name,
                                  "rank1": round(rank1, 2), "rank2": round(rank2, 2),
                                  "error": None}
                        parsent_result_list.append(result)


                else:
                    result = inverse_counterfactual(full_data=full_data, variables_names=variables_names, treatment_name=par, outcome_name=outcome_name, target_values=target_value, causal_matrix=causal_matrix, observed_data=observed_data, node2range=node2range, stuid=stuid)
                    parsent_result_list.append(result)

        print("\n\n")

        sentence = {}
        
        # for par, line in zip(parents, render_teacher_feedback_batch(parsent_result_list, unit="", seed=7)):
        for par, line in zip(ancestors, render_teacher_feedback_batch(parsent_result_list, unit="", seed=7)):
            if treatment_name == par:
                sentence[par] = line #+ "(" + str(observed_data[outcome_name])
            if treatment_name == "Gender":
                sentence["Gender"] = "No actionable recommendations can be provided because gender cannot be changed."
        
        if len(parsent_result_list) != 0 and len(sentence.keys()) != 0:
            closest_treatment_name = lowest_cost_treatment(parsent_result_list)
        else:
            closest_treatment_name = "None"
        # print("lowest cost treatment:", closest_treatment_name)
        if unchange_flag == 1:
            sentence[treatment_name] = parsent_result_list[0]
            closest_treatment_name = "None"

        return sentence, closest_treatment_name
    pass

# curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "inverse", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Health"], "targets": "Health:Weight=80.58", "write_files": true }'

# curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "inverse", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Health"], "targets": "Health:BMI=20.58", "write_files": true }'

# curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "inverse", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Health"], "targets": "Health:Height=180.58", "write_files": true }'

# curl -X POST http://localhost:8001/run -H "Content-Type: application/json" -d '{ "mode": "forward", "student_id": "100004", "dataset": "kbza", "iteration": "8th_iteration", "categories": ["Health"], "targets": "Health:Height=180.58", "write_files": true }'
