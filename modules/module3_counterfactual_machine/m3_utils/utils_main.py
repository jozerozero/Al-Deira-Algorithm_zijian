import numpy as np
import pandas as pd
import networkx as nx
# from dowhy import gcm
import numpy as np
from pathlib import Path
# from dowhy.gcm.ml import SklearnRegressionModel
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from concurrent.futures import ThreadPoolExecutor, as_completed
import random
from typing import Dict, List, Union, Optional
import os
import tqdm
from collections import defaultdict, deque
from typing import Dict, Any, List, Tuple
from modules.module4_actual_performance.m4_utils.utils_main import get_available_subjects
tqdm.tqdm = lambda *args, **kwargs: args[0] 

TEMPLATES = [
    "If your {T} moves from {T_old}{unit} to {T_new}{unit} ({T_change_word} by {T_delta}{unit}), your {Y} is likely to {Y_change_word} to {Y_new}{unit}.",
    "Improving your {T} from {T_old}{unit} to {T_new}{unit} could help raise your {Y} to {Y_new}{unit}.",
    "If your performance in {T} drops from {T_old}{unit} to {T_new}{unit}, your {Y} may also {Y_change_word} to {Y_new}{unit}.",
    "When you adjust your {T} to {T_new}{unit}, it often leads to your {Y} changing to about {Y_new}{unit}.",
    "By raising {T} from {T_old}{unit} to {T_new}{unit}, you can expect your {Y} to {Y_change_word} by {Y_delta}{unit}.",
    "A decrease in {T} (from {T_old}{unit} to {T_new}{unit}) tends to cause {Y} to {Y_change_word} as well.",
    "Your {Y} result of {Y_new}{unit} can be partly explained by your change in {T} from {T_old}{unit} to {T_new}{unit}.",
    "If you work on improving {T}, moving from {T_old}{unit} to {T_new}{unit}, we often see {Y} improve to around {Y_new}{unit}.",
    "Raising {T} to {T_new}{unit} may have a positive effect on {Y}, bringing it closer to {Y_new}{unit}.",
    "Lowering {T} from {T_old}{unit} to {T_new}{unit} can lead to a drop in {Y} to {Y_new}{unit}.",
    "Once your {T} reaches {T_new}{unit}, we can expect your {Y} to {Y_change_word} to {Y_new}{unit}.",
    "Improving {T} by {T_delta}{unit} might support your {Y} going up to {Y_new}{unit}.",
    "If your {T} performance weakens (from {T_old}{unit} to {T_new}{unit}), your {Y} could also be affected, moving to {Y_new}{unit}.",
    "When your {T} changes, it can directly influence {Y} — as seen in your move from {Y_old}{unit} to {Y_new}{unit}.",
    "A higher {T} score, such as {T_new}{unit}, often correlates with a better {Y} result, like {Y_new}{unit}.",
    "Working on {T} and bringing it to {T_new}{unit} could be a good way to help your {Y} reach {Y_new}{unit}.",
    "If your {T} falls from {T_old}{unit} to {T_new}{unit}, it might cause your {Y} to {Y_change_word} to {Y_new}{unit}.",
    "Your change in {T} ({T_old}{unit} → {T_new}{unit}) has likely contributed to the change in {Y} ({Y_old}{unit} → {Y_new}{unit}).",
    "When your {T} improves, your {Y} tends to improve as well — in this case, from {Y_old}{unit} to {Y_new}{unit}.",
    "Keeping your {T} strong at around {T_new}{unit} can help maintain or even improve your {Y} to {Y_new}{unit}."
]

COUNTERFACTUAL_TEMPLATES_SIMPLE = [
    "If your {B} were set to {B_new}{unit}, your {C} would likely be {C_new}{unit}.",
    "Had your {B} been {B_new}{unit}, your {C} could have been {C_new}{unit}.",
    "If you reached {B} = {B_new}{unit}, we would expect {C} to be about {C_new}{unit}.",
    "Changing your {B} to {B_new}{unit} would result in {C} at around {C_new}{unit}.",
    "If {B} improved to {B_new}{unit}, your {C} might reach {C_new}{unit}.",
    "Had {B} been adjusted to {B_new}{unit}, your {C} would probably be {C_new}{unit}.",
    "If we set {B} to {B_new}{unit}, your {C} might rise to {C_new}{unit}.",
    "A change in {B} to {B_new}{unit} would likely bring {C} to {C_new}{unit}.",
    "If {B} had been {B_new}{unit}, the outcome for {C} would have been {C_new}{unit}.",
    "Adjusting {B} to {B_new}{unit} would move {C} to {C_new}{unit}.",
    "With {B} at {B_new}{unit}, we would expect {C} to be approximately {C_new}{unit}.",
    "If {B} were reduced to {B_new}{unit}, {C} might be {C_new}{unit}.",
    "Had you reached {B} = {B_new}{unit}, your {C} would likely be {C_new}{unit}.",
    "If {B} had been {B_new}{unit}, the predicted value for {C} would have been {C_new}{unit}.",
    "Changing {B} to {B_new}{unit} would have set {C} to {C_new}{unit}.",
    "If {B} were adjusted upward to {B_new}{unit}, {C} would likely be {C_new}{unit}.",
    "A hypothetical change of {B} to {B_new}{unit} would bring {C} to {C_new}{unit}.",
    "If {B} had been {B_new}{unit} instead, {C} could have reached {C_new}{unit}.",
    "Setting {B} to {B_new}{unit} would make {C} {C_new}{unit}.",
    "If {B} were fixed at {B_new}{unit}, {C} would settle at {C_new}{unit}."
]

def _round_delta(d: float) -> Union[int, float]:
    """Neat rounding: cast to int if very close; otherwise keep few decimals."""
    return int(d) if abs(d - int(d)) < 1e-9 else round(d, 4)

def _round2(x: float) -> Union[int, float]:
    """Round to 2 decimal places, drop .0 if integer."""
    val = round(x, 2)
    return int(val) if abs(val - int(val)) < 1e-9 else val

def _change_word_en(new: float, old: float) -> str:
    if new > old:
        return "increase"
    elif new < old:
        return "decrease"
    else:
        return "stay the same"

def render_teacher_feedback(
    treatment_name: str,
    outcome_name: str,
    result: Dict[str, float],
    unit: str = "points",
    seed: Optional[int] = None,
    templates: Optional[List[str]] = None
) -> str:
    """
    Generate one teacher-tone English sentence given a single result dict.

    Parameters
    ----------
    treatment_name : str
        Name of the treatment (parent node), e.g., "Algebra".
    outcome_name : str
        Name of the outcome (child node), e.g., "Mathematics".
    result : dict
        Must contain keys:
            - "current_treatment": observed_value of treatment (float)
            - "required_treatment": target treatment value (float)
            - "current_outcome"  : current outcome value (float)
            - "achieved_outcome" : outcome after intervention (float)
    unit : str
        Measurement unit wording, default "points".
    seed : Optional[int]
        Seed for reproducible template choice.
    templates : Optional[List[str]]
        Custom templates; defaults to TEMPLATES above.

    Returns
    -------
    str
        One formatted teacher-tone sentence.
    """
    if templates is None:
        templates = TEMPLATES
    if seed is not None:
        random.seed(seed)

    T_old = float(result["current_treatment"])
    T_new = float(result["required_treatment"])
    Y_old = float(result["current_outcome"])
    Y_new = float(result["achieved_outcome"])

    T_delta = _round_delta(T_new - T_old)
    Y_delta = _round_delta(Y_new - Y_old)

    T_change = _change_word_en(T_new, T_old)
    Y_change = _change_word_en(Y_new, Y_old)

    tpl = random.choice(templates)
    sentence = tpl.format(
        T=treatment_name,
        T_old=T_old,
        T_new=T_new,
        T_change_word=T_change,
        T_delta=T_delta,
        Y=outcome_name,
        Y_old=Y_old,
        Y_new=Y_new,
        Y_change_word=Y_change,
        Y_delta=Y_delta,
        unit=f" {unit}" if unit else ""  # if unit="", omit the space
    )

    # Small grammar polish for "stay the same to ..."
    sentence = sentence.replace("stay the same to", "stay the same at")
    # And for cases with zero delta: "increase by 0" -> "stay the same"
    if T_delta == 0:
        sentence = sentence.replace("increase by 0", "stay the same").replace("decrease by 0", "stay the same")
    if Y_delta == 0:
        sentence = sentence.replace("by 0", "with no change")

    return sentence

def generate_simple_counterfactual_sentence(
    treatment_new: float,
    outcome_new: float,
    treatment_name: str,
    outcome_name: str,
    unit: str = "points",
    seed: Optional[int] = None,
    templates: Optional[List[str]] = None
) -> str:
    """
    Generate a counterfactual sentence without old values.
    """
    if templates is None:
        templates = COUNTERFACTUAL_TEMPLATES_SIMPLE
    if seed is not None:
        random.seed(seed)

    tpl = random.choice(templates)
    return tpl.format(
        B=treatment_name,
        B_new=_round2(treatment_new),
        C=outcome_name,
        C_new=_round2(outcome_new),
        unit=f" {unit}" if unit else ""
    )

def render_teacher_feedback_batch(
    pairs: List[Dict[str, Union[str, float]]],
    unit: str = "points",
    seed: Optional[int] = None,
    templates: Optional[List[str]] = None
) -> List[str]:
    """
    Batch version. Each item requires:
      {
        "treatment_name": str,
        "outcome_name": str,
        "current_treatment": float,
        "required_treatment": float,
        "current_outcome": float,
        "achieved_outcome": float
      }
    """
    out = []
    for i, r in enumerate(pairs):
        s = render_teacher_feedback(
            treatment_name=str(r["treatment_name"]),
            outcome_name=str(r["outcome_name"]),
            result={
                "current_treatment": float(r["current_treatment"]),
                "required_treatment": float(r["required_treatment"]),
                "current_outcome": float(r["current_outcome"]),
                "achieved_outcome": float(r["achieved_outcome"]),
            },
            unit=unit,
            seed=(None if seed is None else seed + i),  # different pick per row
            templates=templates
        )
        out.append(s)
    return out

def fit_simple_treatment_outcome_model(full_data, treatment_name, outcome_name):
    full_data = full_data.copy()
    full_data.fillna(full_data.median(), inplace=True)

    print(full_data.shape)

    g = nx.DiGraph()
    g.add_edge(treatment_name, outcome_name)
    causal_model = gcm.InvertibleStructuralCausalModel(g)

    for node in causal_model.graph.nodes:
        if node not in full_data.keys():
            continue
        
        parents = list(causal_model.graph.predecessors(node))
        if len(parents) == 0:
            causal_model.set_causal_mechanism(node, gcm.ScipyDistribution())
        else:
            if full_data[node].dtype == "float":
                causal_model.set_causal_mechanism(node, gcm.AdditiveNoiseModel(prediction_model=SklearnRegressionModel(RandomForestRegressor())))
            else:
                causal_model.set_causal_mechanism(node, gcm.AdditiveNoiseModel(prediction_model=SklearnRegressionModel(LogisticRegression(max_iter=1000))))

    gcm.fit(causal_model, full_data)
    return causal_model

def counterfactual_outcome(model, observed_data, treatment_name, outcome_name, treatment_value):
    """给定 treatment 值，返回在 observed_data 条件下的 counterfactual outcome（标量）"""
    cf = gcm.counterfactual_samples(
        model,
        interventions={treatment_name: (lambda x: treatment_value)},
        observed_data=observed_data
    )

    return float(cf[outcome_name].mean())

def eval_grid_batch(model, observed_data, treatment_name, outcome_name, grid):
    # 把单行 observed_data 复制 len(grid) 次（多行也可，注意 repeat 逻辑）
    obs = observed_data.iloc[:1].copy()
    obs = obs.loc[obs.index.repeat(len(grid))].reset_index(drop=True)

    # 预生成每行对应的 t 序列（长度 = len(obs)）
    t_values = pd.Series(grid, index=obs.index, dtype=float)

    # 干预函数：返回与 s 同长度的 t_values
    def intervention_fn(s):
        return t_values

    cf = gcm.counterfactual_samples(
        model,
        interventions={treatment_name: intervention_fn},
        observed_data=obs
    )
    # 对应到每个 grid 的 outcome 值
    y = cf[outcome_name].to_numpy()
    vals = np.abs(y - target)  # target 在外层准备好
    return vals

def parallel_vals_with_threads(f, grid, max_workers=None):
    if max_workers is None:
        max_workers = min(32, os.cpu_count() or 1)
    vals = np.empty(len(grid), dtype=float)
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(lambda i, t: (i, abs(f(t))), i, t): i
                   for i, t in enumerate(grid)}
        for fut in as_completed(futures):
            i, val = fut.result()
            vals[i] = val
    return vals

def find_treatment_for_target(model, observed_data, treatment_name, outcome_name, target_outcome, delta, ratio=1, search_bounds=None, max_iter=100, tol=1e-6, fallback_grid=100):
    current_t = float(observed_data[treatment_name].iloc[0])
    current_y = counterfactual_outcome(model, observed_data, treatment_name, outcome_name, current_t)

    if target_outcome is not None:
        target = float(target_outcome)
    elif ratio is not None:
        target = current_y * float(ratio)
    elif delta is not None:
        target = current_y + float(delta)
    else:
        raise ValueError("target_outcome, ration, or delta should be provided!")
    
    def f(t):
        return counterfactual_outcome(model, observed_data, treatment_name, outcome_name, t) - target

    if search_bounds is None:
        t_series = observed_data[treatment_name]
        lo = float(np.nanquantile(t_series, 0.05)) if len(t_series) > 1 else current_t - 5.0
        hi = float(np.nanquantile(t_series, 0.95)) if len(t_series) > 1 else current_t + 5.0
        if lo == hi:
            lo, hi = current_t - 5.0, current_t + 5.0
        fl, fh = f(lo), f(hi)
        expand = 0
        while np.sign(fl) == np.sign(fh) and expand < 8:
            width = (hi - lo)
            lo -= width if width > 0 else 1.0
            hi += width if width > 0 else 1.0
            fl, fh = f(lo), f(hi)
            expand += 1
        search_bounds = (lo, hi)
    else:
        lo, hi = search_bounds
        fl, fh = f(lo), f(hi)
    
    if abs(fl) <= tol:
        return lo
    if abs(fh) <= tol:
        return hi
    
    if np.sign(fl) != np.sign(fh):
        # 二分法
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            # print("mid:", mid)
            fm = f(mid)
            if abs(fm) <= tol:
                return mid
            if np.sign(fl) == np.sign(fm):
                lo, fl = mid, fm
            else:
                hi, fh = mid, fm
        # 达到迭代上限，返回更接近的一端
        return lo if abs(fl) < abs(fh) else hi
    else:
        # 在区间内做网格搜索，取最接近目标的 t
        grid = np.linspace(lo, hi,fallback_grid)
        vals = parallel_vals_with_threads(f, grid)
        return float(grid[int(np.argmin(vals))])

def inverse_parametric_ctf(full_data, variable_names, causal_matrix, observed_data, treatment_name, outcome_name, target_outcome):

    model = fit_simple_treatment_outcome_model(full_data, treatment_name, outcome_name)
    observed_value = float(observed_data[treatment_name].iloc[0])
    current_y = counterfactual_outcome(model, observed_data, treatment_name, outcome_name, observed_value)

    required_t = find_treatment_for_target(
        model, observed_data, treatment_name, outcome_name,
        target_outcome=target_outcome, delta=None, ratio=None,
        search_bounds=(0, observed_value+50)
        # search_bounds=None
    )

    achieved_y = counterfactual_outcome(model, observed_data, treatment_name, outcome_name, required_t)

    return {
        "current_treatment": round(observed_value, 2),
        "current_outcome": round(current_y, 2),
        "required_treatment": round(required_t, 2),
        "achieved_outcome": round(achieved_y,2),
        "treatment_name": treatment_name,
        "outcome_name": outcome_name
    }

def build_causal_graph(causal_matrix, variable_names, skip_nodes=None, enforce_dag=True):
    import networkx as nx
    G = nx.DiGraph()
    skip_nodes = set(skip_nodes or [])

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

def all_counter_facutal(full_data, variable_names, causal_matrix, observed_data, treatment_name, outcome_name, target_outcome):
    skip = ["L1", "L2", "L3"]
    G = build_causal_graph(causal_matrix, variable_names, skip_nodes=skip, enforce_dag=True)

    parents, children = direct_parents_children(G, outcome_name, skip_nodes=skip)
    print("Direct parents of", outcome_name, ":", parents)
    parsent_result_list = []
    for par in parents:
        par_result = inverse_parametric_ctf(full_data, variable_names, causal_matrix, observed_data, par, outcome_name, target_outcome)
        parsent_result_list.append(par_result)
        # print(par, "-->", outcome_name)
        # print(par_result)
    
    for line in render_teacher_feedback_batch(parsent_result_list, unit="points", seed=7):
        print(line)

    print("Direct children of", outcome_name, ":", children)
    child_result_list = []
    for chi in children:
        # print(chi)
        chi_result = parametric_ctf2(full_data, variable_names, causal_matrix, observed_data, treatment_name=outcome_name, treatment_value=target_outcome, outcome_name=chi)
        child_result_list.append({"observed_value": chi_result[0], "counterfactual_value": chi_result[1], "treatment_name": outcome_name, "outcome_name": chi})
        # print(outcome_name, "-->", chi)
        # print("observed_value", chi_result[0], "counterfactual_value", chi_result[1])

    for child_result in child_result_list:
        sentence = generate_simple_counterfactual_sentence(treatment_new=child_result["observed_value"], outcome_new=child_result["counterfactual_value"],
                                                treatment_name=child_result["treatment_name"], outcome_name=child_result["outcome_name"], unit="points")
        print(sentence)

def parametric_ctf2(full_data, variable_names, causal_matrix, observed_data, treatment_name, treatment_value, outcome_name):

    full_data.fillna(full_data.median(), inplace=True)

    causal_graph = nx.DiGraph()
    causal_graph.add_edge(treatment_name, outcome_name)
    causal_model = gcm.InvertibleStructuralCausalModel(causal_graph)

    # flexible function form
    # full_data = full_data.loc[:, list({treatment_name, outcome_name})]
    # gcm.auto.assign_causal_mechanisms(causal_model, full_data)
    # gcm.fit(causal_model, full_data)

    for node in causal_model.graph.nodes:
        if node not in full_data.keys():
            continue
        
        parents = list(causal_model.graph.predecessors(node))
        if len(parents) == 0:
            causal_model.set_causal_mechanism(node, gcm.ScipyDistribution())
        else:
            if full_data[node].dtype == "float":
                causal_model.set_causal_mechanism(node, gcm.AdditiveNoiseModel(prediction_model=SklearnRegressionModel(RandomForestRegressor())))
            else:
                causal_model.set_causal_mechanism(node, gcm.AdditiveNoiseModel(prediction_model=SklearnRegressionModel(LogisticRegression(max_iter=1000))))

    gcm.fit(causal_model, full_data)

    observed_value = observed_data[treatment_name]
    # Create an empty DataFrame to store the counterfactual results
    counterfactual_value = pd.DataFrame(columns=variable_names)
    counterfactual = gcm.counterfactual_samples(
            causal_model,
            interventions={treatment_name: lambda x: treatment_value},
            observed_data=observed_data
        )
    
    counterfactual_value[outcome_name] = counterfactual[outcome_name]

    counterfactual_value.fillna(treatment_value, inplace=True)

    return observed_value.values[0], counterfactual[outcome_name].values[0]

def parametric_ctf(full_data, variable_names, causal_matrix, observed_data, treatment_name, treatment_value):
    """
    Based on the input causal graph (represented as a binary matrix), variable name list, treatment variable name,
    and outcome variable name, output the counterfactual results for all variables.
    """
    full_data.fillna(full_data.median(), inplace=True)
    
    # Construct the causal graph
    causal_graph = nx.DiGraph()
    for i, row in enumerate(causal_matrix):
        for j, val in enumerate(row):
            if val == 1:
                if variable_names[i] in ["L1", "L2", "L3"] or variable_names[j] in ["L1", "L2", "L3"]:
                    # continue
                    pass
                else:
                    causal_graph.add_edge(variable_names[i], variable_names[j])
                if not nx.is_directed_acyclic_graph(causal_graph):
                    causal_graph.remove_edge(variable_names[i], variable_names[j])

    print(treatment_name in variable_names)

    # Create the causal model
    

    causal_model = gcm.InvertibleStructuralCausalModel(causal_graph)
    # print(nx.is_directed_acyclic_graph(causal_model.graph))
    # exit()
    # gcm.auto.assign_causal_mechanisms(causal_model, full_data)
    # gcm.fit(causal_model, full_data)
    for node in causal_model.graph.nodes:
        if node not in full_data.keys():
            continue
        
        parents = list(causal_model.graph.predecessors(node))
        if len(parents) == 0:
            causal_model.set_causal_mechanism(node, gcm.ScipyDistribution())
        else:
            if full_data[node].dtype == "float":
                # 用线性回归代替默认机制（最快）
                # causal_model.set_causal_mechanism(node, gcm.AdditiveNoiseModel(prediction_model=SklearnRegressionModel(LinearRegression())))
                # 或者用随机森林（较快且支持非线性）
                gcm.set_causal_mechanism(causal_model, node, gcm.AdditiveNoiseModel(RandomForestRegressor()))
            else:
                causal_model.set_causal_mechanism(node, gcm.AdditiveNoiseModel(prediction_model=SklearnRegressionModel(LogisticRegression(max_iter=1000))))
    
    print(full_data.keys())

    gcm.fit(causal_model, full_data)

    # Retrieve the current value of the treatment variable in the observed data
    observed_value = observed_data[treatment_name]
    # Create an empty DataFrame to store the counterfactual results
    counterfactual_value = pd.DataFrame(columns=variable_names)

    # Perform counterfactual estimation for each variable
    for var in variable_names:
        if var == treatment_name:
            continue  # Skip the treatment variable
        # Perform counterfactual prediction
        counterfactual = gcm.counterfactual_samples(
            causal_model,
            interventions={treatment_name: lambda x: treatment_value},
            observed_data=observed_data
        )
        counterfactual_value[var] = counterfactual[var]

    counterfactual_value.fillna(treatment_value, inplace=True)

    return observed_value, counterfactual_value

def prepare_causal_matrix(dot_path):
    """
    直接从DOT文件内容解析出0-1邻接矩阵
    
    参数:
        dot_path (PosixPath/str): DOT文件路径
        
    返回:
        numpy.ndarray: 邻接矩阵(1表示有边，0表示无边)
        list: 节点名称列表(保持矩阵顺序)
    """
    # 读取DOT文件内容
    with open(dot_path, 'r') as f:
        content = f.read()
    
    # 提取所有节点(更健壮的方式)
    nodes = []
    lines = [line.strip() for line in content.split('\n') if line.strip()]
    
    # 首先收集所有可能的节点(出现在任何边的两端)
    node_set = set()
    
    # 查找所有边
    for line in lines:
        if '->' in line:
            parts = line.split('->')
            u = parts[0].strip()
            v_part = parts[1].split('[')[0].strip() if '[' in parts[1] else parts[1].strip()
            node_set.add(u)
            node_set.add(v_part)
    
    # 然后收集显式声明的节点(带有颜色属性的)
    for line in lines:
        if ('[color = blue];' in line or '[color = red];' in line) and '->' not in line:
            node = line.split(' [')[0].strip()
            node_set.add(node)
    
    nodes = sorted(list(node_set))
    n = len(nodes)
    adj_matrix = np.zeros((n, n), dtype=int)
    node_index = {node: i for i, node in enumerate(nodes)}
    
    # 提取有向边
    for line in lines:
        if '->' in line:
            parts = line.split('->')
            u = parts[0].strip()
            v_part = parts[1].split('[')[0].strip() if '[' in parts[1] else parts[1].strip()
            
            if u in node_index and v_part in node_index:
                adj_matrix[node_index[u], node_index[v_part]] = 1
    
    return adj_matrix, nodes

# ==============================
# Utilities
# ==============================
def _add_error(errors_list, label, exc_or_msg=None, **details):
    """
    Append a formatted error entry to a list of errors.

    This utility function standardizes how error messages are collected 
    and stored. Each error is formatted as:
        "label: message [details]"

    Parameters
    ----------
    errors_list : list of str
        A mutable list that accumulates error messages. The function will 
        append a new string to this list.
    label : str
        A short identifier for the source or category of the error 
        (e.g., function name, module name, or context tag).
    exc_or_msg : Exception or str, optional
        Either:
          - an Exception instance, in which case its class name and message 
            are formatted (e.g., "ValueError: invalid literal"),
          - a plain string message, or
          - None (default), if no base message is provided.
    **details : dict, optional
        Arbitrary keyword arguments describing extra error context 
        (e.g., {"file": "config.yaml", "line": 42}). These will be 
        stringified and appended to the message.

    Behavior
    --------
    - If `exc_or_msg` is an Exception, formats it as 
      "<ExceptionClass>: <exception message>".
    - If `exc_or_msg` is a string, uses it directly as the message.
    - If `exc_or_msg` is None or unrecognized, starts with an empty message.
    - If `details` are provided, they are stringified and appended to the 
      message, separated by a space.
    - The final formatted string is:
          "{label}: {message}"
      and is appended to `errors_list`.

    Examples
    --------
    >>> errors = []
    >>> try:
    ...     int("abc")
    ... except ValueError as e:
    ...     _add_error(errors, "parse-int", e, file="data.csv", line=12)
    >>> errors
    ['parse-int: ValueError: invalid literal for int() with base 10: \'abc\' {\'file\': \'data.csv\', \'line\': 12}']
    """
    if isinstance(exc_or_msg, Exception):
        msg = f"{exc_or_msg.__class__.__name__}: {exc_or_msg}"
    elif isinstance(exc_or_msg, str):
        msg = exc_or_msg
    else:
        msg = ""
    if details:
        msg = (msg + " " if msg else "") + str(details)
    errors_list.append(f"{label}: {msg}".strip())


def parse_targets_arg(arg: str) -> Dict[str, Dict[str, float]]:
    """
    Purpose: Parse --targets like "Academics:A=85,Math=90; SEWellbeing: Att=7; Health: H1=45".
    Input: arg string or None.
    Output: dict {category: {node: value}}.

    Example:
        >>> arg = "Academics:A=85,Math=90; SEWellbeing: Att=7; Health: H1=45"
        >>> parse_targets_arg(arg)
        {
            "Academics": {"A": 85.0, "Math": 90.0},
            "SEWellbeing": {"Att": 7.0},
            "Health": {"H1": 45.0}
        }
    """
    out: Dict[str, Dict[str, float]] = {}
    if not arg:
        return out
    # 先按分号 ; 把整串拆成若干“组”，每组代表一个类别及其条目
    groups = [g.strip() for g in arg.split(";") if g.strip()]
    for grp in groups:
        if ":" not in grp:
            raise ValueError(f"Invalid targets group: '{grp}' (missing ':')")
        cat, plist = grp.split(":", 1)
        out.setdefault(cat.strip(), {})
        for piece in [x.strip() for x in plist.split(",") if x.strip()]:
            if "=" not in piece:
                raise ValueError(f"Invalid target '{piece}'. Use 'Node=Value'.")
            node, val = piece.split("=", 1)
            out[cat.strip()][node.strip()] = float(val.strip())
    return out


def enforce_max(selected: Dict[str, Dict[str, float]], limit: int = 3) -> Tuple[Dict[str, Dict[str, float]], List[str]]:
    """
    Purpose: Enforce global max selected features.
    Output: possibly trimmed dict + warnings.

    Example:
        >>> selected = {
        ...     "Academics": {"A": 85.0, "B": 90.0},
        ...     "Health": {"H1": 45.0, "H2": 50.0},
        ...     "SEWellbeing": {"Att": 7.0}
        ... }
        >>> enforce_max(selected, limit=3)
        (
            {
                "Academics": {"A": 85.0, "B": 90.0},
                "Health": {"H1": 45.0}
            },
            ["Selected features exceed 3. Dropped: Health:H2, SEWellbeing:Att."]
        )
    """
    flat = [(c, n, v) for c, d in selected.items() for n, v in d.items()]
    warns = []
    if len(flat) <= limit:
        return selected, warns
    keep = set((c, n) for c, n, _ in flat[:limit])
    trimmed: Dict[str, Dict[str, float]] = {}
    for c, d in selected.items():
        for n, v in d.items():
            if (c, n) in keep:
                trimmed.setdefault(c, {})[n] = v
    dropped = [f"{c}:{n}" for c, n, _ in flat[limit:]]
    warns.append(f"Selected features exceed {limit}. Dropped: {', '.join(dropped)}.")
    return trimmed, warns


def build_catalog(
    latest_grade: str,
    df_student: pd.DataFrame,
    node_names: List[str],
    feature_summary_path: Path,
    colmap_path: Path,
    out_label: Dict[str, str],
) -> Tuple[Dict[str, Any], Dict[str, List[str]], Dict[str, str], Dict[str, Tuple[float, float]]]:
    """
    Purpose: Build static catalog (current values, allowable ranges).
    Input: student's 1-row df, node_names, feature summary, column mappings.
    Output:
      catalog[DisplayCat] -> [{node, subject, current, SetMin, SetMax}, ...]
      AVAILABLE_NODES_BY_CAT[InternalCat] -> [node]
      node2subject[node] -> subject
      node2range[node] -> (SetMin, SetMax)

    Example:
        >>> latest_grade = "G5"
        >>> df_student = pd.DataFrame([{
        ...     "Math_Score": 85,
        ...     "Science_Score": 90,
        ...     "BMI": 18.5
        ... }])
        >>> node_names = ["Math_Score", "Science_Score", "BMI"]
        >>> feature_summary_path = Path("feature_summary.csv")
        >>> colmap_path = Path("column_mappings.csv")
        >>> out_label = {
        ...     "Academics": "Academics",
        ...     "Health": "Health"
        ... }
        >>> build_catalog(latest_grade, df_student, node_names, feature_summary_path, colmap_path, out_label)
        (
            {
                "Academics": [
                    {"node": "Math_Score", "subject": "Math", "current": 85.0, "SetMin": 0.0, "SetMax": 100.0},
                    {"node": "Science_Score", "subject": "Science", "current": 90.0, "SetMin": 0.0, "SetMax": 100.0}
                ],
                "Health": [
                    {"node": "BMI", "subject": "Health", "current": 18.5, "SetMin": 10.0, "SetMax": 30.0}
                ]
            },  # catalog
            {
                "Academics": ["Math_Score", "Science_Score"],
                "Health": ["BMI"]
            },  # AVAILABLE_NODES_BY_CAT
            {
                "Math_Score": "Math",
                "Science_Score": "Science",
                "BMI": "Health"
            },  # node2subject
            {
                "Math_Score": (0.0, 100.0),
                "Science_Score": (0.0, 100.0),
                "BMI": (10.0, 30.0)
            }  # node2range
        )

    Explanation of return values:
      - catalog:     展示类别 -> 列表，每个元素是节点及其信息（学科、当前值、允许范围）。
      - AVAILABLE_NODES_BY_CAT: 内部类别 -> 节点列表。
      - node2subject: 节点 -> 所属学科。
      - node2range:   节点 -> (最小值, 最大值)。
    """
    DISPLAY2INTERNAL = {v: k for k, v in out_label.items()}

    # Subjects per category (display names in file)
    category_subjects = {}
    for disp_cat in out_label.values():
        subs = get_available_subjects(latest_grade, disp_cat, summary_path=str(feature_summary_path))
        category_subjects[DISPLAY2INTERNAL[disp_cat]] = subs

    # Column mappings
    colmap = pd.read_csv(colmap_path, dtype=str)
    if not {"Subject", "Feature_in_Dot"}.issubset(colmap.columns):
        raise ValueError("column_mappings.csv must contain: Subject, Feature_in_Dot")
    has_range = {"SetMin", "SetMax"}.issubset(set(colmap.columns))
    cols = ["Subject", "Feature_in_Dot"] + (["SetMin", "SetMax"] if has_range else [])
    colmap = colmap[cols].dropna(subset=["Subject", "Feature_in_Dot"])

    # Valid nodes (in both node_names and df)
    existing_cols = set(df_student.columns.astype(str))
    valid_nodes = {n for n in node_names if n in existing_cols}

    # Subject -> nodes
    subject2nodes = defaultdict(list)
    for subj, g in colmap.groupby("Subject"):
        for c in g["Feature_in_Dot"].astype(str):
            if c in valid_nodes:
                subject2nodes[subj].append(c)

    # Subject -> internal category
    subject_to_category = {}
    for cat, subs in category_subjects.items():
        for s in (subs or []):
            subject_to_category[s] = cat

    # Available nodes by category, node2subject
    AVAILABLE_NODES_BY_CAT: Dict[str, List[str]] = {c: [] for c in out_label.keys()}
    node2subject: Dict[str, str] = {}
    for subj, nodes in subject2nodes.items():
        cat = subject_to_category.get(subj)
        if not cat:
            continue
        for n in nodes:
            AVAILABLE_NODES_BY_CAT[cat].append(n)
            node2subject[n] = subj
    for cat in AVAILABLE_NODES_BY_CAT:
        AVAILABLE_NODES_BY_CAT[cat] = sorted(set(AVAILABLE_NODES_BY_CAT[cat]))

    # Range map
    rmap = {}
    if has_range:
        for _, row in colmap.iterrows():
            k = str(row["Feature_in_Dot"])
            SetMin = float(row["SetMin"]) if "SetMin" in row and pd.notna(row["SetMin"]) else None
            SetMax = float(row["SetMax"]) if "SetMax" in row and pd.notna(row["SetMax"]) else None
            rmap[k] = (SetMin, SetMax)
            
    node2range: Dict[str, Tuple[float, float]] = {}
    catalog: Dict[str, Any] = {out_label[k]: [] for k in AVAILABLE_NODES_BY_CAT.keys()}
    for icat, nodes in AVAILABLE_NODES_BY_CAT.items():
        disp = out_label[icat]
        for n in nodes:
            cur = round(float(df_student[n].values[0]), 1) if n in df_student.columns else None
            rng = rmap.get(n, (None, None))
            node2range[n] = rng
            catalog[disp].append({
                "node": n,
                "subject": node2subject.get(n, "Unknown Subject"),
                "current": cur,
                "SetMin": rng[0],
                "SetMax": rng[1],
            })
    return catalog, AVAILABLE_NODES_BY_CAT, node2subject, node2range


def get_ancestors(causal_matrix, node_names: List[str], node: str) -> List[str]:
    """返回指定 node 的所有祖先节点（包含直接父节点和更高层的祖先）。"""
    idx = {name: pos for pos, name in enumerate(node_names)}
    if node not in idx:
        return []
    target_col = idx[node]

    ancestors = []
    seen = set()
    queue = deque()

    # 先把直接父节点加入队列
    for parent_idx, parent_name in enumerate(node_names):
        try:
            if causal_matrix[parent_idx, target_col] != 0:
                queue.append(parent_name)
                seen.add(parent_name)
        except Exception:
            continue

    # BFS/DFS 均可，下面以 BFS 为例
    while queue:
        current = queue.popleft()
        ancestors.append(current)

        current_col = idx.get(current)
        if current_col is None:
            continue

        for parent_idx, parent_name in enumerate(node_names):
            if parent_name in seen:
                continue
            try:
                if causal_matrix[parent_idx, current_col] != 0:
                    queue.append(parent_name)
                    seen.add(parent_name)
            except Exception:
                continue

    return ancestors


def get_neighbors(causal_matrix, node_names: List[str], mode: str, node: str) -> List[str]:
    """
    Purpose: Get direct children or parents by adjacency.
    Convention: matrix[i,j]!=0 denotes i -> j.
    """
    idx = {n: i for i, n in enumerate(node_names)}
    if node not in idx:
        return []
    i = idx[node]
    out = []
    if mode == "children":
        for j, name in enumerate(node_names):
            try:
                if causal_matrix[i, j] != 0:
                    out.append(name)
            except Exception:
                pass
    else:  # parents
        for p, name in enumerate(node_names):
            try:
                if causal_matrix[p, i] != 0:
                    out.append(name)
            except Exception:
                pass
    return out


def clip_int_to_range(val: int, rng: Tuple[float, float]) -> int:
    """
    Purpose: Clip integer into [SetMin, SetMax] if given.
    """
    lo, hi = rng
    if lo is not None:
        val = max(val, int(lo))
    if hi is not None:
        val = min(val, int(hi))
    return int(val)