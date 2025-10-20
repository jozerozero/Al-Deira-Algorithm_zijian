import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
import networkx as nx
from dowhy import gcm
from dowhy.gcm.ml import SklearnRegressionModel

rng = np.random.default_rng(0)

def generate_nonlinear_anm(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    E = rng.normal(loc=0.0, scale=1.0, size=n)
    D = rng.normal(loc=0.0, scale=1.0, size=n)
    eps_A = rng.normal(0, 0.2, n)
    eps_B = rng.normal(0, 0.2, n)
    eps_C = rng.normal(0, 0.2, n)

    A = np.sin(E) + 0.5*(E**2) + eps_A
    B = expit(D) + eps_B
    C = np.tanh(1.5*A - 0.7*B) + 0.3*A*B + eps_C
    return pd.DataFrame({'E':E, 'D':D, 'A':A, 'B':B, 'C':C})


# --- 核心：统一的“建模 + 拟合”函数 ---
def _make_scm(full_data: pd.DataFrame, edges):
    data = full_data.copy()
    data = data.infer_objects(copy=False)
    data = data.fillna(data.median(numeric_only=True))

    g = nx.DiGraph()
    g.add_nodes_from(data.columns.tolist())
    g.add_edges_from(edges)

    scm = gcm.InvertibleStructuralCausalModel(g)
    for node in scm.graph.nodes:
        parents = list(scm.graph.predecessors(node))
        if len(parents) == 0:
            scm.set_causal_mechanism(node, gcm.ScipyDistribution())
        else:
            scm.set_causal_mechanism(
                node,
                gcm.AdditiveNoiseModel(
                    prediction_model=SklearnRegressionModel(RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1))
                )
            )
    gcm.fit(scm, data)
    return scm


def fit_models(full_data: pd.DataFrame, global_edges, local_edges, local_vars=None):
    """
    一次性返回 global / local 两个模型。
    - global_edges: 全局图的边（含上游结点）
    - local_edges : 局部子图的边（仅父节点到 C 的子图）
    - local_vars  : 局部子图使用的变量列（默认从 local_edges 推出）
    """
    # 全局模型直接用全量数据
    global_model = _make_scm(full_data, global_edges)

    # 局部模型：只取需要的变量
    if local_vars is None:
        local_nodes = set()
        for u, v in local_edges:
            local_nodes.add(u); local_nodes.add(v)
        local_vars = sorted(list(local_nodes))
    local_data = full_data[local_vars]
    local_model = _make_scm(local_data, local_edges)

    return {'global': global_model, 'local': local_model}


# 计算反事实：自动按模型节点裁剪观测数据
def cf_C(model, obs_row: pd.Series, do_dict, num_samples=200):
    # 把常量值转换为常量函数
    interventions = {k: (lambda c: (lambda _: c))(v) for k, v in do_dict.items()}

    # 仅保留模型节点对应的观测列
    model_nodes = list(model.graph.nodes)
    obs_df = obs_row.reindex(index=model_nodes).to_frame().T

    cf_df = gcm.counterfactual_samples(
        model,
        interventions=interventions,
        observed_data=obs_df,
        # num_samples=num_samples
    )
    # Handle the case where 'C' is not included in the local model (can return other nodes if needed)
    if 'C' not in cf_df.columns:
        raise ValueError("The current model does not contain the target variable 'C'. Please check whether the local/global graph includes C.")
    return cf_df['C'].mean(), cf_df['C'].std()



# ----------------- 示例运行 -----------------
if __name__ == "__main__":
    # 1) 造数据（非线性加性噪声）
    data = generate_nonlinear_anm(n=8000, seed=7)

    # 2) 定义两种图
    GLOBAL_EDGES = [('E','A'), ('D','B'), ('A','C'), ('B','C')]
    LOCAL_EDGES  = [('A','C'), ('B','C')]     # 仅父节点子图

    # 3) 一次性拟合全局 + 局部模型
    models = fit_models(data, GLOBAL_EDGES, LOCAL_EDGES)   # <- 关键改造点
    global_model = models['global']
    local_model  = models['local']

    # 4) 抽一个观测样本
    obs = data.sample(1, random_state=42).iloc[0]
    print("观测值（个体）:", {k: round(v, 4) for k, v in obs.to_dict().items()})

    # 场景A：对上游结点干预（仅全局图有意义）
    do_E = {'E': obs['E'] + 1.5}
    do_D = {'D': obs['D'] - 1.0}
    c_mean_glob_E, c_std_glob_E = cf_C(global_model, obs, do_E)
    c_mean_glob_D, c_std_glob_D = cf_C(global_model, obs, do_D)

    # 场景B：对直接父节点干预（两种图都可算）
    do_A = {'A': obs['A'] + 0.8}
    do_B = {'B': obs['B'] - 0.5}

    c_mean_glob_A, c_std_glob_A = cf_C(global_model, obs, do_A)
    c_mean_glob_B, c_std_glob_B = cf_C(global_model, obs, do_B)

    # 注意：给局部模型做反事实时，cf_C 会自动裁剪到 ['A','B','C'] 列
    c_mean_loc_A,  c_std_loc_A  = cf_C(local_model,  obs, do_A)
    c_mean_loc_B,  c_std_loc_B  = cf_C(local_model,  obs, do_B)

    print("\n=== Counterfactual of upstream interventions (E/D) on C (global graph) ===")
    print(f"do(E={do_E['E']:.2f}) -> C: mean={c_mean_glob_E:.4f} ± {c_std_glob_E:.4f}")
    print(f"do(D={do_D['D']:.2f}) -> C: mean={c_mean_glob_D:.4f} ± {c_std_glob_D:.4f}")

    print("\n=== Counterfactual of direct parent interventions (A/B) on C (global vs local) ===")
    print(f"[Global] do(A={do_A['A']:.1f}) -> C: mean={c_mean_glob_A:.1f}")
    print(f"[Local] do(A={do_A['A']:.1f}) -> C: mean={c_mean_loc_A:.1f}")
    print(f"[Global] do(B={do_B['B']:.1f}) -> C: mean={c_mean_glob_B:.1f}")
    print(f"[Local] do(B={do_B['B']:.1f}) -> C: mean={c_mean_loc_B:.1f}")

