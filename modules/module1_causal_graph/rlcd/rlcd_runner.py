import os, re
import time
import random
from itertools import product
import networkx as nx
import numpy as np
import pandas as pd
import os, time, random, json
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from typing import Optional, Callable
from causallearn.utils.GraphUtils import GraphUtils
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from causallearn.graph.GraphClass import Node
from causallearn.utils.PCUtils.BackgroundKnowledgeOrientUtils import orient_by_background_knowledge
from modules.module1_causal_graph.rlcd.StructureLearning.RLCD.RLCD_alg import RLCD
from modules.module1_causal_graph.rlcd.ParameterLearning.linear_parameter_identification import parameter_by_trek, parameter_standard
from modules.module1_causal_graph.rlcd.utils.Chi2RankTest import Chi2RankTest
from modules.module1_causal_graph.rlcd.utils.GraphDrawer import printGraph, writeGraph
from modules.module1_causal_graph.m1_utils.GraphDrawer import AdjToGraph
from modules.module1_causal_graph.rlcd.utils.MAG_tools import MAG
from modules.module1_causal_graph.m1_utils.utils_rlcd import (
    add_color_to_graph,
    add_edge_coefficients_to_graph,
    create_pydot_graph,
    read_dotfile,
)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import jpype
jar_path = os.path.abspath("rlcd/pytetrad/tetrad-current.jar")
if not jpype.isJVMStarted():
    jpype.startJVM(classpath=[jar_path])


def run_structure(df, feature_to_color, alpha=0.01, stage1_method='pc',
                  stage1_CI_alpha=0.01, stage1_preload_result_dot_path=None,
                  save_png_path="./example.png"):
    """Run RLCD structure learning and save .dot/.png outputs."""
    if feature_to_color is None: feature_to_color = {}
    vars_list = list(df.columns)
    var_to_id = {var: i for i, var in enumerate(vars_list)}

    input_parameters = {
        "ranktest_method": Chi2RankTest(df.to_numpy(), 1000 / df.shape[0]),
        "alpha_dict": {0: alpha, 1: alpha, 2: alpha, 3: alpha},
        "stage1_method": stage1_method,
        "stage1_CI_alpha": stage1_CI_alpha,
    }

    if stage1_preload_result_dot_path is not None:
        edgesdict, _ = read_dotfile(stage1_preload_result_dot_path)
        adjmat = np.zeros((len(vars_list), len(vars_list)))
        for xfrom, xto in edgesdict["directed"]:
            assert xfrom in vars_list and xto in vars_list
            adjmat[var_to_id[xfrom], var_to_id[xto]] = -1
            adjmat[var_to_id[xto], var_to_id[xfrom]] = 1
        for xfrom, xto in edgesdict["undirected"]:
            assert xfrom in vars_list and xto in vars_list
            adjmat[var_to_id[xfrom], var_to_id[xto]] = -1
            adjmat[var_to_id[xto], var_to_id[xfrom]] = -1
        input_parameters["stage1_preload_adj"] = adjmat
        input_parameters["stage1_method"] = "preload"

    result_dotgraph, result_stage1_dotgraph = RLCD(True, list(df.columns), df, input_parameters)

    os.makedirs(os.path.dirname(save_png_path), exist_ok=True)
    save_dot_path = save_png_path.replace('.png', '.dot')
    result_pydot_graph = writeGraph(result_dotgraph, save_dot_path)
    add_color_to_graph(result_pydot_graph, feature_to_color)
    printGraph(result_pydot_graph, save_png_path)
    return save_dot_path


def _is_latent(name: str) -> bool:
    return name.startswith("L") and name[1:].isdigit()  # 只把 L1/L2/L10… 视为潜变量


def run_parameters(df, rlcd_dot_path, feature_to_color,
                   method='standard',
                   lr_to_search=None,
                   epochs_each_lr=100,
                   restart_num_each_lr=25,
                   max_sample_dag_num=1,
                   save_png_path="./example.png",
                   orient_as_pag_by_fci=True
                   ):
    t0 = time.time()
    # standardzation on df
    df = df.astype(float)
    mu = df.mean()
    std = df.std(ddof=0).replace(0, 1.0)
    df[:] = (df - mu) / std
    
    if feature_to_color is None: feature_to_color = {}
    edgesdict, pydot_graph = read_dotfile(rlcd_dot_path)
    all_nodes_in_dot = {node.get_name().strip('"') for node in pydot_graph.get_nodes()}
    assert set(df.columns) <= all_nodes_in_dot

    print(f'before cycles removing: #directed edges: {len(edgesdict["directed"])}, #undirected edges: {len(edgesdict["undirected"])}')
    nxG = nx.DiGraph()
    nxG.add_edges_from(list(edgesdict["directed"])) # on the subgraph with directed edges
    di_edges_to_delete = set()
    for cycles in nx.simple_cycles(nxG):
        print(f'cycle: {cycles}')
        for i in range(len(cycles)):
            u, v = cycles[i], cycles[(i + 1) % len(cycles)]
            if not _is_latent(u) and not _is_latent(v):
                # we dont want to touch latent variables
                di_edges_to_delete.add((u, v))
                print(f'  removed edge: {u}->{v}')
                break
    nxG.remove_edges_from(di_edges_to_delete)
    assert nx.is_directed_acyclic_graph(nxG)
    edgesdict["directed"] = list(nxG.edges)
    print(f'after cycles removing: #directed edges: {len(edgesdict["directed"])}, #undirected edges: {len(edgesdict["undirected"])}')

    # since the current partial DAG may not be a CPDAG, we cant simply use other CPDAG_to_DAG enumerations.
    # so we brutally enumerate all possible edge orientations, and record them as long as they are acyclic.
    # note that we didnt check vstructures, i.e., there may be additional vstrucs created. for now we ignore them.
    ALL_UNDI_EDGES = list(edgesdict["undirected"])
    if len(ALL_UNDI_EDGES) <= 8:
        DAG_ORIENTED_CONFIGS_TO_SEARCH = list(product([0, 1], repeat=len(ALL_UNDI_EDGES)))
    else:
        # random generate binary tuples length of len(ALL_UNDI_EDGES) in total 256
        DAG_ORIENTED_CONFIGS_TO_SEARCH = list(set(map(tuple, [random.choices([0, 1], k=len(ALL_UNDI_EDGES)) for _ in range(256)])))
    random.shuffle(DAG_ORIENTED_CONFIGS_TO_SEARCH)


    counter = 0
    for config in DAG_ORIENTED_CONFIGS_TO_SEARCH:
        if counter >= max_sample_dag_num: break

        oriented_edges = [(u, v) if c == 0 else (v, u) for c, (u, v) in zip(config, ALL_UNDI_EDGES)]
        nxG = nx.DiGraph()
        nxG.add_nodes_from(all_nodes_in_dot)
        dag_edges = list(edgesdict["directed"]) + oriented_edges
        nxG.add_edges_from(dag_edges)
        if not nx.is_directed_acyclic_graph(nxG): continue

        print(f'  setting params for [{counter}]. #directed edges: {len(dag_edges)}, #nodes: {len(all_nodes_in_dot)}')
        var_name_ls = list(all_nodes_in_dot)
        var_name_to_id = {var_name: i for i, var_name in enumerate(var_name_ls)}
        F_bin = np.zeros((len(var_name_ls), len(var_name_ls)))
        for nfrom, nto in dag_edges: F_bin[var_name_to_id[nfrom], var_name_to_id[nto]] = 1

        current_best_F, current_minimum_nll = None, np.inf
        current_best_lr, current_best_repeat_id = None, None
        whole_loss_logs = {}
        for lr in lr_to_search:
            for restart_id in range(restart_num_each_lr):
                # try:
                if method == 'trek':
                    F, nll, loss_log = parameter_by_trek(df, F_bin, var_name_ls, lr=lr, epochs=epochs_each_lr)
                    F_revised = F
                else:
                    assert method == 'standard'
                    F, nll, loss_log, F_revised = parameter_standard(df, F_bin, var_name_ls, lr=lr, epochs=epochs_each_lr)

                whole_loss_logs[(lr, restart_id)] = loss_log
                if nll < current_minimum_nll:
                    current_best_F, current_minimum_nll, current_best_F_revised = F, nll, F_revised
                    current_best_lr, current_best_repeat_id = lr, restart_id
                # except Exception as e:
                #     print(f'  failed to converge: {e}')
        if current_best_F is None: continue
        print(f"Finished T2 in {time.time() - t0:.2f} seconds")
        
        if orient_as_pag_by_fci:
            mag = MAG(nxG, observed_nodes=all_nodes_in_dot, latent_nodes=[], selected_nodes=[], use_skeleton_refinement=False)
            print(f"Finished T3 in {time.time() - t0:.2f} seconds")
            final_edges = mag.get_PAG_edges()
            
            from modules.module1_causal_graph.rlcd.utils.MAG_tools import DASH, AROW, get_PAG_from_skeleton_and_sepsets, from_PAG_to_earlier_format
            force_directed_edges = {}
            for emark, elist in final_edges.items():
                if emark == '->': continue # dont touch those already -> edges
                for n1, n2 in elist:
                    is_n1_latent = _is_latent(n1)
                    is_n2_latent = _is_latent(n2)
                    if is_n1_latent and (not is_n2_latent): # force edges from latent to observed
                        force_directed_edges[(n1, n2)] = (DASH, AROW)
                        force_directed_edges[(n2, n1)] = (AROW, DASH)
                    if is_n2_latent and (not is_n1_latent):
                        force_directed_edges[(n2, n1)] = (DASH, AROW)
                        force_directed_edges[(n1, n2)] = (AROW, DASH)
            final_edges = from_PAG_to_earlier_format(
            get_PAG_from_skeleton_and_sepsets(
                mag.observed_nodes,
                mag.skeleton_edges_in_mag,
                mag.Sepset_cache,
                background_knowledge_edges=force_directed_edges,
            )[0]
        )
        else:
            final_edges = {'->': dag_edges}

        print(f"Finished T4 in {time.time() - t0:.2f} seconds")
        
        # save and plot the parames AFTER standardization of the data
        graph = create_pydot_graph(var_name_ls, final_edges)
        add_color_to_graph(graph, feature_to_color)
        add_edge_coefficients_to_graph(graph, F_bin, current_best_F, var_name_ls)

        save_this_path = save_png_path.replace('.png', f'_{counter}.png') if max_sample_dag_num > 1 else save_png_path
        printGraph(graph, save_this_path)
        directed_edge_and_weight = [(nfrom, nto, current_best_F[var_name_to_id[nfrom], var_name_to_id[nto]]) for nfrom, nto in dag_edges]
        pd.DataFrame(directed_edge_and_weight, columns=['from', 'to', 'weight']).to_csv(save_this_path.replace('.png', '.csv'), index=False)
        pad_edges_json_path = save_this_path.replace('.png', f'_pagedges.json')
        with open(pad_edges_json_path, 'w', encoding="utf-8") as fout:
            json.dump({k: list(v) for k, v in final_edges.items()}, fout, ensure_ascii=False, indent=2)

        # loss_json_path = save_this_path.replace('.png', f'_losslog.json')
        # with open(loss_json_path, 'w') as fout:
        #     json.dump({f'{lr}_{rid}': log for (lr, rid), log in whole_loss_logs.items()}, fout)

        # save and plot the parames BEFORE standardization of the data
        graph_revised = create_pydot_graph(var_name_ls, final_edges)
        add_color_to_graph(graph_revised, feature_to_color)
        add_edge_coefficients_to_graph(graph_revised, F_bin, current_best_F_revised, var_name_ls)

        save_this_path_revised = save_png_path.replace('.png', '_revised.png') 
        printGraph(graph_revised, save_this_path_revised)
        directed_edge_and_weight_revised = [(nfrom, nto, current_best_F_revised[var_name_to_id[nfrom], var_name_to_id[nto]]) for nfrom, nto in dag_edges]
        pd.DataFrame(directed_edge_and_weight_revised, columns=['from', 'to', 'weight']).to_csv(save_this_path_revised.replace('.png', '.csv'), index=False)
        pad_edges_json_path_revised = save_this_path_revised.replace('.png', f'_pagedges.json')
        with open(pad_edges_json_path_revised, 'w', encoding="utf-8") as fout:
            json.dump({k: list(v) for k, v in final_edges.items()}, fout, ensure_ascii=False, indent=2)

        # # Plot all loss logs
        # fig, ax = plt.subplots()
        # color_map = get_cmap("tab10")
        # color_dict = {lr: color_map(i % 10) for i, lr in enumerate(lr_to_search)}

        # print(f"Best lr: {current_best_lr}, Best repeat id: {current_best_repeat_id}, Best NLL: {current_minimum_nll}")
        # all_logs_min = min([min(log) for log in whole_loss_logs.values()])

        # for (lr, rid), log in whole_loss_logs.items():
        #     filtered_log = [ll for ll in log if ll < 10.]
        #     alpha = 1.0 if (lr == current_best_lr and rid == current_best_repeat_id) else 0.2
        #     linewidth = 2 if alpha == 1.0 else 1
        #     label = None
        #     if (lr == current_best_lr and rid == current_best_repeat_id) or (lr != current_best_lr and rid == 0):
        #         label = f'lr={lr}'
        #     ax.plot(np.array(log) - all_logs_min + 1, color=color_dict[lr], alpha=alpha, linewidth=linewidth, label=label)
        #     # use this intercept to escape from negative loss values and so cannot be printed on log y scale
        # ax.set_title(f"Loss logs")
        # ax.set_xlabel("Epoch")
        # ax.set_ylabel(f"Loss (NLL) - ({all_logs_min - 1:.2e})")
        # ax.legend()
        # ax.set_yscale('log')
        # loss_plot_path = save_this_path.replace('.png', f'_losslog.png')
        # plt.savefig(loss_plot_path, bbox_inches='tight', dpi=300)
        # plt.close('all')
        # plt.clf()
        # plt.cla()

        counter += 1


# =================================
# Add background knowledge via Tiers ONLY
# =================================


# ---------- Year/Term 风格（第一段） ----------
_TERM_PAT_YT  = re.compile(r".*_(\d{4})_TERM([1-3])$", flags=re.IGNORECASE)
_YEAR_PAT_YT  = re.compile(r".*_(\d{4})$",            flags=re.IGNORECASE)
_GRADE_PAT_YT = re.compile(r"(?i)(?<![A-Za-z0-9])Y(?:R)?(\d{1,2})(?![A-Za-z0-9])")
_SEASON_RANK  = {'AUTUMN':1,'AUT':1,'JAN':2,'SPRING':2,'SPR':2,'MAR':2,'MAY':3,'SUMMER':3,'SUM':3}

def _temporal_rank_year_term(name: str) -> Optional[int]:
    s = str(name).strip().upper()
    m = _TERM_PAT_YT.match(s)
    if m:  # ..._2324_Term1
        year = int(m.group(1)); term = int(m.group(2))
        return year * 10 + term
    m = _YEAR_PAT_YT.match(s)
    if m:  # ..._2324
        return int(m.group(1)) * 10
    m = _GRADE_PAT_YT.search(s)  # Y5/Yr3
    if m:
        base = int(m.group(1))
        season_rank = next((v for k, v in _SEASON_RANK.items() if k in s), 0)
        return base * 10 + season_rank
    m = re.search(r"(?:20\d{2}|\d{4})", s)  # 裸年份 + 季节
    if m:
        base = int(m.group(0))
        season_rank = next((v for k, v in _SEASON_RANK.items() if k in s), 0)
        return base * 10 + season_rank
    return None

# ---------- Grade/Term 风格（第二段） ----------
_GRADE_TERM_TAIL = re.compile(r".*_(KG[12]|G(\d{1,2}))(?:_T([1-3]))?$", flags=re.IGNORECASE)
_GRADE_TAIL      = re.compile(r".*_(KG[12]|G(\d{1,2}))$", flags=re.IGNORECASE)
_GRADE_ANY       = re.compile(r"(?:^|_)(KG[12]|G(\d{1,2}))(?:_|$)", flags=re.IGNORECASE)

def _grade_token_to_index(tok: str) -> int:
    t = tok.strip().upper()
    if t.startswith("KG"):
        n = int(t[2:]);  return 0 if n == 1 else 1
    if t.startswith("G"):
        n = int(t[1:]);  return 1 + n  # G1->2 ... G12->13
    return 0

def _temporal_rank_grade_term(name: str) -> Optional[int]:
    s = str(name).strip().upper()
    m = _GRADE_TERM_TAIL.match(s)
    if m:  # ..._G10_T2 / ..._KG1_T3
        base = _grade_token_to_index(m.group(1))
        term = int(m.group(3)) if m.group(3) is not None else 0
        return base * 10 + term
    m = _GRADE_TAIL.match(s)  # ..._G3 / ..._KG1
    if m:
        return _grade_token_to_index(m.group(1)) * 10
    m = _GRADE_ANY.search(s)  # 任意位置的年级 token
    if m:
        return _grade_token_to_index(m.group(1)) * 10
    return None

# ---------- 自动选择 ranker ----------
def _pick_ranker(var_names, rank_mode: str) -> Optional[Callable[[str], Optional[int]]]:
    mode = (rank_mode or "auto").lower()
    if mode in ("year-term","year","yt"):   return _temporal_rank_year_term
    if mode in ("grade-term","grade","gt"): return _temporal_rank_grade_term

    # auto：优先看是否有 KG/G；否则看是否有学年/Term/年份
    names_up = [str(n).upper() for n in var_names]
    if any(_GRADE_ANY.search(n) for n in names_up):
        return _temporal_rank_grade_term
    if any(_TERM_PAT_YT.match(n) or _YEAR_PAT_YT.match(n) or re.search(r"(?:20\d{2}|\d{4})", n) for n in names_up):
        return _temporal_rank_year_term
    return None  # 看不出时间线索，则仅应用 Gender 无入边


def build_temporal_bk(
    nodes,
    var_names,
    rank_mode: str = "auto",
    gender_keys = ("GENDER",),   # 命中这些关键词的变量：设为最早且禁止入边
) -> "BackgroundKnowledge":
    """
    统一的 tier-only BK：
      - 解析名字得到时间先后 -> 作为 tier；BK 将禁止 高 tier → 低 tier。
      - 命中 gender_keys 的变量视为最早（并显式禁止任何入边）。
      - 同层（同 tier）不作额外限制（遵循 BK 的 tier 语义）。
    """
    bk = BackgroundKnowledge()

    # 1) 规范/对齐 Node（必要时创建缺失 Node：与原两段保持一致）
    name2node = {}
    if nodes is None: nodes = []
    for n in nodes:
        if isinstance(n, Node):
            name2node[n.get_name()] = n
        else:
            nm = str(n)
            if nm not in name2node:
                name2node[nm] = Node(nm)

    ordered_nodes, ordered_names = [], []
    for name in var_names:
        nm = str(name)
        node = name2node.get(nm)
        if node is None:
            node = Node(nm)
            name2node[nm] = node
        ordered_nodes.append(node)
        ordered_names.append(nm)

    # 2) 选择 ranker 并计算 raw rank（None 视为 0）
    ranker = _pick_ranker(ordered_names, rank_mode)
    raw_rank = {}
    for nm in ordered_names:
        r = ranker(nm) if ranker else None
        raw_rank[nm] = int(r) if r is not None else 0

    # 3) 将性别（或指定关键词）放到最早
    current_min = min(raw_rank.values()) if raw_rank else 0
    for nm in ordered_names:
        up = nm.strip().upper()
        if any(k in up for k in map(str.upper, gender_keys)):
            raw_rank[nm] = current_min - 1

    # 4) 平移到非负，并注册 tier
    min_rank = min(raw_rank.values()) if raw_rank else 0
    shift = -min_rank if min_rank < 0 else 0
    tiers = {nm: int(raw_rank[nm] + shift) for nm in ordered_names}
    for node, nm in zip(ordered_nodes, ordered_names):
        bk.add_node_to_tier(node, tiers[nm])

    # 5) 显式禁止指向“性别”类变量（双保险）
    gender_nodes = [name2node[nm] for nm in ordered_names
                    if any(k in nm.upper() for k in map(str.upper, gender_keys))]
    for g in gender_nodes:
        for other in ordered_nodes:
            if other is not g:
                bk.add_forbidden_by_node(other, g)

    return bk


def generate_initial_graph(df, features_to_use, init_cfg, feature_to_color, background_knowledge=False):
    """Generate and save initial graph for (MV)PC, FCI, or FGES."""
    # Skip graph generation if output files already exist
    if os.path.exists(init_cfg["dot_path"]) and os.path.exists(init_cfg["png_path"]):
        print(f"Initial graph already exists at {init_cfg['dot_path']}, skipping...")
        return

    data_wo_linear = df[features_to_use].astype(float)
    label = data_wo_linear.columns.values
    color_dict = feature_to_color
    os.makedirs(os.path.dirname(init_cfg["dot_path"]), exist_ok=True)

    if init_cfg["name"] == "init_pc":
        from causallearn.search.ConstraintBased.PC import pc
        var_names = data_wo_linear.columns.tolist()
        if background_knowledge:
            cg_tmp = pc(data_wo_linear.to_numpy(), alpha=0.001, indep_test=init_cfg["ind_test"], node_names=var_names)
            nodes = cg_tmp.G.get_nodes()
            bk = build_temporal_bk(nodes, var_names)
            print('Finish background knowledge collection')
        else:
            bk = None
        cg = pc(data_wo_linear.to_numpy(), alpha=init_cfg["pc_init_alpha"], indep_test=init_cfg["ind_test"], background_knowledge=bk, node_names=var_names)
        pyd = GraphUtils.to_pydot(cg.G, labels=label)
        dotGraph = AdjToGraph(cg.G.graph, label)

    elif init_cfg["name"] == "init_mvpc":
        from causallearn.search.ConstraintBased.PC import pc
        var_names = data_wo_linear.columns.tolist()
        if background_knowledge:
            cg_tmp = pc(data_wo_linear.to_numpy(), alpha=0.001, indep_test=init_cfg["ind_test"], node_names=var_names)
            nodes = cg_tmp.G.get_nodes()
            bk = build_temporal_bk(nodes, var_names)
            print('Finish background knowledge collection')
        else:
            bk = None
        cg = pc(data_wo_linear.to_numpy(), alpha=init_cfg["pc_init_alpha"], indep_test=init_cfg["ind_test"], background_knowledge=bk, node_names=var_names)
        pyd = GraphUtils.to_pydot(cg.G, labels=label)
        dotGraph = AdjToGraph(cg.G.graph, label)

    elif init_cfg["name"] == "init_fci":
        from causallearn.search.ConstraintBased.FCI import fci
        var_names = data_wo_linear.columns.tolist()
        if background_knowledge:
            cg_tmp, _ = fci(data_wo_linear.to_numpy(), alpha=0.001, indep_test=init_cfg["ind_test"], node_names=var_names)
            nodes = cg_tmp.get_nodes()
            bk = build_temporal_bk(nodes, var_names)
            print('Finish background knowledge collection')
        else:
            bk = None
        cg, _ = fci(data_wo_linear.to_numpy(), alpha=init_cfg["pc_init_alpha"], indep_test=init_cfg["ind_test"], background_knowledge=bk, node_names=var_names)
        pyd = GraphUtils.to_pydot(cg, labels=label)
        dotGraph = AdjToGraph(cg.graph, label)

    elif init_cfg["name"] == "init_mvfci":
        from causallearn.search.ConstraintBased.FCI import fci
        var_names = data_wo_linear.columns.tolist()
        if background_knowledge:
            cg_tmp, _ = fci(data_wo_linear.to_numpy(), alpha=0.001, indep_test=init_cfg["ind_test"], node_names=var_names)
            nodes = cg_tmp.get_nodes()
            bk = build_temporal_bk(nodes, var_names)
            print('Finish background knowledge collection')
        else:
            bk = None
        cg, _ = fci(data_wo_linear.to_numpy(), alpha=init_cfg["pc_init_alpha"], indep_test=init_cfg["ind_test"], background_knowledge=bk, node_names=var_names)
        pyd = GraphUtils.to_pydot(cg, labels=label)
        dotGraph = AdjToGraph(cg.graph, label)

    elif init_cfg["name"] == "init_fges":
        import jpype.imports
        from module1_causal_graph.m1_utils.utils_fges import extract_graph_edges, extract_graph_nodes, generate_adjacency_matrix_ordered
        from causallearn.graph.GeneralGraph import GeneralGraph
        from causallearn.graph.GraphNode import GraphNode
        import module1_causal_graph.rlcd.pytetrad.TetradSearch as search
        tetrad_search = search.TetradSearch(data_wo_linear)
        tetrad_search.set_verbose(False)
        tetrad_search.use_sem_bic(penalty_discount=init_cfg["fges_init_penalty"])
        tetrad_search.run_fges()

        causal_learn_output = str(tetrad_search.get_causal_learn())
        edges = extract_graph_edges(causal_learn_output)
        nodes = extract_graph_nodes(causal_learn_output)
        adj_matrix = generate_adjacency_matrix_ordered(edges, nodes)

        graph_nodes = [GraphNode(name) for name in nodes]
        G = GeneralGraph(graph_nodes)
        for i in range(len(nodes)):
            for j in range(len(nodes)):
                if adj_matrix[i, j] == -1 and adj_matrix[j, i] == 1:
                    G.graph[i, j] = -1
                    G.graph[j, i] = 1
                elif adj_matrix[i, j] == 1 and adj_matrix[j, i] == 1:
                    G.graph[i, j] = -1
                    G.graph[j, i] = -1
        cg = G
        pyd = GraphUtils.to_pydot(cg, labels=label)
        dotGraph = AdjToGraph(cg.graph, label)

    else:
        raise ValueError(f"Unsupported method: {init_cfg['name']}")

    # Styling & saving
    pyd.set_rankdir("LR")
    pyd.set_dpi(600)
    pyd.set_splines("polyline")
    for node in pyd.get_nodes():
        real_label = node.get_attributes().get("label", "").strip('"')
        if real_label in color_dict:
            node.set_fillcolor(color_dict[real_label])
            node.set_style("filled")
        node.set_fontsize("14")
        node.set_width("1.2")
        node.set_height("0.6")
        node.set_penwidth(2)
        node.set_margin("0.1,0.1")
        node.set_fontcolor("black")
        node.set_color("black")
    for edge in pyd.get_edges():
        edge.set_penwidth(1.5)

    pyd.write(init_cfg["dot_path"], format="raw")
    pyd.write_png(init_cfg["png_path"])
    dotGraph.toDot(init_cfg["dot_path"])


def run_experiment(df, dataset, feature_to_color, rlcd_alpha, init_method, init_config, latest_grade,
                   background_knowledge=None, output_dir=None):
    """Run structure and parameter learning with specified initialization method."""
    from pathlib import Path
    # fallback to old dir if no output_dir provided
    if output_dir is None:
        output_dir = Path(f"./modules/module1_causal_graph/result/{dataset}/rlcd_results")
    else:
        output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    suffix = f"alpha_{rlcd_alpha:.3f}.png"
    method_folder = init_config.get("save_folder") or init_config.get("name") or (
        init_method.__name__ if hasattr(init_method, "__name__") else str(init_method)
    )

    if dataset == 'kbza':
        structure_path = output_dir / f"{latest_grade}_structure_rlcd_{method_folder}_{suffix}"
        parameter_path = output_dir / f"{latest_grade}_parameters_rlcd_{method_folder}_{suffix}"
    elif dataset == 'cusp':
        structure_path = output_dir / f"structure_rlcd_{method_folder}_{suffix}"
        parameter_path = output_dir / f"parameters_rlcd_{method_folder}_{suffix}"

    structure_path = str(structure_path)
    parameter_path = str(parameter_path)

    # Skip if structure result already exists
    if os.path.exists(structure_path):
        print(f"Structure already exists at {structure_path}, skipping structure learning...")
        rlcd_dot_path = structure_path.replace(".png", ".dot")  # 直接推导出 dot 文件路径
    else:
        # Run structure learning
        rlcd_dot_path = run_structure(
            df,
            feature_to_color,
            alpha=rlcd_alpha,
            stage1_method=init_method,
            stage1_preload_result_dot_path=init_config.get("dot_path"),
            save_png_path=structure_path,
        )

    print(f"rlcd_dot_path generated: {rlcd_dot_path}")
    print(">>> Please open this file and manually adjust edge directions if needed.")
    input(">>> Press Enter after finishing manual edits...")

    # Run parameter learning
    run_parameters(
        df, rlcd_dot_path,
        feature_to_color,
        lr_to_search=[0.001, 0.005],
        epochs_each_lr=300,
        restart_num_each_lr=25,
        max_sample_dag_num=1,
        save_png_path=parameter_path,
        orient_as_pag_by_fci=False,
    )