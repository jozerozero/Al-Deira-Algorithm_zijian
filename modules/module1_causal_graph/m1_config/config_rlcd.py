#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: config_rlcd.py
@time: 06/22/2025 23:02
@desc: 
"""
import re
from pathlib import Path
from typing import Union


def convert_dot_files(src: Union[str, Path]) -> str:
    """
    Convert a “B-style” Graphviz DOT (with numeric node IDs) into the compact
    “A-style” format.

    - Only nodes whose label is wrapped in double quotes are kept.
    - Edges that reference a filtered-out node are ignored.
    - Undirected edges are detected when both arrowhead and arrowtail are
      explicitly set to “none”.

    Parameters
    ----------
    src : str | Path
        • Path to a DOT file, or  
        • A raw DOT string containing at least one newline.

    Returns
    -------
    str
        The converted A-style DOT text.
    """
    # ------------------------------------------------------------------
    # 1. load source DOT
    # ------------------------------------------------------------------
    if isinstance(src, Path) or (isinstance(src, str) and "\n" not in src):
        dot_raw = Path(src).read_text(encoding="utf-8")
    else:
        dot_raw = src

    # ------------------------------------------------------------------
    # 2. build id → name map (label must be in double quotes)
    # ------------------------------------------------------------------
    id2name = dict(re.findall(r'\b(\d+)\s*\[label="([^"]+)"', dot_raw))

    # ------------------------------------------------------------------
    # 3. classify edges
    # ------------------------------------------------------------------
    undirected, directed = set(), set()
    edge_pat = re.compile(r'(\d+)\s*->\s*(\d+)\s*\[([^]]+)]')

    for src_id, dst_id, attr in edge_pat.findall(dot_raw):
        # skip edges whose endpoints were not kept
        if src_id not in id2name or dst_id not in id2name:
            continue

        attr_dict = dict(
            kv.split("=", 1) for kv in attr.split(",") if "=" in kv
        )
        ah = attr_dict.get("arrowhead", "normal").lower()
        at = attr_dict.get("arrowtail", "normal").lower()

        if ah == "none" and at == "none":
            undirected.add(tuple(sorted((src_id, dst_id))))
        else:
            directed.add((src_id, dst_id))

    # ------------------------------------------------------------------
    # 4. assemble A-style DOT
    # ------------------------------------------------------------------
    out = ["digraph {"]

    # nodes (blue)
    for name in sorted(id2name.values()):
        out.append(f"{name} [color = blue];")

    # undirected subgraph
    out.append("\nsubgraph Undirected {")
    out.append("edge [dir=none, color=black]")
    for s, t in sorted(undirected, key=lambda e: (id2name[e[0]], id2name[e[1]])):
        out.append(f"{id2name[s]} -> {id2name[t]}")
    out.append("}")

    # directed subgraph
    out.append("\nsubgraph Directed {")
    out.append("edge [color=black]")
    for s, t in sorted(directed, key=lambda e: (id2name[e[0]], id2name[e[1]])):
        out.append(f"{id2name[s]} -> {id2name[t]}")
    out.append("}")

    out.append("}")

    return "\n".join(out)


def update_init_method_paths(dataset, init_methods):
    for method in init_methods:
        if method["name"] == "init_fges":
            penalty = method.get("fges_init_penalty")
            if penalty is not None:
                method["dot_path"] = f"./modules/module1_causal_graph/result/{dataset}/fges_result/rank_prior/bic_{penalty}.dot"
                method["png_path"] = f"./modules/module1_causal_graph/result/{dataset}/fges_result/rank_prior/bic_{penalty}.png"
                method["save_folder"] = f"init_fges_{penalty}"

        elif method["name"] in ["init_pc", "init_fci", "init_mvpc", "init_mvfci"]:
            alpha = method.get("pc_init_alpha")
            if alpha is not None:
                alpha_str = f"{alpha:.3f}"
                kind = method["name"].split('_')[1]
                method["dot_path"] = f"./modules/module1_causal_graph/result/{dataset}/{kind}_result/rank_prior/fisherz_{alpha_str}.dot"
                method["png_path"] = f"./modules/module1_causal_graph/result/{dataset}/{kind}_result/rank_prior/fisherz_{alpha_str}.png"
                method["save_folder"] = f"{method['name']}_fisherz_{alpha_str}"

        elif method["name"] == "init_mvges":
            penalty = method.get("mvges_init_penalty")
            if penalty is not None:
                method["dot_path"] = f"./modules/module1_causal_graph/result/{dataset}/mvges_result/init_{penalty}/mvges_bic{penalty}_new.dot"
                method["png_path"] = f"./modules/module1_causal_graph/result/{dataset}/mvges_result/init_{penalty}/mvges_bic{penalty}.png"
                method["save_folder"] = f"init_mvges_{penalty}"

        elif method["name"] == "init_supergraph":
            penalty = method.get("mvges_init_penalty")
            if penalty is not None:
                method["dot_path"] = f"./modules/module1_causal_graph/result/{dataset}/supergraph_result/init_{penalty}/mvges_bic{penalty}_new.dot"
                method["png_path"] = f"./modules/module1_causal_graph/result/{dataset}/supergraph_result/init_{penalty}/mvges_bic{penalty}.png"
                method["save_folder"] = f"init_supergraph_{penalty}"

         
def create_init_methods(dataset, enabled_methods, pc_init_alpha=None, fges_init_penalty=None, mvges_init_penalty=None):
    methods = []
    for name in enabled_methods:
        if name in ["init_pc", "init_fci"]:
            method = {
                "name": name,
                "method": "preload",
                "pc_init_alpha": pc_init_alpha or 0.001,
                "ind_test": "fisherz",
            }
        elif name == "init_fges":
            method = {
                "name": name,
                "method": "preload",
                "fges_init_penalty": fges_init_penalty or 2,
            }
        elif name == "init_mvges":
            method = {
                "name": name,
                "method": "preload",
                "mvges_init_penalty": mvges_init_penalty or 2.0,
            }
        elif name == "init_supergraph":
            method = {
                "name": name,
                "method": "preload",
                "mvges_init_penalty": mvges_init_penalty or 2.0,
            }
        elif name in ["init_mvpc", "init_mvfci"]:
            method = {
                "name": name,
                "method": "preload",
                "pc_init_alpha": pc_init_alpha or 0.001,
                "ind_test": "mv_fisherz",
            }
        else:
            raise ValueError(f"Unsupported method: {name}")
        methods.append(method)

    update_init_method_paths(dataset, methods)
    return methods