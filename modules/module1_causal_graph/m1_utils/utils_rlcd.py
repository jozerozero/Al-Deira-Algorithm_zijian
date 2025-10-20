#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: utils_rlcd.py
@time: 06/19/2025 17:58
@desc: 
"""
import os, io, re
import itertools
import numpy as np
import pandas as pd
import torch
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.colors as mcolors
from matplotlib import colormaps
import pydot
from causallearn.graph.Edge import Edge
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.NodeType import NodeType
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)


def to_my_pydot(G, edges=None, labels=None, colors=None, title="", dpi=500):
    '''
    Convert a graph object to a DOT object, with nodes colored based on their labels.

    Parameters
    ----------
    G : Graph
        A graph object of causal-learn
    edges : list, optional
        Edges list of graph G
    labels_all : dict, optional
        Dictionary where keys are categories and values are lists of node labels
    colors : dict, optional
        Dictionary mapping categories to colors
    title : str, optional
        The name of the graph
    dpi : float, optional
        The dots per inch of dot object
    Returns
    -------
    pydot_g : pydot.Dot
        A dot object ready for rendering
    '''
    nodes = G.get_nodes()
    if labels is not None:
        assert len(labels) == len(nodes)

    pydot_g = pydot.Dot(title, graph_type="digraph", fontsize=18)
    pydot_g.obj_dict["attributes"]["dpi"] = dpi
    nodes = G.get_nodes()
    for i, node in enumerate(nodes):
        node_name = labels[i] if labels is not None else node.get_name()
        pydot_g.add_node(pydot.Node(i, label=node.get_name()))
        if node.get_node_type() == NodeType.LATENT:
            pydot_g.add_node(pydot.Node(i, label=node_name, style="filled", fillcolor=colors[node_name], shape='square'))
        else:
            pydot_g.add_node(pydot.Node(i, label=node_name, style="filled", fillcolor=colors[node_name]))

    def get_g_arrow_type(endpoint):
        if endpoint == Endpoint.TAIL:
            return 'none'
        elif endpoint == Endpoint.ARROW:
            return 'normal'
        elif endpoint == Endpoint.CIRCLE:
            return 'odot'
        else:
            raise NotImplementedError()

    if edges is None:
        edges = G.get_graph_edges()

    for edge in edges:
        node1 = edge.get_node1()
        node2 = edge.get_node2()
        node1_id = nodes.index(node1)
        node2_id = nodes.index(node2)
        dot_edge = pydot.Edge(node1_id, node2_id, dir='both', arrowtail=get_g_arrow_type(edge.get_endpoint1()),
                              arrowhead=get_g_arrow_type(edge.get_endpoint2()))

        if Edge.Property.dd in edge.properties:
            dot_edge.obj_dict["attributes"]["color"] = "green3"
        if Edge.Property.nl in edge.properties:
            dot_edge.obj_dict["attributes"]["penwidth"] = 2.0

        pydot_g.add_edge(dot_edge)

    return pydot_g

def to_pydot_color(general_graph, labels, label_to_color_dict, path):
    pyd = to_my_pydot(general_graph, labels=labels, colors=label_to_color_dict)
    tmp_png = pyd.create_png(f="png")
    fp = io.BytesIO(tmp_png)
    img = mpimg.imread(fp, format='png')
    plt.rcParams["figure.figsize"] = [20, 12]
    plt.rcParams["figure.autolayout"] = True
    plt.axis('off')
    plt.imshow(img)
    plt.savefig(path+'_color.png')
    plt.show()

def add_color_to_graph(graph, node_color_dict):
    for node in graph.get_nodes():
        node_name = node.get_name().strip('"')
        node_color = node_color_dict.get(node_name, "white")
        node.set_style("filled")
        node.set_fillcolor(node_color)

def add_edge_coefficients_to_graph(graph, F_bin, F, var_name_ls):

    skeleton_to_weight = {}  # since there may be undirected or circle-circle edges, we simply use the skeleton.
    for i in range(F.shape[0]):
        for j in range(F.shape[1]):
            if i!=j:
                if F_bin[i,j]==1:
                    Node_i = var_name_ls[i]
                    Node_j = var_name_ls[j]
                    Node_smallter, Node_larger = sorted([Node_i, Node_j])
                    skeleton_to_weight[(Node_smallter, Node_larger)] = F[i,j]

    def get_penwidth(weight):
        if abs(weight)>0.8:
            return 5
        elif abs(weight)>0.6:
            return 4
        elif abs(weight)>0.4:
            return 3
        elif abs(weight)>0.2:
            return 2
        elif abs(weight)>0.1:
            return 1
        else:
            return 0.3

    def round(x):
        if abs(x)>0.1:
            return np.around(x,2)
        elif abs(x)>0.01:
            return np.around(x,3)
        elif abs(x)>0.001:
            return np.around(x,4)
        elif abs(x)>0.0001:
            return np.around(x,5)
        else:
            return np.around(x,6)

    for edge in graph.get_edges():
        source = edge.get_source()
        target = edge.get_destination()
        weight = skeleton_to_weight[tuple(sorted([source, target]))]
        weight_print = round(weight)
        penwidth = get_penwidth(weight)
        edge.set_label(str(weight_print))
        edge.set_penwidth(penwidth)

def create_pydot_graph(nodelist, edgedict_in_pag_format):
    dotG = pydot.Dot(graph_type='digraph')
    for node_name in nodelist:
        params = {'shape': 'square', 'color': 'red', 'fontcolor': 'red'} if re.match(r"^L\d+$", node_name) else {}
        dotG.add_node(pydot.Node(node_name, **params))
    for x, y in edgedict_in_pag_format.get('->', []):
        dotG.add_edge(pydot.Edge(x, y, arrowtail='none', arrowhead='normal'))
    for x, y in edgedict_in_pag_format.get('<->', []):
        dotG.add_edge(pydot.Edge(x, y, dir='both', )) if x < y else None
    for x, y in edgedict_in_pag_format.get('--', []):
        dotG.add_edge(pydot.Edge(x, y, dir='none', )) if x < y else None
    for x, y in edgedict_in_pag_format.get('⚬--', []): dotG.add_edge(
        pydot.Edge(x, y, arrowtail='odot', arrowhead='none', dir='both', ))
    for x, y in edgedict_in_pag_format.get('⚬->', []): dotG.add_edge(
        pydot.Edge(x, y, arrowtail='odot', arrowhead='normal', dir='both', ))
    for x, y in edgedict_in_pag_format.get('⚬-⚬', []): dotG.add_edge(
        pydot.Edge(x, y, arrowtail='odot', arrowhead='odot', dir='both', )) if x < y else None
    return dotG

def read_dotfile(dotpath):
    undirected_edges = []
    directed_edges = []

    with open(dotpath, "r") as file:
        lines = file.readlines()

    inside_undirected = False
    inside_directed = False

    for line in lines:
        line = line.strip()

        # Detect when we are inside subgraphs
        if line.startswith("subgraph Undirected"):
            inside_undirected = True
            inside_directed = False
            continue
        elif line.startswith("subgraph Directed"):
            inside_directed = True
            inside_undirected = False
            continue
        elif line.startswith("}"):  # End of a subgraph
            inside_undirected = False
            inside_directed = False
            continue

        # Parse edges
        if inside_undirected and "->" in line:
            nodes = line.replace("->", "").replace("[dir=none, color=black]", "").strip().split()
            if len(nodes) == 2:
                undirected_edges.append((nodes[0], nodes[1]))

        if inside_directed and "->" in line:
            nodes = line.replace("->", "").replace("[color=black]", "").strip().split()
            if len(nodes) == 2:
                directed_edges.append((nodes[0], nodes[1]))
    return {"undirected": undirected_edges, "directed": directed_edges}, pydot.graph_from_dot_file(dotpath)[0]

def detect_singular_pairs(data: np.ndarray, var_names=None, max_cond_size=1):
    """
    Detect variable combinations whose test-wise-deleted data leads to a singular correlation matrix.

    Parameters:
    - data: numpy array, shape (n_samples, n_vars)
    - var_names: list of str, optional, names of variables (for readable output)
    - max_cond_size: int, maximal size of conditional set to test

    Returns:
    - list of tuples (X, Y, condition_set) that cause singular matrix
    """
    n_var = data.shape[1]
    problematic = []
    const_cols = np.array([np.nanstd(data[:, i]) < 1e-8 for i in range(n_var)])

    def name(idx):
        return var_names[idx] if var_names else str(idx)

    for X in range(n_var):
        for Y in range(X + 1, n_var):
            if const_cols[X] or const_cols[Y]:
                continue

            # 构造条件集合
            candidates = [i for i in range(n_var) if i not in (X, Y) and not const_cols[i]]
            cond_sets = itertools.chain.from_iterable(
                itertools.combinations(candidates, k) for k in range(max_cond_size + 1)
            )

            for cond in cond_sets:
                vars_involved = [X, Y] + list(cond)
                sub_data = data[:, vars_involved]

                # Test-wise deletion
                mask = ~np.isnan(sub_data).any(axis=1)
                cleaned = sub_data[mask]
                if cleaned.shape[0] <= len(cond) + 3:
                    continue  # not enough samples

                corr = np.corrcoef(cleaned, rowvar=False)
                rank = np.linalg.matrix_rank(corr, tol=1e-5)
                if rank < corr.shape[0]:
                    problematic.append((name(X), name(Y), tuple(name(i) for i in cond)))

    return problematic
