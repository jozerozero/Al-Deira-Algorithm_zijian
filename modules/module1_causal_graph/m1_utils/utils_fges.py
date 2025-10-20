#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
@author: Yuewen
@file: utils_rank.py
@time: 06/07/2025 21:07
@desc: 
"""
import pydot
import json
import numpy as np

def extract_graph_edges(text):
    lines = text.strip().split("\n")
    start_idx = lines.index("Graph Edges:") + 1  # +1 to skip the "Graph Edges:" line itself
    # Collect edges
    edges = []
    for line in lines[start_idx:]:
        if line.strip() == "":  # Stop at an empty line
            break
        edges.append(line.split('. ')[1])  # Skip the numbering (e.g., "1. ")
    return edges

def extract_graph_nodes(text):
    # Split the text into lines
    lines = text.strip().split("\n")
    # Find the line containing "Graph Nodes:"
    idx = lines.index("Graph Nodes:")
    # The next line contains the nodes separated by ';'
    nodes = lines[idx + 1].split(";")
    return nodes

def generate_adjacency_matrix_ordered(edges_list, nodes_order):
    """
    Generate an adjacency matrix based on the provided edges and node order.
    
    Parameters:
        edges_list (list): List of edges in the format "source relation target".
        nodes_order (list): List of node names in the desired order.
    
    Returns:
        numpy.ndarray: Adjacency matrix.
    """
    import re
    node_to_index = {node: idx for idx, node in enumerate(nodes_order)}
    # Initialize adjacency matrix with zeros
    adj_matrix = np.zeros((len(nodes_order), len(nodes_order)), dtype=int)
    # Update adjacency matrix based on edges
    for edge in edges_list:
        # import pdb; pdb.set_trace()
        source, relation, target = edge.split(' ')
        if relation == '-->':
            adj_matrix[node_to_index[source], node_to_index[target]] = -1
            adj_matrix[node_to_index[target], node_to_index[source]] = 1
        elif relation == '<-->':
            adj_matrix[node_to_index[source], node_to_index[target]] = 1
            adj_matrix[node_to_index[target], node_to_index[source]] = 1
        elif relation == '---':
            adj_matrix[node_to_index[source], node_to_index[target]] = -1
            adj_matrix[node_to_index[target], node_to_index[source]] = -1

    return adj_matrix

PARAMS = {
    "default_node_colour": "black",
    "refined_node_colour": "red",
    "default_edge_colour": "black",
    "directed_edge_colour": "black",
}
#with open("params.json") as f:
#    PARAMS.update(json.load(f))


class DotGraph:
    """
    A class used to construct a directed/undirected graph and parses the graph
    into a .dot file for pydot plotting.
    """

    def __init__(
        self,
        default_node_colour: str = PARAMS["default_node_colour"],
        refined_node_colour: str = PARAMS["refined_node_colour"],
        default_edge_colour: str = PARAMS["default_edge_colour"],
        directed_edge_colour: str = PARAMS["directed_edge_colour"],
    ):
        self.default_node_colour = default_node_colour
        self.refined_node_colour = refined_node_colour
        self.default_edge_colour = default_edge_colour
        self.directed_edge_colour = directed_edge_colour
        self.nodes = set()
        self.dirEdges = set()
        self.undirEdges = set()
        self.nodecolor = {}

    def addNode(self, V, refined=False):
        self.nodes.add(V)
        if refined:
            self.nodecolor[V] = self.refined_node_colour
        else:
            self.nodecolor[V] = self.default_node_colour

    def addNodeByColor(self, V, Color):
        self.nodes.add(V)
        self.nodecolor[V] = Color

    # 0 for undirected, 1 for directed
    def addEdge(self, u, v, type=0):
        if type == 0:
            self.undirEdges.add(frozenset([u, v]))

        elif type == 1:
            self.dirEdges.add((u, v))

    def edges(self, V, type=0):
        edgelist = []
        if type == 0:
            for edge in self.undirEdges:
                if V in edge:
                    edgelist.append(edge)

        if type == 1:
            for edge in self.dirEdges:
                if V in edge:
                    edgelist.append(edge)
        return edgelist

    def removeUndirEdgesFromNode(self, V):
        edgesToRemove = set()
        for edgeSet in self.undirEdges:
            if V in edgeSet:
                edgesToRemove.add(edgeSet)
        self.undirEdges = self.undirEdges - edgesToRemove

    def set_node_properties(self, nodes, properties):
        properties_str = ", ".join(properties)
        node_defs = [f"{node} [{properties_str}];" for node in nodes]
        return "\n".join(node_defs)

    def set_rank_same(self, nodes):
        return "{ rank=same; " + "; ".join(nodes) + "; }\n"

    def toDot(self, outpath: str):
        # TODO: Improve plotting for phase III with undirected edges
        text = "digraph {\n"

        if "X1plus" in self.nodes:
            # Temporal ADHDRS Case
            # Define properties for Xi and Xiplus
            xi_nodes = [f"X{i}t" for i in range(1, 19)]
            xiplus_nodes = [f"X{i}plus" for i in range(1, 19)]
            text += self.set_node_properties(xi_nodes, ["color=black", "fillcolor=lightblue", "style=filled"])
            text += self.set_rank_same(xi_nodes)

            text += self.set_node_properties(xiplus_nodes, ["color=black", "fillcolor=lightpink", "style=filled"])
            text += self.set_rank_same(xiplus_nodes)

            # Other node properties
            for node in self.nodes:
                if node.startswith('L'):
                    text += self.set_node_properties([node], ["shape=diamond", "color=red", "rank=same"])

                if node.startswith('Stage') or node.startswith('Transfer') or node.startswith('Game'):
                    text += self.set_node_properties([node], ["color=black", "fillcolor=lightyellow", "style=filled"])

        else:
            # Other dataset case
            for node in self.nodes:
                properties = [f"color = {self.nodecolor.get(node, 'black')}"]
                if node.startswith('L'):
                    properties.extend(["shape=diamond", "rank=same"])
                if node in [f'X{i}' for i in range(1, 19)]:
                    properties.extend(["fillcolor=lightpink" if int(node[1:]) < 10 else "fillcolor=lightblue", "style=filled"])
                if node.startswith('Stage') or node.startswith('Transfer') or node.startswith('X_Y'):
                    properties.append("fillcolor=lightpink")
                    properties.append("style=filled")
                if node.startswith('X_Time'):
                    properties.append("fillcolor=lightblue")
                    properties.append("style=filled")
                text += self.set_node_properties([node], properties)
            text += "\n"

        # # Add nodes
        # for node in self.nodes:
        #     text += f"{node} [color = {self.nodecolor[node]}]; "
        # text += "\n"

        # Add undirected edges
        text += "subgraph Undirected {\n"
        text += f"edge [dir=none, color={self.default_edge_colour}]\n"
        for edgeSet in self.undirEdges:
            edgeSet = list(edgeSet)
            text += f"{edgeSet[0]} -> {edgeSet[1]}\n"

        text += "}\n\n"

        # Add directed Edges
        text += "subgraph Directed {\n"
        text += f"edge [color={self.directed_edge_colour}]\n"
        for edgeSet in self.dirEdges:
            edgeSet = list(edgeSet)
            text += f"{edgeSet[0]} -> {edgeSet[1]}\n"

        text += "}\n\n"
        text += "}\n"
        with open(outpath, "w") as f:
            f.write(text)


def printGraph(O: object, outpath="plots/test.png", layout="dot", res=100):
    """
    Function to plot a graph object using pydot from various types of graph
    objects.
    """
    if isinstance(O, DotGraph):
        dotGraph = O
    else:
        try:
            dotGraph = O.getDotGraph()
        except:
            raise TypeError(f"{O} is of type {type(O)}, not supported.")
        
    dot_path = outpath.replace(".png", ".dot")

    dotGraph.toDot(dot_path)
    graphs = pydot.graph_from_dot_file(dot_path)
    # graphs[0].set_size(f'"{res},{res}!"')
    # graphs[0].set_layout(layout)
    graphs[0].write_png(outpath)


def AdjToGraph(Adj, varnames_for_Adj):

    dotGraph = DotGraph()
    for x in varnames_for_Adj:
        if x.startswith("L"):
            dotGraph.addNodeByColor(x, 'red')
        else:
            dotGraph.addNodeByColor(x, 'blue')

    for i in range(len(Adj)):
        for j in range(i+1, len(Adj)):
            if (Adj[i,j]==1 and Adj[j,i]==1) or Adj[i,j]==-1 and Adj[j,i]==-1:
                dotGraph.addEdge(varnames_for_Adj[i], varnames_for_Adj[j])
            elif Adj[i,j]==-1 and Adj[j,i]==1:
                dotGraph.addEdge(varnames_for_Adj[i], varnames_for_Adj[j], type=1)
            elif Adj[j,i]==-1 and Adj[i,j]==1:
                dotGraph.addEdge(varnames_for_Adj[j], varnames_for_Adj[i], type=1)

    return dotGraph


def DrawByAdj(Adj, varnames_for_Adj, stage, save_path):
    DotGraph = AdjToGraph(Adj, varnames_for_Adj)
    current_save_path = save_path + f"_{stage}"
    printGraph(DotGraph, current_save_path+'_fdp.png', layout='fdp')