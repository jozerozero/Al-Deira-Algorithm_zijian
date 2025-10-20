# Modified from Copyright 2021 Juan L Gamella (https://github.com/juangamella/ges)
# by incorporating Fisher's Z test statistics (with zero deletions) and
# sample size correction into the BIC score change here.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:

# 1. Redistributions of source code must retain the above copyright
# notice, this list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright
# notice, this list of conditions and the following disclaimer in the
# documentation and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""The main module, containing the implementation of GES, including
the logic for the insert, delete and turn operators. The
implementation is directly based on two papers:

  1. The 2002 GES paper by Chickering, "Optimal Structure
  Identification With Greedy Search" -
  https://www.jmlr.org/papers/volume3/chickering02b/chickering02b.pdf

  2. For the turn operator, the 2012 GIES paper by Hauser & Bühlmann,
  "Characterization and Greedy Learning of Interventional Markov
  Equivalence Classes of Directed Acyclic Graphs" -
  https://www.jmlr.org/papers/volume13/hauser12a/hauser12a.pdf

Further credit is given where due.

Additional modules / packages:

  - ges.utils contains auxiliary functions and the logic to transform
    a PDAG into a CPDAG, used after each application of an operator.
  - ges.scores contains the modules with the score classes:
      - ges.scores.decomposable_score contains the base class for
        decomposable score classes (see that module for more details).
      - ges.scores.gauss_obs_l0_pen contains a cached implementation
        of the gaussian likelihood BIC score used in the original GES
        paper.
   - ges.test contains the modules with the unit tests and tests
     comparing against the algorithm's implementation in the R package
     'pcalg'.

"""

import numpy as np
import os, time
from scipy.stats import norm
from modules.module1_causal_graph.mvges.csl.search.ScoreBased import utils
from modules.module1_causal_graph.mvges.csl.graph.GeneralGraph import GeneralGraph
from modules.module1_causal_graph.mvges.csl.graph.GraphNode import GraphNode
from modules.module1_causal_graph.mvges.csl.graph.Edge import Edge
from modules.module1_causal_graph.mvges.csl.graph.Endpoint import Endpoint

# Import background knowledge classes
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge
from causallearn.graph.Node import Node
import re
from typing import Optional

MAXTIMEPERPHASEPERNODE = 30 # np.inf; 30 may still be too slow: i.e., for a 30 nodes graph, it takes max 30min (15min per pahse)
BIC_L0_PENALTY = 1  # originally 2
import re
from typing import Optional, Callable


######## Temporal Background Knowledge Builder ########
# ---------- Year/Term  ----------
_TERM_PAT_YT  = re.compile(r".*_(\d{4})_TERM([1-3])$", flags=re.IGNORECASE)
_YEAR_PAT_YT  = re.compile(r".*_(\d{4})$",            flags=re.IGNORECASE)
_GRADE_PAT_YT = re.compile(r"(?i)(?<![A-Za-z0-9])Y(?:R)?(\d{1,2})(?![A-Za-z0-9])")
_SEASON_RANK  = {
    'AUTUMN': 1, 'AUT': 1,
    'JAN': 2,   'SPRING': 2, 'SPR': 2, 'MAR': 2,
    'MAY': 3,   'SUMMER': 3, 'SUM': 3,
}

def _temporal_rank_year_term(name: str) -> Optional[int]:
    s = str(name).strip().upper()

    m = _TERM_PAT_YT.match(s)
    if m:
        year = int(m.group(1))
        term = int(m.group(2))
        return year * 10 + term

    m = _YEAR_PAT_YT.match(s)
    if m:
        year = int(m.group(1))
        return year * 10

    m = _GRADE_PAT_YT.search(s)
    if m:
        base = int(m.group(1))
        season_rank = next((v for k, v in _SEASON_RANK.items() if k in s), 0)
        return base * 10 + season_rank

    m = re.search(r"(?:20\d{2}|\d{4})", s)
    if m:
        base = int(m.group(0))
        season_rank = next((v for k, v in _SEASON_RANK.items() if k in s), 0)
        return base * 10 + season_rank

    return None

# ---------- Grade/Term ----------
_GRADE_TERM_TAIL = re.compile(r".*_(KG[12]|G(\d{1,2}))(?:_T([1-3]))?$", flags=re.IGNORECASE)
_GRADE_TAIL      = re.compile(r".*_(KG[12]|G(\d{1,2}))$", flags=re.IGNORECASE)
_GRADE_ANY       = re.compile(r"(?:^|_)(KG[12]|G(\d{1,2}))(?:_|$)", flags=re.IGNORECASE)

def _grade_token_to_index(tok: str) -> int:
    """KG1->0, KG2->1, G1->2, ..., G12->13"""
    t = tok.strip().upper()
    if t.startswith("KG"):
        n = int(t[2:])
        return 0 if n == 1 else 1
    if t.startswith("G"):
        n = int(t[1:])
        return 1 + n
    return 0

def _temporal_rank_grade_term(name: str) -> Optional[int]:
    s = str(name).strip().upper()

    m = _GRADE_TERM_TAIL.match(s)
    if m:
        gtok = m.group(1)
        term_str = m.group(3)
        base = _grade_token_to_index(gtok)
        term = int(term_str) if term_str is not None else 0
        return base * 10 + term

    m = _GRADE_TAIL.match(s)
    if m:
        gtok = m.group(1)
        base = _grade_token_to_index(gtok)
        return base * 10

    m = _GRADE_ANY.search(s)
    if m:
        gtok = m.group(1)
        base = _grade_token_to_index(gtok)
        return base * 10

    return None

def _pick_ranker(var_names, rank_mode: str) -> Optional[Callable[[str], Optional[int]]]:
    mode = (rank_mode or "auto").lower()
    if mode in ("year-term", "year", "yt"):
        return _temporal_rank_year_term
    if mode in ("grade-term", "grade", "gt"):
        return _temporal_rank_grade_term
    names_up = [str(n).upper() for n in var_names]
    if any(_GRADE_ANY.search(n) for n in names_up):
        return _temporal_rank_grade_term
    if any(_TERM_PAT_YT.match(n) or _YEAR_PAT_YT.match(n) or re.search(r"(?:20\d{2}|\d{4})", n) for n in names_up):
        return _temporal_rank_year_term
    return None  

def build_temporal_bk(
    nodes,
    var_names,
    allow_same_tier: bool = True,
    no_parent_keywords=("GENDER",),
    rank_mode: str = "auto",
    rank_fn: Optional[Callable[[str], Optional[int]]] = None,
) -> "BackgroundKnowledge":
    """
    Build temporal background knowledge (BK) from variable names and optional
    """
    bk = BackgroundKnowledge()
    name_list = list(var_names)

    def _get_node_name(n):
        if hasattr(n, "get_name"):
            return n.get_name()
        if hasattr(n, "getName"):
            return n.getName()
        if hasattr(n, "name"):
            return n.name
        return str(n)

    name2node = {_get_node_name(n): n for n in nodes}

    ordered_nodes = []
    for nm in name_list:
        key = str(nm)
        node = name2node.get(key)
        if node is None:
            try:
                idx = name_list.index(nm)
                node = nodes[idx]
            except Exception as e:
                raise ValueError(
                    f"failture to find node for name '{key}' in nodes; available names: {list(name2node.keys())}; "
                ) from e
        ordered_nodes.append(node)

    ranker = rank_fn or _pick_ranker(name_list, rank_mode)

    ranks_map = {}
    if ranker:
        ranks_map = {real: (ranker(real) or 0) for real in name_list}

    def _match_any(s: str, keys):
        up = str(s).strip().upper()
        return any(k in up for k in keys)

    no_parent_idx = [i for i, real in enumerate(name_list) if _match_any(real, no_parent_keywords)]
    for j in no_parent_idx:
        node_j = ordered_nodes[j]
        for i, node_i in enumerate(ordered_nodes):
            if i != j:
                bk.add_forbidden_by_node(node_i, node_j)  # forbid i -> j

    # ------- forbidden later -> earlier -------
    if ranks_map:
        node2rank = {node: int(ranks_map[real]) for node, real in zip(ordered_nodes, name_list)}
        for u in ordered_nodes:
            ru = node2rank[u]
            for v in ordered_nodes:
                if u is v:
                    continue
                rv = node2rank[v]
                if ru > rv:
                    bk.add_forbidden_by_node(u, v)

        if not allow_same_tier:
            min_rank = min(node2rank.values()) if node2rank else 0
            shift = -min_rank if min_rank < 0 else 0
            for node in ordered_nodes:
                bk.add_node_to_tier(node, int(node2rank[node] + shift))

    return bk

######## End of Temporal Background Knowledge Builder ########


def fisherz_stat(rho, N): # here we omit the N-3-d's d term
    return np.sqrt(N - 3) * abs(0.5 * np.log((1 + rho) / (1 - rho)))
def fisherz_rho(stat, N):
    return 1. - 2. / (1. + np.exp(2 * stat / np.sqrt(N - 3)))  # here we omit the N-3-d's d term
def bic_score_change(rho, N):
    return -0.5 * N * np.log(1 - rho ** 2) - np.log(N) / BIC_L0_PENALTY


def ges(data, indep_test, A0=None, phases=['forward', 'backward', 'turning'], iterate=False, debug=0, bic_l0_penal=2, background_knowledge=None, nodes_list=None):
    """Run GES on the given data, using the Gaussian BIC score
    (l0-penalized Gaussian Likelihood). The data is not assumed to be
    centered, i.e. an intercept is fitted.

    To use a custom score, see ges.fit.

    Parameters
    ----------
    data : numpy.array
        The n x p array containing the observations, where columns
        correspond to variables and rows to observations.
    indep_test : CIT in {'fisherz', 'zerodel_fisherz', 'kci', 'zerodel_kci'}
        For 'fisherz', it is equivalent to the BIC score with L0 penalty used (in the original version of this package).
    A0 : numpy.ndarray, optional
        The initial CPDAG on which GES will run, where where `A0[i,j]
        != 0` implies the edge `i -> j` and `A[i,j] != 0 & A[j,i] !=
        0` implies the edge `i - j`. Defaults to the empty graph
        (i.e. matrix of zeros).
    phases : [{'forward', 'backward', 'turning'}*], optional
        Which phases of the GES procedure are run, and in which
        order. Defaults to `['forward', 'backward', 'turning']`.
    iterate : bool, default=False
        Indicates whether the given phases should be iterated more
        than once.
    debug : int, optional
        If larger than 0, debug are traces printed. Higher values
        correspond to increased verbosity.
    background_knowledge : BackgroundKnowledge, optional
        Background knowledge constraints (FORBIDDEN, REQUIRED, TIER)

    Returns
    -------
    estimate : numpy.ndarray
        The adjacency matrix of the estimated CPDAG.
    total_score : float
        The score of the estimate.

    Raises
    ------
    TypeError:
        If the type of some of the parameters was not expected,
        e.g. if data is not a numpy array.
    ValueError:
        If the value of some of the parameters is not appropriate,
        e.g. a wrong phase is specified.
    """
    global BIC_L0_PENALTY; BIC_L0_PENALTY = bic_l0_penal
    A0 = np.zeros((data.shape[1], data.shape[1])) if A0 is None else A0
    return fit(indep_test, None, A0, phases, iterate, debug, background_knowledge, nodes_list)


# Fix 2: Modify fit() to maintain node consistency
def fit(indep_test, completion_algorithm=None, A0=None, phases=['forward', 'backward', 'turning'], 
        iterate=False, debug=0, background_knowledge=None, nodes_list=None):
    """Run GES using a user defined score."""
    if len(phases) == 0:
        raise ValueError("Must specify at least one phase")
    
    completion_algorithm = utils.pdag_to_cpdag if completion_algorithm is None else completion_algorithm
    A0 = np.zeros((indep_test.data.shape[1], indep_test.data.shape[1])) if A0 is None else A0
    total_score = 0
    A, score_change = A0, np.inf
    visited_As = {''.join(map(str, A.astype(int).flatten()))}
    
    while True:
        last_total_score = total_score
        for phase in phases:
            if phase == 'forward':
                fun = forward_step
            elif phase == 'backward':
                fun = backward_step
            elif phase == 'turning':
                fun = turning_step
            else:
                raise ValueError('Invalid phase "%s" specified' % phase)
            print("\nGES %s phase start" % phase) if debug else None
            print("-------------------------") if debug else None
            tic = time.time()
            while True:
                if time.time() - tic > MAXTIMEPERPHASEPERNODE * A0.shape[0]: break
                valid_operators = fun(A, indep_test, max(0, debug - 1), background_knowledge, nodes_list)
                valid_operators = [(score_change, new_A) for score_change, new_A, x, y, H in valid_operators if score_change > 1e-6]
                valid_operators.sort(key=lambda op: op[0], reverse=True)
                updated_succesfully = False
                for score_change, new_A in valid_operators:
                    new_A_done = completion_algorithm(new_A)

                    if background_knowledge is not None and nodes_list is not None:
                        if violates_bk_matrix(new_A_done, background_knowledge, nodes_list):
                            continue

                    new_A_str = ''.join(map(str, new_A_done.astype(int).flatten()))
                    if new_A_str not in visited_As:
                        visited_As.add(new_A_str)
                        A = new_A_done
                        total_score += score_change
                        updated_succesfully = True
                        break
                if not updated_succesfully:
                    break

            print("-----------------------") if debug else None
            print("GES %s phase end" % phase) if debug else None
            print("Total score: %0.4f" % total_score) if debug else None
            [print(row) for row in A] if debug else None
        if total_score <= last_total_score or not iterate:
            break

    # # Apply final BK constraints
    # if background_knowledge is not None and nodes_list is not None:
    #     p = A.shape[0]
    #     for i in range(p):
    #         for j in range(p):
    #             if A[i, j] != 0 and background_knowledge.is_forbidden(nodes_list[i], nodes_list[j]):
    #                 A[i, j] = 0

    # CRITICAL FIX: Use consistent node objects for the final graph
    directed_edges = {(i, j) for i in range(A.shape[0]) for j in range(A.shape[0]) if A[i, j] != 0 and A[j, i] == 0}
    undirected_edges = {(i, j) for i in range(A.shape[0]) for j in range(i + 1, A.shape[0]) if A[i, j] != 0 and A[j, i] != 0}

    # Use the SAME nodes that were used for background knowledge
    if nodes_list is not None:
        # Convert causallearn Node objects to GraphNode objects with proper names
        graph_nodes = [GraphNode(str(node.get_name())) for node in nodes_list]
    else:
        graph_nodes = [GraphNode(f'X{1+i}') for i in range(A.shape[0])]
    
    general_graph = GeneralGraph(nodes=graph_nodes)
    for i, j in directed_edges: 
        general_graph.add_edge(Edge(graph_nodes[i], graph_nodes[j], Endpoint.TAIL, Endpoint.ARROW))
    for i, j in undirected_edges: 
        general_graph.add_edge(Edge(graph_nodes[i], graph_nodes[j], Endpoint.TAIL, Endpoint.TAIL))

    return A, general_graph, total_score


def is_valid_with_background_knowledge(x, y, background_knowledge, nodes_list, operator_type='insert'):
    """Check if an edge operation is valid given background knowledge."""
    if background_knowledge is None or nodes_list is None:
        return True
    node_x = nodes_list[x]
    node_y = nodes_list[y]
    if operator_type == 'insert':
        return not background_knowledge.is_forbidden(node_x, node_y)
    elif operator_type == 'delete':
        return not background_knowledge.is_required(node_x, node_y)
    elif operator_type == 'turn':
        return not background_knowledge.is_forbidden(node_x, node_y)
    return True


def violates_bk_matrix(A, background_knowledge, nodes_list):
    if background_knowledge is None or nodes_list is None:
        return False
    p = A.shape[0]
    for i in range(p):
        for j in range(p):
            if i == j or A[i, j] == 0:
                continue
            # Directed i->j
            if A[i, j] == 1 and A[j, i] == 0:
                if background_knowledge.is_forbidden(nodes_list[i], nodes_list[j]):
                    return True
            # Undirected i-j (both 1): only illegal if both directions forbidden
            if A[i, j] == 1 and A[j, i] == 1:
                f_ij = background_knowledge.is_forbidden(nodes_list[i], nodes_list[j])
                f_ji = background_knowledge.is_forbidden(nodes_list[j], nodes_list[i])
                if f_ij and f_ji:
                    return True
    return False


def forward_step(A, indep_test, debug=0, background_knowledge=None, nodes_list=None):
    """
    Scores all valid insert operators that can be applied to the current
    CPDAG A, and applies the highest scoring one.
    """
    fro, to = np.where((A + A.T + np.eye(len(A))) == 0)
    edge_candidates = list(zip(fro, to))
    
    if background_knowledge is not None and nodes_list is not None:
        edge_candidates = [(x, y) for x, y in edge_candidates 
                           if is_valid_with_background_knowledge(x, y, background_knowledge, nodes_list, 'insert')]
    
    valid_operators = []
    print("  %d candidate edges" % len(edge_candidates)) if debug > 1 else None
    for (x, y) in edge_candidates:
        valid_operators += score_valid_insert_operators(x, y, A, indep_test,
                                                        background_knowledge, nodes_list,
                                                        debug=max(0, debug - 1))  # CHANGED
    return valid_operators


def backward_step(A, indep_test, debug=0, background_knowledge=None, nodes_list=None):
    """
    Scores all valid delete operators that can be applied to the current CPDAG A.
    """
    fro, to = np.where(utils.only_directed(A))
    directed_edges = zip(fro, to)
    fro, to = np.where(utils.only_undirected(A))
    undirected_edges = filter(lambda e: e[0] > e[1], zip(fro, to))
    edge_candidates = list(directed_edges) + list(undirected_edges)
    assert len(edge_candidates) == utils.skeleton(A).sum() / 2
    
    if background_knowledge is not None and nodes_list is not None:
        edge_candidates = [(x, y) for x, y in edge_candidates 
                           if is_valid_with_background_knowledge(x, y, background_knowledge, nodes_list, 'delete')]
    
    valid_operators = []
    print("  %d candidate edges" % len(edge_candidates)) if debug > 1 else None
    for (x, y) in edge_candidates:
        valid_operators += score_valid_delete_operators(x, y, A, indep_test,
                                                        background_knowledge, nodes_list,
                                                        debug=max(0, debug - 1))  # CHANGED
    return valid_operators


def turning_step(A, indep_test, debug=0, background_knowledge=None, nodes_list=None):
    """
    Scores all valid turn operators that can be applied to the current CPDAG A.
    """
    fro, to = np.where(A != 0)
    edge_candidates = list(zip(to, fro))
    
    if background_knowledge is not None and nodes_list is not None:
        edge_candidates = [(x, y) for x, y in edge_candidates 
                           if is_valid_with_background_knowledge(x, y, background_knowledge, nodes_list, 'turn')]
    
    valid_operators = []
    print("  %d candidate edges" % len(edge_candidates)) if debug > 1 else None
    for (x, y) in edge_candidates:
        valid_operators += score_valid_turn_operators(x, y, A, indep_test,
                                                      background_knowledge, nodes_list,
                                                      debug=max(0, debug - 1))  # CHANGED
    return valid_operators


# [Keep all the rest of the original functions unchanged]

def insert(x, y, T, A):
    """
    Applies the insert operator:
      1) adds the edge x -> y
      2) for all t in T, orients the previously undirected edge t -> y
    """
    T = sorted(T)
    if A[x, y] != 0 or A[y, x] != 0:
        raise ValueError("x=%d and y=%d are already connected" % (x, y))
    if len(T) == 0:
        pass
    elif not (A[T, y].all() and A[y, T].all()):
        raise ValueError("Not all nodes in T=%s are neighbors of y=%d" % (T, y))
    elif A[T, x].any() or A[x, T].any():
        raise ValueError("Some nodes in T=%s are adjacent to x=%d" % (T, x))
    new_A = A.copy()
    new_A[x, y] = 1
    new_A[T, y] = 1
    new_A[y, T] = 0
    return new_A


def is_edge_allowed_by_bk(x, y, background_knowledge, nodes_list):
    """Check if edge x->y is allowed by background knowledge."""
    if background_knowledge is None or nodes_list is None:
        return True
    return not background_knowledge.is_forbidden(nodes_list[x], nodes_list[y])


def score_valid_insert_operators(x, y, A, indep_test, background_knowledge=None, nodes_list=None, debug=0):
    """Fixed insert operator with proper BK checking."""
    
    # Check main edge first
    if not is_edge_allowed_by_bk(x, y, background_knowledge, nodes_list):
        if debug > 1:
            print(f"    insert({x},{y}) forbidden by BK")
        return []

    p = len(A)
    if A[x, y] != 0 or A[y, x] != 0:
        raise ValueError("x=%d and y=%d are already connected" % (x, y))
    
    T0 = sorted(utils.neighbors(y, A) - utils.adj(x, A))
    if len(T0) == 0:
        subsets = np.zeros((1, p + 1), dtype=bool)
    else:
        subsets = np.zeros((2**len(T0), p + 1), dtype=bool)
        subsets[:, T0] = utils.cartesian([np.array([False, True])] * len(T0), dtype=bool)
    
    valid_operators = []
    print("    insert(%d,%d) T0=" % (x, y), set(T0)) if debug > 1 else None
    
    while len(subsets) > 0:
        T = np.where(subsets[0, :-1])[0]
        passed_cond_2 = subsets[0, -1]
        subsets = subsets[1:]
        
        # Check BK for orientation edges t->y BEFORE other validity checks
        if background_knowledge is not None and nodes_list is not None:
            if any(not is_edge_allowed_by_bk(t, y, background_knowledge, nodes_list) for t in T):
                if debug > 1:
                    print(f"      insert({x},{y},{T}) - some t->y forbidden by BK")
                continue
        
        na_yxT = utils.na(y, x, A) | set(T)
        
        # Standard GES validity conditions
        cond_1 = utils.is_clique(na_yxT, A)
        if not cond_1:
            supersets = subsets[:, T].all(axis=1)
            subsets = utils.delete(subsets, supersets, axis=0)
            continue
            
        if passed_cond_2:
            cond_2 = True
        else:
            cond_2 = True
            for path in utils.semi_directed_paths(y, x, A):
                if len(na_yxT & set(path)) == 0:
                    cond_2 = False
                    break
            if cond_2:
                supersets = subsets[:, T].all(axis=1)
                subsets[supersets, -1] = True
        
        if cond_1 and cond_2:
            new_A = insert(x, y, T, A)
            
            # Compute score
            aux = na_yxT | utils.pa(y, A)
            pval, rho, spsz = indep_test(x, y, aux - {x, y}, return_rho=True, return_sample_size=True)
            if spsz != indep_test.sample_size:
                rho = fisherz_rho(fisherz_stat(rho, spsz), indep_test.sample_size)
            score_change = bic_score_change(rho, indep_test.sample_size)
            
            valid_operators.append((score_change, new_A, x, y, T))
            print("    insert(%d,%d,%s) -> %0.16f" % (x, y, T, score_change)) if debug else None
    
    return valid_operators



def delete(x, y, H, A):
    """
    Applies the delete operator.
    """
    H = set(H)
    if A[x, y] == 0:
        raise ValueError("There is no (un)directed edge from x=%d to y=%d" % (x, y))
    na_yx = utils.na(y, x, A)
    if not H <= na_yx:
        raise ValueError(
            "The given set H is not valid, H=%s is not a subset of NA_yx=%s" % (H, na_yx))
    new_A = A.copy()
    new_A[x, y], new_A[y, x] = 0, 0
    new_A[list(H), y] = 0
    n_x = utils.neighbors(x, A)
    new_A[list(H & n_x), x] = 0
    return new_A


# Apply similar fixes to delete and turn operators...
def score_valid_delete_operators(x, y, A, indep_test, background_knowledge=None, nodes_list=None, debug=0):
    """Fixed delete operator."""
    if A[x, y] == 0:
        raise ValueError("There is no (un)directed edge from x=%d to y=%d" % (x, y))
    
    # For delete, we don't need to check BK as we're removing edges
    # (unless you have required edges, which your BK doesn't seem to use)
    
    na_yx = utils.na(y, x, A)
    H0 = sorted(na_yx)
    p = len(A)
    if len(H0) == 0:
        subsets = np.zeros((1, (p + 1)), dtype=bool)
    else:
        subsets = np.zeros((2**len(H0), (p + 1)), dtype=bool)
        subsets[:, H0] = utils.cartesian([np.array([False, True])] * len(H0), dtype=bool)
    
    valid_operators = []
    
    while len(subsets) > 0:
        H = np.where(subsets[0, :-1])[0]
        cond_1 = subsets[0, -1]
        subsets = subsets[1:]
        
        if not cond_1 and utils.is_clique(na_yx - set(H), A):
            cond_1 = True
            supersets = subsets[:, H].all(axis=1)
            subsets[supersets, -1] = True
            
        if cond_1:
            new_A = delete(x, y, H, A)
            aux = (na_yx - set(H)) | utils.pa(y, A) | {x}
            _, rho, spsz = indep_test(x, y, aux - {x, y}, return_rho=True, return_sample_size=True)
            if spsz != indep_test.sample_size:
                rho = fisherz_rho(fisherz_stat(rho, spsz), indep_test.sample_size)
            score_change = -1. * bic_score_change(rho, indep_test.sample_size)
            valid_operators.append((score_change, new_A, x, y, H))
    
    return valid_operators


def turn(x, y, C, A):
    """
    Applies the turning operator.
    """
    if A[x, y] != 0 and A[y, x] == 0:
        raise ValueError("The edge %d -> %d is already exists" % (x, y))
    if A[x, y] == 0 and A[y, x] == 0:
        raise ValueError("x=%d and y=%d are not connected" % (x, y))
    if not C <= utils.neighbors(y, A):
        raise ValueError("Not all nodes in C=%s are neighbors of y=%d" % (C, y))
    if len({x, y} & C) > 0:
        raise ValueError("C should not contain x or y")
    new_A = A.copy()
    new_A[y, x] = 0
    new_A[x, y] = 1
    new_A[y, list(C)] = 0
    return new_A


def score_valid_turn_operators(x, y, A, indep_test, background_knowledge=None, nodes_list=None, debug=0):
    """
    Generate and score all valid turn(x,y,C) operators.
    """
    if A[x, y] != 0 and A[y, x] == 0:
        raise ValueError("The edge %d -> %d already exists" % (x, y))
    if A[x, y] == 0 and A[y, x] == 0:
        raise ValueError("x=%d and y=%d are not connected" % (x, y))
    if A[x, y] != 0 and A[y, x] != 0:
        return score_valid_turn_operators_undir(x, y, A, indep_test, background_knowledge, nodes_list, debug=debug)
    else:
        return score_valid_turn_operators_dir(x, y, A, indep_test, background_knowledge, nodes_list, debug=debug)


def score_valid_turn_operators_dir(x, y, A, indep_test, background_knowledge=None, nodes_list=None, debug=0):
    """
    Logic for finding and scoring valid turn operators applied to the edge x <- y.
    """
    if background_knowledge is not None and nodes_list is not None:
        if background_knowledge.is_forbidden(nodes_list[x], nodes_list[y]):
            return []

    p = len(A)
    T0 = sorted(utils.neighbors(y, A) - utils.adj(x, A))
    if len(T0) == 0:
        subsets = np.zeros((1, p + 1), dtype=bool)
    else:
        subsets = np.zeros((2**len(T0), p + 1), dtype=bool)
        subsets[:, T0] = utils.cartesian([np.array([False, True])] * len(T0), dtype=bool)
    valid_operators = []
    print("    turn(%d,%d) T0=" % (x, y), set(T0)) if debug > 1 else None
    while len(subsets) > 0:
        print("      len(subsets)=%d, len(valid_operators)=%d" %
              (len(subsets), len(valid_operators))) if debug > 1 else None
        T = np.where(subsets[0, :-1])[0]
        passed_cond_2 = subsets[0, -1]
        subsets = subsets[1:]
        C = utils.na(y, x, A) | set(T)
        cond_1 = utils.is_clique(C, A)
        if not cond_1:
            supersets = subsets[:, T].all(axis=1)
            subsets = utils.delete(subsets, supersets, axis=0)
        if passed_cond_2:
            cond_2 = True
        else:
            cond_2 = True
            for path in utils.semi_directed_paths(y, x, A):
                if path == [y, x]:
                    pass
                elif len((C | utils.neighbors(x, A)) & set(path)) == 0:
                    cond_2 = False
                    break
            if cond_2:
                supersets = subsets[:, T].all(axis=1)
                subsets[supersets, -1] = True
        print("      turn(%d,%d,%s)" % (x, y, C), "na_yx =", utils.na(y, x, A),
              "T =", T, "validity:", cond_1, cond_2) if debug > 1 else None
        if cond_1 and cond_2:
            if background_knowledge is not None and nodes_list is not None:
                if any(background_knowledge.is_forbidden(nodes_list[c], nodes_list[y]) for c in C):
                    continue
            # END ADDED
            new_A = turn(x, y, C, A)
            if violates_bk_matrix(new_A, background_knowledge, nodes_list):
                continue
            # END ADDED
            _, rho1, spsz1 = indep_test(x, y, (utils.pa(y, A) | C) - {x, y}, return_rho=True, return_sample_size=True)
            _, rho2, spsz2 = indep_test(x, y, (utils.pa(x, A)) - {x, y}, return_rho=True, return_sample_size=True)
            score_change = fisherz_stat(rho1, spsz1) - fisherz_stat(rho2, spsz2)
            print("        score new-old = %0.6f, y=%d, C=%s" % (score_change, y, C)) if debug > 1 else None
            valid_operators.append((score_change, new_A, x, y, C))
            print("    turn(%d,%d,%s) -> %0.16f" % (x, y, C, score_change)) if debug else None
    return valid_operators


def score_valid_turn_operators_undir(x, y, A, indep_test, background_knowledge=None, nodes_list=None, debug=0):
    """
    Logic for finding and scoring valid turn operators applied to the edge x - y.
    """
    if background_knowledge is not None and nodes_list is not None:
        if background_knowledge.is_forbidden(nodes_list[x], nodes_list[y]):
            return []

    non_adjacents = list(utils.neighbors(y, A) - utils.adj(x, A) - {x})
    if len(non_adjacents) == 0:
        print("    turn(%d,%d) : ne(y) \\ adj(x) = Ø => stopping" % (x, y)) if debug > 1 else None
        return []
    p = len(A)
    C0 = sorted(utils.neighbors(y, A) - {x})
    subsets = np.zeros((2**len(C0), p + 1), dtype=bool)
    subsets[:, C0] = utils.cartesian([np.array([False, True])] * len(C0), dtype=bool)
    to_remove = (subsets[:, non_adjacents] == False).all(axis=1)
    subsets = utils.delete(subsets, to_remove, axis=0)
    valid_operators = []
    print("    turn(%d,%d) C0=" % (x, y), set(C0)) if debug > 1 else None
    while len(subsets) > 0:
        print("      len(subsets)=%d, len(valid_operators)=%d" %
              (len(subsets), len(valid_operators))) if debug > 1 else None
        C = set(np.where(subsets[0, :])[0])
        subsets = subsets[1:]
        cond_1 = utils.is_clique(C, A)
        if not cond_1:
            supersets = subsets[:, list(C)].all(axis=1)
            subsets = utils.delete(subsets, supersets, axis=0)
            continue
        subgraph = utils.induced_subgraph(utils.chain_component(y, A), A)
        na_yx = utils.na(y, x, A)
        if not utils.separates({x, y}, C, na_yx - C, subgraph):
            continue
        # ADDED: 预检查 C->y 是否与 BK 冲突
        if background_knowledge is not None and nodes_list is not None:
            if any(background_knowledge.is_forbidden(nodes_list[c], nodes_list[y]) for c in C):
                continue
        # END ADDED
        new_A = turn(x, y, C, A)
        # ADDED: 兜底 BK
        if violates_bk_matrix(new_A, background_knowledge, nodes_list):
            continue
        # END ADDED
        _, rho1, spsz1 = indep_test(x, y, (utils.pa(y, A) | C) - {x, y}, return_rho=True, return_sample_size=True)
        _, rho2, spsz2 = indep_test(x, y, (utils.pa(x, A) | (C & na_yx)) - {x, y}, return_rho=True, return_sample_size=True)
        score_change = fisherz_stat(rho1, spsz1) - fisherz_stat(rho2, spsz2)

        print("        score new-old = %0.6f, y=%d, C=%s" % (score_change, y, C)) if debug > 1 else None
        valid_operators.append((score_change, new_A, x, y, C))
        print("    turn(%d,%d,%s) -> %0.16f" % (x, y, C, score_change)) if debug else None
    return valid_operators


def _orient_undirected_by_tier(A, nodes_list, labels_all, background_knowledge=None, rank_mode="auto"):
    """
    在不违反 BK 的前提下，对 CPDAG 中跨 tier 的未定向边按 低tier -> 高tier 定向。
    若该方向被 BK 禁止，则保持未定向。
    """
    ranker = _pick_ranker(labels_all, rank_mode)
    if ranker is None:
        return A  # 无法解析 tier 时直接返回

    ranks = [ranker(str(nm)) or 0 for nm in labels_all]
    A2 = A.copy()
    p = A2.shape[0]

    for i in range(p):
        for j in range(i + 1, p):
            # 仅处理未定向边
            if A2[i, j] == 1 and A2[j, i] == 1:
                ri, rj = ranks[i], ranks[j]
                if ri == rj:
                    continue  # 同 tier 不处理
                # 按 tier 方向（低 -> 高）
                src, dst = (i, j) if ri < rj else (j, i)
                # 尊重 BK：若禁止该方向，则不定向
                if (background_knowledge is None) or (not background_knowledge.is_forbidden(nodes_list[src], nodes_list[dst])):
                    A2[src, dst] = 1
                    A2[dst, src] = 0
                # 否则保持未定向
    return A2


def ges_with_temporal_bk(data, indep_test, labels_all, bic_l0_penal=2, 
                        phases=['forward', 'backward'], iterate=False, debug=0):
    # Use PC to get proper Node instances that work with BackgroundKnowledge
    from causallearn.search.ConstraintBased.PC import pc
    # Run PC briefly just to get proper Node objects
    cg_temp = pc(data, alpha=0.0001, indep_test='mv_fisherz', show_progress=False)
    nodes = cg_temp.G.get_nodes()
    
    bk = build_temporal_bk(nodes, labels_all)
    print('Finish background knowledge collection') if debug else None
    
    A, cg, total_score = ges(data, indep_test, bic_l0_penal=bic_l0_penal, 
                             phases=phases, iterate=iterate, debug=debug,
                             background_knowledge=bk, nodes_list=nodes)

    # 按 tier 定向 CPDAG 的未定向边（不违反 BK）
    A2 = _orient_undirected_by_tier(A, nodes, labels_all, background_knowledge=bk, rank_mode="auto")

    # 重新生成 GeneralGraph（与 fit() 的结尾保持一致）
    graph_nodes = [GraphNode(str(node.get_name())) for node in nodes]
    general_graph = GeneralGraph(nodes=graph_nodes)
    p = A2.shape[0]
    for i in range(p):
        for j in range(p):
            if A2[i, j] != 0 and A2[j, i] == 0:
                general_graph.add_edge(Edge(graph_nodes[i], graph_nodes[j], Endpoint.TAIL, Endpoint.ARROW))
    # 未定向边只需加一次（i<j）
    for i in range(p):
        for j in range(i+1, p):
            if A2[i, j] != 0 and A2[j, i] != 0:
                general_graph.add_edge(Edge(graph_nodes[i], graph_nodes[j], Endpoint.TAIL, Endpoint.TAIL))

    return A2, general_graph, total_score