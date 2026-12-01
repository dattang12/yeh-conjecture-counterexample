#!/usr/bin/env python3
"""Computer verification for the paper "A Counterexample to Yeh's Conjecture on
Pair L(2,1)-Labelings and L(3,2)-Labelings".

lambda^(2)(G) is computed as the L(2,1)-labeling number of the graph obtained
from G by replacing each vertex with two non-adjacent twins.
lambda(G;3,2) is computed directly.

SAT encoding for "a labeling with span at most k exists":
  variable x(v,a) means that vertex v may receive the label a in {0,...,k};
  each vertex has the clause  OR_a x(v,a);
  if u != v are at distance d in {1,2} and |a-b| < delta_d, add
  the clause  not x(u,a) or not x(v,b);
  for twins u, u' we add  not x(u,a) or not x(u',b)  for all a >= b
  (twins are interchangeable, so this only breaks symmetry).
The labeling number is the first k = 0, 1, 2, ... that is satisfiable.

Requirements:  pip install networkx python-sat
Usage:         python3 verify.py
Tested with:   Python 3.13.18, NetworkX 3.7, python-sat 1.9.dev25
"""
import itertools
import platform

import networkx as nx
import pysat
from pysat.solvers import Solver

SOLVER = "cd153"  # CaDiCaL 1.5.3 as shipped with PySAT


def find_labeling(G, k, delta1, delta2, twin_pairs=()):
    """Return a labeling of G with labels in {0..k}, or None if none exists."""
    nodes = list(G)
    index = {v: i for i, v in enumerate(nodes)}
    dist = dict(nx.all_pairs_shortest_path_length(G))

    def x(v, a):
        return index[v] * (k + 1) + a + 1

    labels = range(k + 1)
    with Solver(name=SOLVER) as s:
        for v in nodes:
            s.add_clause([x(v, a) for a in labels])
        for u, v in itertools.combinations(nodes, 2):
            delta = {1: delta1, 2: delta2}.get(dist[u].get(v), 0)
            for a in labels:
                for b in labels:
                    if abs(a - b) < delta:
                        s.add_clause([-x(u, a), -x(v, b)])
        for u, v in twin_pairs:
            for a in labels:
                for b in range(a + 1):
                    s.add_clause([-x(u, a), -x(v, b)])
        if not s.solve():
            return None
        true = set(l for l in s.get_model() if l > 0)
        return {v: next(a for a in labels if x(v, a) in true) for v in nodes}


def check(G, f, delta1, delta2):
    """Check a labeling (vertex -> set of labels) without using the solver."""
    dist = dict(nx.all_pairs_shortest_path_length(G))
    for u, v in itertools.combinations(G, 2):
        delta = {1: delta1, 2: delta2}.get(dist[u].get(v), 0)
        if any(abs(a - b) < delta for a in f[u] for b in f[v]):
            return False
    return True


def labeling_number(G, delta1, delta2, twin_pairs=()):
    k = 0
    while True:
        f = find_labeling(G, k, delta1, delta2, twin_pairs)
        if f is not None:
            assert check(G, {v: {f[v]} for v in G}, delta1, delta2)
            return k
        k += 1


def twin_graph(G):
    D = nx.Graph()
    D.add_nodes_from((v, i) for v in G for i in (0, 1))
    D.add_edges_from(((u, i), (v, j)) for u, v in G.edges() for i in (0, 1) for j in (0, 1))
    return D


def pair_number(G):
    # Valid when G has no isolated vertex: the two twins are then at distance 2.
    assert all(d > 0 for _, d in G.degree())
    return labeling_number(twin_graph(G), 2, 1, [((v, 0), (v, 1)) for v in G])


def l32_number(G):
    return labeling_number(G, 3, 2)


def main():
    print("Python", platform.python_version(), "| NetworkX", nx.__version__,
          "| PySAT", pysat.__version__, "| solver", SOLVER, flush=True)

    # The graph G* and the two labelings printed in the paper.
    T = nx.Graph([("a1", "c1"), ("a2", "c1"), ("c1", "x"),
                  ("x", "c2"), ("c2", "b1"), ("c2", "b2")])
    G_star = nx.complement(T)
    assert nx.is_connected(G_star) and nx.diameter(G_star) == 2 and G_star.number_of_edges() == 15
    l32 = dict(a1={0}, c1={2}, a2={4}, x={7}, b1={10}, c2={12}, b2={14})
    pair = dict(a1={0, 1}, c1={2, 5}, a2={3, 4}, x={6, 7},
                c2={8, 11}, b1={9, 10}, b2={12, 13})
    assert check(G_star, l32, 3, 2) and check(G_star, pair, 2, 1)
    assert all(len(s) == 2 for s in pair.values())
    values = (pair_number(G_star), l32_number(G_star))
    print("G*:  lambda^(2) = %d, lambda(3,2) = %d" % values, flush=True)
    assert values == (13, 14)

    # The family member G_2 (complement of two copies of K_{1,3}).
    G2 = nx.complement(nx.disjoint_union(nx.star_graph(3), nx.star_graph(3)))
    values = (pair_number(G2), l32_number(G2))
    print("G_2: lambda^(2) = %d, lambda(3,2) = %d" % values, flush=True)
    assert values == (16, 17)

    # All connected graphs on 2..6 vertices from the NetworkX graph atlas.
    graphs = [G for G in nx.graph_atlas_g() if 2 <= len(G) <= 6 and nx.is_connected(G)]
    assert len(graphs) == 142
    bad = [G for G in graphs if pair_number(G) < l32_number(G)]
    print("Connected graphs on 2-6 vertices: %d checked, %d with lambda^(2) < lambda(3,2)"
          % (len(graphs), len(bad)), flush=True)
    assert not bad
    print("All checks passed.")


if __name__ == "__main__":
    main()
