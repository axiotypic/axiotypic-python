"""Check each reported path against a separate search that lists every path in the graph."""

import random
from itertools import combinations, pairwise

import networkx as nx
import pytest
from axiotypic.causal import CausalGraph, Code


def open_paths(g, t, y, given):
    """List every open path, with whether it is causal and whether it has a collider."""
    for path in nx.all_simple_paths(g.to_undirected(), t, y):
        colliders = {
            b for a, b, c in zip(path, path[1:], path[2:], strict=False) if g.has_edge(a, b) and g.has_edge(c, b)
        }
        inner = set(path[1:-1])
        if (inner - colliders).isdisjoint(given) and all(({c} | nx.descendants(g, c)) & given for c in colliders):
            yield path, all(g.has_edge(a, b) for a, b in pairwise(path)), colliders


@pytest.mark.parametrize("seed", range(60))
def test_findings_match_the_listed_paths(seed):
    pick = random.Random(seed)
    names = [f"v{i}" for i in range(6)]
    g = nx.DiGraph((a, b) for a, b in combinations(names, 2) if pick.random() < 0.45)
    g.add_nodes_from(names)
    order = pick.sample(names, len(names))
    graph = CausalGraph.from_networkx(g, latent=order[:1])
    t, y = order[1:3]
    effect = graph.total_effect(t, y)
    for size in range(4):
        for given in map(set, combinations(order[3:], size)):
            check = effect.check(given)
            paths = list(open_paths(g, t, y, given))
            assert (Code.OPEN_BACK_DOOR in check.codes) == any(not causal and not c for _, causal, c in paths)
            if not check.passed:
                assert (Code.OPENED_COLLIDER in check.codes) == any(c for *_, c in paths)
            drawn = {" ".join(p) for p, *_ in paths}
            for finding in check.findings:
                if finding.code in (Code.OPEN_BACK_DOOR, Code.OPENED_COLLIDER):
                    assert finding.path.replace("-> ", "").replace("<- ", "") in drawn


@pytest.mark.parametrize("seed", range(60))
def test_coarse_findings_match_the_listed_paths(seed):
    pick = random.Random(2000 + seed)
    names = [f"v{i}" for i in range(6)]
    g = nx.DiGraph((a, b) for a, b in combinations(names, 2) if pick.random() < 0.5)
    g.add_nodes_from(names)
    t, y, *rest = pick.sample(names, len(names))
    effect = CausalGraph.from_networkx(g).total_effect(t, y)
    # Leave out the first arrow of each causal path, so that every path left can confound.
    g.remove_edges_from([(t, c) for c in list(g[t]) if c == y or nx.has_path(g, c, y)])
    for given in (set(c) for n in range(1, 5) for c in combinations(rest, n)):
        for rough in (set(c) for n in range(1, len(given) + 1) for c in combinations(sorted(given), n)):
            # A rough value blocks nothing, but it opens a collider as an exact one does.
            read = nx.DiGraph(g)
            read.add_edges_from((v, f"{v} read") for v in rough)
            seen = {f"{v} read" if v in rough else v for v in given}
            left = {}
            for path, _, colliders in open_paths(read, t, y, seen):
                for v in rough & set(path) - colliders:
                    left.setdefault(v, set()).add(" ".join(path))
            found = effect.check_model([t, *given], coarse=rough).findings
            drawn = {f.variables[0]: f.path for f in found if f.code is Code.COARSE_INPUT}
            assert drawn.keys() == left.keys()
            for v, path in drawn.items():
                assert path.replace("-> ", "").replace("<- ", "") in left[v]


@pytest.mark.parametrize("seed", range(40))
def test_minimal_sets_match_a_full_search(seed):
    pick = random.Random(1000 + seed)
    names = [f"v{i}" for i in range(8)]
    arrows = [(a, b) for a, b in combinations(names, 2) if pick.random() < 0.35]
    order = pick.sample(names, len(names))
    effect = CausalGraph(arrows, variables=names, latent=order[:2]).total_effect(*order[2:4])
    valid = [set(c) for n in range(5) for c in combinations(order[4:], n) if effect.check(c).passed]
    assert {frozenset(s) for s in valid if not any(o < s for o in valid)} == set(effect.minimal_sets())
