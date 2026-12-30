"""The total effect of one variable on another, and which variables a model of it should adjust for."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from itertools import combinations, pairwise

import networkx as nx
from axiotypic.causal._check import Check, Code, Finding
from axiotypic.causal._graph import CausalGraph, _names


class TotalEffect:
    """A question about the total effect of a treatment on an outcome, through every path that carries it.

    The checks apply the adjustment criterion of Shpitser, VanderWeele and Robins (https://arxiv.org/abs/1203.3515).
    """

    def __init__(self, graph: CausalGraph, treatment: str, outcome: str) -> None:
        if graph._require(treatment) == graph._require(outcome):
            raise ValueError("The treatment and the outcome must differ.")
        self.graph = graph
        self.treatment = treatment
        self.outcome = outcome

        g = self._g = graph._graph
        after, before = nx.descendants(g, treatment), nx.ancestors(g, outcome)
        self._mediators: set[str] = after & before
        self._after_treatment: set[str] = after
        # Without a causal path, a model can need even a descendant of the outcome.
        self._after_outcome: set[str] = nx.descendants(g, outcome) if outcome in after else set()
        self._after_mediator: set[str] = {d for m in self._mediators for d in nx.descendants(g, m)} - {outcome}
        self._forbidden = self._mediators | self._after_outcome | self._after_mediator

        # The proper back-door graph lacks the first arrow of every causal path, so any link left is not causal.
        self._back_door: nx.DiGraph[str] = nx.DiGraph(g)
        self._back_door.remove_edges_from([(treatment, c) for c in g[treatment] if c == outcome or c in before])

    def check(self, adjustment: Iterable[str] = ()) -> Check:
        """Check whether adjusting for exactly these variables gives the total effect."""
        given = set(_names(adjustment, "adjustment"))
        for name in given:
            self.graph._require(name)
        if given & {self.treatment, self.outcome}:
            raise ValueError("Adjust for variables other than the treatment and the outcome.")

        findings = self._endpoint_findings()
        if not any(f.code is Code.LATENT_ENDPOINT for f in findings):
            findings += self._input_findings(given)
            findings += self._path_findings(given)
        return self._report(given, findings)

    def minimal_sets(self) -> Iterator[frozenset[str]]:
        """Yield each set of observed variables that is enough, and from which nothing can be left out.

        One empty set means that no adjustment is needed. No set at all means that adjustment cannot answer the
        question. A large graph can have very many sets, so take only as many as you need.
        """
        if self._endpoint_is_latent:
            return
        moral = self._eligible_links()
        t, y = self.treatment, self.outcome
        if moral.has_edge(t, y):
            return
        if not nx.has_path(moral, t, y):
            yield frozenset()
            return

        # Start from the set closest to the treatment and push it toward the outcome, one variable at a time
        # (Shen and Liang 1997, https://doi.org/10.1016/S0304-3975(97)83809-1).
        first = self._nearest_set(moral, {t})
        seen, waiting = {first}, deque([first])
        while waiting:
            found = waiting.popleft()
            yield found
            near = nx.node_connected_component(moral.subgraph(set(moral) - found), t)
            for name in self._in_order(found):
                if not moral.has_edge(name, y):
                    following = self._nearest_set(moral, near | {name})
                    if following not in seen:
                        seen.add(following)
                        waiting.append(following)

    def optimal_set(self) -> frozenset[str] | None:
        """Return the valid set that gives the most precise estimate in a linear model, if the graph settles it.

        The result is None when a variable in that set is latent, or when the graph has no causal path
        (Henckel, Perković and Maathuis 2022, https://doi.org/10.1111/rssb.12451).
        """
        if self.outcome not in self._after_treatment:
            return None
        parents = {p for n in self._mediators | {self.outcome} for p in self._g.predecessors(n)}
        best = frozenset(parents - self._forbidden - {self.treatment})
        return best if self.check(best).passed else None

    def check_model(
        self,
        inputs: Iterable[str] | Mapping[str, str],
        *,
        declared: Iterable[str] | None = None,
        coarse: Iterable[str] = (),
        other: Iterable[str] = (),
    ) -> Check:
        """Check the inputs that a model really has, the treatment included.

        Args:
            inputs: The name of each input. When a name differs from the graph's, give a mapping from input to variable.
                Take the names from the fitted model, not from the plan for it. Several inputs can share a variable.
            declared: The variables that the plan said to adjust for. The check fails if the model differs.
            coarse: Inputs that hold a variable only roughly, such as age in bands. Differences within a band can still
                confound the effect, so the check says where that matters.
            other: Inputs that are deliberately not in the graph, such as the index of a child. The check lists them.

        """
        names = dict(inputs) if isinstance(inputs, Mapping) else {n: n for n in _names(inputs, "inputs")}
        aside, rough = set(_names(other, "other")), set(_names(coarse, "coarse"))
        for name in aside | rough:
            if name not in names:
                raise ValueError(f"{name!r} is not an input of the model.")
        known = {i: v for i, v in names.items() if i not in aside and v in self.graph}
        given = set(known.values()) - {self.treatment, self.outcome}

        findings: list[Finding] = []
        if unknown := [i for i in names if i not in aside and i not in known]:
            message = f"The graph has no variable for {', '.join(unknown)}. Map each input, or list it in 'other'."
            findings.append(Finding(Code.UNKNOWN_INPUT, tuple(unknown), message))
        if self.treatment not in known.values():
            message = f"No input holds the treatment, {self.treatment}."
            findings.append(Finding(Code.TREATMENT_ABSENT, (self.treatment,), message))
        if self.outcome in known.values():
            message = (
                f"An input holds the outcome, {self.outcome}. If it is an earlier measurement, give it a variable."
            )
            findings.append(Finding(Code.OUTCOME_INPUT, (self.outcome,), message))
        if declared is not None and (finding := self._mismatch(given, set(_names(declared, "declared")))):
            findings.append(finding)

        findings += self.check(given).findings
        exact = {v for i, v in known.items() if i not in rough}
        findings += self._coarse_findings(given, given - exact)
        return self._report(given, findings, tuple(i for i in names if i in aside))

    @property
    def _endpoint_is_latent(self) -> bool:
        return not self.graph.latent.isdisjoint((self.treatment, self.outcome))

    def _endpoint_findings(self) -> list[Finding]:
        findings = [
            Finding(Code.LATENT_ENDPOINT, (end,), f"Nobody observed {end}, so no model can compare it directly.")
            for end in (self.treatment, self.outcome)
            if end in self.graph.latent
        ]
        if not findings and self.outcome not in self._after_treatment:
            message = f"The graph has no path from {self.treatment} to {self.outcome}, so it implies no effect."
            findings.append(Finding(Code.NO_CAUSAL_PATH, (self.treatment, self.outcome), message))
        return findings

    def _input_findings(self, given: set[str]) -> Iterator[Finding]:
        for v in self._in_order(given):
            if v in self.graph.latent:
                yield Finding(Code.LATENT_INPUT, (v,), f"Nobody observed {v}. Adjust for observed variables instead.")
            elif v in self._mediators:
                path = self._causal_path(self.treatment, v) + self._causal_path(v, self.outcome)[1:]
                message = f"{v} carries part of the effect. Adjusting for it removes that part."
                yield Finding(Code.BLOCKED_CAUSAL_PATH, (v,), message, self._draw(path))
            elif v in self._after_outcome:
                path = self._causal_path(self.outcome, v)
                message = f"{self.outcome} affects {v}. Adjusting for it distorts the effect."
                yield Finding(Code.OUTCOME_DESCENDANT, (v,), message, self._draw(path))
            elif v in self._after_mediator:
                source = next(m for m in self._in_order(self._mediators) if nx.has_path(self._g, m, v))
                message = f"{source} carries part of the effect and affects {v}. Adjusting for {v} removes some of it."
                yield Finding(Code.MEDIATOR_DESCENDANT, (v,), message, self._draw(self._causal_path(source, v)))

    def _path_findings(self, given: set[str]) -> Iterator[Finding]:
        linked = not nx.is_d_separator(self._back_door, {self.treatment}, {self.outcome}, given)
        opened = self._opened_colliders(given) if linked or given & self._forbidden else {}

        if linked and (path := self._shared_cause_path(given)):
            usable = [v for v in path[1:-1] if v not in self._forbidden and v not in self.graph.latent]
            advice = (
                f"Consider adjusting for {' or '.join(usable)}." if usable else "No observed variable can block it."
            )
            message = f"A shared cause links {self.treatment} and {self.outcome}. {advice}"
            yield Finding(Code.OPEN_BACK_DOOR, tuple(usable), message, self._draw(path))

        openers = {c: self._in_order(given & ({c} | nx.descendants(self._g, c))) for c in opened}
        if opened:
            collider, path = next(iter(opened.items()))
            names = " and ".join(openers[collider])
            message = f"Adjusting for {names} links the causes of {collider}. Leave it out, or block the new path."
            yield Finding(Code.OPENED_COLLIDER, openers[collider], message, self._draw(path))

        harmless = given & self._after_treatment - self._forbidden - self.graph.latent
        for v in self._in_order(harmless - {o for names in openers.values() for o in names}):
            message = f"{self.treatment} affects {v}. This is harmless in this graph, but check that it is needed."
            yield Finding(Code.TREATMENT_DESCENDANT, (v,), message)

    def _mismatch(self, given: set[str], declared: set[str]) -> Finding | None:
        missing, extra = self._in_order(declared - given), self._in_order(given - declared)
        missing = (*missing, *sorted(declared - given - set(self.graph.variables)))
        if not missing and not extra:
            return None
        parts = [f"lacks {', '.join(missing)}"] * bool(missing) + [f"adds {', '.join(extra)}"] * bool(extra)
        return Finding(
            Code.SET_MISMATCH, (*missing, *extra), f"Compared with the plan, the model {' and '.join(parts)}."
        )

    def _coarse_findings(self, given: set[str], rough: set[str]) -> Iterator[Finding]:
        for v in self._in_order(rough):
            if not self._endpoint_is_latent and (path := self._path_left_open(v, given, given - rough)):
                message = (
                    f"The model holds {v} only roughly, so differences that it does not record can still confound."
                )
                yield Finding(Code.COARSE_INPUT, (v,), message, self._draw(path))

    def _shared_cause_path(self, given: set[str]) -> list[str] | None:
        """Find a shortest open path without a collider: up from the treatment, then down to the outcome."""
        g, start = self._back_door, (self.treatment, False)
        previous: dict[tuple[str, bool], tuple[str, bool] | None] = {start: None}
        waiting = deque([start])
        while waiting:
            state = waiting.popleft()
            name, down = state
            if name == self.outcome:
                path: list[str] = []
                step: tuple[str, bool] | None = state
                while step:
                    path.append(step[0])
                    step = previous[step]
                return path[::-1]
            ups = [] if down else [(p, False) for p in g.predecessors(name)]
            for following in [*ups, *((c, True) for c in g.successors(name))]:
                if following not in previous and following[0] not in given:
                    previous[following] = state
                    waiting.append(following)
        return None

    def _opened_colliders(self, given: set[str]) -> dict[str, list[str]]:
        """Find each collider that adjustment opens on a path between treatment and outcome, with such a path.

        A path must not visit a variable twice. So look for two routes into the collider, one from each end, that
        share no variable.
        """
        g, ends = self._g, (self.treatment, self.outcome)
        marked = given.union(*(nx.ancestors(g, v) for v in given))
        moves: nx.DiGraph[str] = nx.DiGraph()
        for name in g:
            moves.add_edges_from((name, p) for p in g.predecessors(name) if p not in given and p not in ends)
            if name not in given:
                moves.add_edges_from((name, c) for c in g.successors(name) if c in marked and c not in ends)
        both = ""  # A variable cannot have an empty name, so this start for the two routes is unique.
        moves.add_edges_from((both, end) for end in ends)

        opened: dict[str, list[str]] = {}
        for collider in self._in_order(marked - set(ends)):
            if collider not in moves or sum(p not in given for p in g.predecessors(collider)) < 2:
                continue
            # Both routes must arrive along an arrow into the collider, so leave out the steps from its own effects.
            into = nx.restricted_view(moves, [], [(c, collider) for c in g.successors(collider)])
            try:
                routes = {r[1]: r[1:] for r in nx.node_disjoint_paths(into, both, collider)}
            except nx.NetworkXNoPath:
                continue
            if len(routes) == len(ends):
                opened[collider] = [*routes[self.treatment], *routes[self.outcome][-2::-1]]
        return opened

    def _path_left_open(self, rough: str, given: set[str], exact: set[str]) -> list[str] | None:
        """Find an open path that an exact value of `rough` would block.

        A rough value blocks nothing, but it opens a collider as an exact one does. So look for two routes from `rough`,
        one to each end, that share no variable. At most one can start against an arrow, or `rough` would be a collider.

        Call a variable marked if it is adjusted for or affects one that is. A route can turn upwards only at a marked
        variable, which is a collider that adjustment opens. Every variable that it reaches going up is marked too, so
        a step never depends on the one before it.
        """
        g, ends = self._back_door, (self.treatment, self.outcome)
        marked = given.union(*(nx.ancestors(g, v) for v in given))
        up, both = " ", ""  # No variable has a blank name, so these extra steps are unique.
        moves: nx.DiGraph[str] = nx.DiGraph([(rough, up), *((end, both) for end in ends)])
        for name in (n for n in g if n not in ends):
            if name in marked:
                start = up if name == rough else name
                moves.add_edges_from((start, p) for p in g.predecessors(name) if p not in exact)
            if name not in exact:
                moves.add_edges_from((name, c) for c in g.successors(name))
        try:
            found = [[n for n in r if n not in (up, both)] for r in nx.node_disjoint_paths(moves, rough, both)]
        except nx.NetworkXNoPath:
            return None
        routes = {r[-1]: r for r in found}
        return [*routes[self.treatment][::-1], *routes[self.outcome][1:]] if len(routes) == len(ends) else None

    def _eligible_links(self) -> nx.Graph[str]:
        """Link the relevant variables so that a valid set is one that separates the endpoints.

        This is the moral graph of the endpoints and their ancestors. A variable that no set may contain is replaced
        by links between all its neighbors, because nothing can block a path there.
        """
        g, ends = self._back_door, {self.treatment, self.outcome}
        moral = nx.moral_graph(g.subgraph(ends.union(*(nx.ancestors(g, e) for e in ends))))
        for name in [n for n in moral if n not in ends and (n in self._forbidden or n in self.graph.latent)]:
            moral.add_edges_from(combinations(list(moral[name]), 2))
            moral.remove_node(name)
        return moral

    def _nearest_set(self, moral: nx.Graph[str], core: set[str]) -> frozenset[str]:
        around = core.union(*(moral[n] for n in core))
        far = nx.node_connected_component(moral.subgraph(set(moral) - around), self.outcome)
        return frozenset({n for f in far for n in moral[f]} - far)

    def _causal_path(self, start: str, end: str) -> list[str]:
        return nx.shortest_path(self._g, start, end)

    def _draw(self, path: Sequence[str]) -> str:
        steps = (f" {'->' if self._g.has_edge(a, b) else '<-'} {b}" for a, b in pairwise(path))
        return path[0] + "".join(steps)

    def _in_order(self, names: Iterable[str]) -> tuple[str, ...]:
        chosen = set(names)
        return tuple(v for v in self._g if v in chosen)

    def _report(self, given: set[str], findings: Iterable[Finding], other: tuple[str, ...] = ()) -> Check:
        adjustment = self._in_order(given)
        return Check(self.treatment, self.outcome, adjustment, tuple(findings), self.graph.set_aside, other)

    def __repr__(self) -> str:
        return f"<TotalEffect: {self.treatment} on {self.outcome}>"
