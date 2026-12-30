"""The causal graph that every check reads."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import networkx as nx

if TYPE_CHECKING:
    from axiotypic.causal._effect import TotalEffect


class CausalGraph:
    """A directed acyclic graph of named variables. A latent variable is one that nobody observed.

    An arrow means that the first variable can affect the second directly. The graph never changes. A method that
    alters it returns another graph.
    """

    __slots__ = ("_graph", "_latent", "_set_aside")

    def __init__(
        self,
        arrows: Iterable[tuple[str, str]] = (),
        *,
        variables: Iterable[str] = (),
        latent: Iterable[str] = (),
    ) -> None:
        graph: nx.DiGraph[str] = nx.DiGraph()
        graph.add_nodes_from(_names(variables, "variables"))
        graph.add_edges_from(arrows)
        hidden = frozenset(_names(latent, "latent"))
        graph.add_nodes_from(sorted(hidden - set(graph)))
        for name in graph:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"A variable needs a name, not {name!r}.")
        if not nx.is_directed_acyclic_graph(graph):
            cycle = [a for a, _ in nx.find_cycle(graph)]
            raise ValueError(f"The graph has a cycle: {' -> '.join([*cycle, cycle[0]])}.")
        self._graph = nx.freeze(graph)
        self._latent = hidden
        self._set_aside: tuple[str, ...] = ()

    @classmethod
    def from_dagitty(cls, text: str) -> CausalGraph:
        """Read a graph in DAGitty's text format. `read_dagitty` also returns the roles that the text gives."""
        from axiotypic.causal._dagitty import read_dagitty

        return read_dagitty(text).graph

    @classmethod
    def from_networkx(cls, graph: nx.DiGraph[Any], *, latent: Iterable[str] = ()) -> CausalGraph:
        """Copy the nodes and edges of a networkx graph, whose nodes must be strings."""
        return cls(graph.edges(), variables=graph.nodes(), latent=latent)

    @property
    def variables(self) -> tuple[str, ...]:
        """Every variable, in the order in which the graph first named it."""
        return tuple(self._graph)

    @property
    def latent(self) -> frozenset[str]:
        """The variables that nobody observed."""
        return self._latent

    @property
    def arrows(self) -> tuple[tuple[str, str], ...]:
        """Every arrow, as a pair from cause to effect."""
        return tuple(self._graph.edges())

    @property
    def set_aside(self) -> tuple[str, ...]:
        """The latent variables left out by `without_latent`. Every check on this graph names them."""
        return self._set_aside

    def to_networkx(self) -> nx.DiGraph[str]:
        """Return a copy that networkx can change."""
        return nx.DiGraph(self._graph)

    def total_effect(self, treatment: str, outcome: str) -> TotalEffect:
        """Ask about the total effect of one variable on another."""
        from axiotypic.causal._effect import TotalEffect

        return TotalEffect(self, treatment, outcome)

    def observing(self, columns: Iterable[str] | Mapping[str, str]) -> CausalGraph:
        """Treat every variable that a data set lacks as latent.

        Pass the column names of a data frame, or a mapping from column to variable when the names differ. Columns
        that are not in the graph are ignored. Use this to ask whether a published data set can answer a question.
        """
        held = set(columns.values()) if isinstance(columns, Mapping) else set(_names(columns, "columns"))
        return self._replace(self._graph, self._latent | (set(self._graph) - held), self._set_aside)

    def without_latent(self, *names: str) -> CausalGraph:
        """Leave out latent variables, on the assumption that they do not confound the question.

        No data can confirm the assumption, so each later check states it. Only a latent variable can be left out.
        """
        for name in names:
            if name not in self._latent:
                raise ValueError(f"{name!r} is not a latent variable of this graph.")
        rest: nx.DiGraph[str] = nx.DiGraph(self._graph)
        rest.remove_nodes_from(names)
        aside = (*self._set_aside, *(n for n in names if n not in self._set_aside))
        return self._replace(rest, self._latent - set(names), aside)

    def over_waves(
        self,
        waves: Sequence[str],
        *,
        fixed: Iterable[str] = (),
        lagged: Iterable[tuple[str, str]] = (),
        carry_over: bool = True,
    ) -> CausalGraph:
        """Repeat the graph at each wave of a longitudinal study.

        Each variable gets one copy per wave, named `variable_wave`, with the arrows of this graph between copies in
        the same wave. A `fixed` variable, such as the arm of a trial, keeps its name and has one copy.

        A `lagged` arrow runs from one wave to the next. From a fixed variable, it reaches every wave but the first, as
        for an intervention that starts after baseline. With `carry_over`, each repeated variable also affects its own
        next copy.
        """
        if isinstance(waves, str) or len(set(waves)) != len(waves) or not waves:
            raise ValueError("Give a sequence of distinct wave names.")
        single, across = set(_names(fixed, "fixed")), list(lagged)
        for name in [*single, *(n for arrow in across for n in arrow)]:
            self._require(name)
        for a, b in [*self.arrows, *across]:
            if b in single and a not in single:
                raise ValueError(f"{b!r} is fixed, so {a!r}, which varies by wave, cannot affect it.")

        def at(name: str, wave: str) -> str:
            return name if name in single else f"{name}_{wave}"

        names = list(dict.fromkeys(at(v, w) for w in waves for v in self._graph))
        if len(names) != len(single) + len(waves) * (len(self._graph) - len(single)):
            raise ValueError("Two variables would share a name. Choose other wave names.")
        arrows = [(at(a, w), at(b, w)) for w in waves for a, b in self.arrows]
        steps = [*across, *((v, v) for v in self._graph if carry_over and v not in single)]
        arrows += [(at(a, w), at(b, later)) for w, later in pairwise(waves) for a, b in steps]
        graph: nx.DiGraph[str] = nx.DiGraph()
        graph.add_nodes_from(names)
        graph.add_edges_from(arrows)
        return self._replace(graph, {at(v, w) for w in waves for v in self._latent}, self._set_aside)

    def _require(self, name: str) -> str:
        if name not in self._graph:
            raise ValueError(f"{name!r} is not a variable of this graph.")
        return name

    @staticmethod
    def _replace(graph: nx.DiGraph[str], latent: Iterable[str], set_aside: tuple[str, ...]) -> CausalGraph:
        copy = CausalGraph(graph.edges(), variables=graph.nodes(), latent=latent)
        copy._set_aside = set_aside
        return copy

    def __contains__(self, name: object) -> bool:
        return name in self._graph

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CausalGraph):
            return NotImplemented
        return (
            set(self.variables) == set(other.variables)
            and set(self.arrows) == set(other.arrows)
            and self._latent == other._latent
            and set(self._set_aside) == set(other._set_aside)
        )

    def __hash__(self) -> int:
        return hash((frozenset(self.variables), frozenset(self.arrows), self._latent, frozenset(self._set_aside)))

    def __repr__(self) -> str:
        return f"<CausalGraph: {len(self._graph)} variables, {len(self._latent)} latent, {len(self.arrows)} arrows>"


def _names(values: Iterable[str], argument: str) -> list[str]:
    # A single string is iterable, so it would silently become one variable per letter.
    if isinstance(values, str):
        raise TypeError(f"{argument} takes several names, not the single string {values!r}.")
    return list(values)
