"""A reader for DAGitty's text format.

It accepts directed graphs, and `<->` for a cause that two variables share and nobody measured. It refuses text that
DAGitty would read in a surprising way, such as a repeated arrow.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

import networkx as nx
from axiotypic.causal._graph import CausalGraph

_COMMENT = r"//[^\r\n]*|/\*.*?\*/"
_OUTSIDE = re.compile(rf"(?:[ \t\r\n]|{_COMMENT})*", re.DOTALL)
_INSIDE = re.compile(rf"(?:[ \t\r\n;]|{_COMMENT})*", re.DOTALL)
_BARE = re.compile(r"-?[A-Za-z0-9_.]+")
_QUOTED = re.compile(r'"((?:\\"|[^"\x00-\x1f\x7f])*)"')
_NUMBER = r" *-?(?:\d+\.?\d*|\.\d+) *"
_NEWLINE = re.compile(r"\r\n|\r|\n")
_ROLES = {"e": "treatments", "exposure": "treatments", "o": "outcomes", "outcome": "outcomes"}
_ROLES |= {"adjusted": "adjusted", "latent": "latent"}
_MAX_DEPTH = 64


class DagittyError(ValueError):
    """The text is not a directed acyclic graph that this reader supports."""

    def __init__(self, line: int, column: int, reason: str) -> None:
        super().__init__(f"Line {line}, column {column}. {reason}")
        self.line = line
        """The line of the fault, counting from one."""
        self.column = column
        """The character within the line, counting from one."""


@dataclass(frozen=True, slots=True)
class DagittyGraph:
    """A graph with the roles that its text gives to variables."""

    graph: CausalGraph
    treatments: tuple[str, ...]
    outcomes: tuple[str, ...]
    adjusted: tuple[str, ...]


def read_dagitty(text: str) -> DagittyGraph:
    """Read a graph in DAGitty's text format. Positions on the page are ignored.

    `a <-> b` becomes a latent variable named `cause of a and b`, with an arrow to each.
    """
    return _Reader(text).read()


class _Reader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.at = 0
        self.variables: dict[str, None] = {}
        self.arrows: dict[tuple[str, str], int] = {}
        self.shared: dict[frozenset[str], tuple[str, str, int]] = {}
        self.roles: dict[str, dict[str, None]] = {role: {} for role in _ROLES.values()}

    def fault(self, reason: str, at: int | None = None) -> DagittyError:
        before = _NEWLINE.split(self.text[: self.at if at is None else at])
        return DagittyError(len(before), len(before[-1]) + 1, reason)

    def skip(self, pattern: re.Pattern[str] = _INSIDE) -> None:
        if found := pattern.match(self.text, self.at):
            self.at = found.end()

    def take(self, token: str) -> bool:
        if not self.text.startswith(token, self.at):
            return False
        self.at += len(token)
        self.skip()
        return True

    def read(self) -> DagittyGraph:
        self.skip(_OUTSIDE)
        if not self.text.startswith("dag", self.at):
            raise self.fault("Expected a dag block.")
        self.at += len("dag")
        self.skip(_OUTSIDE)
        if not self.take("{"):
            raise self.fault("Expected '{'.")
        self.block(depth=0)
        if self.at != len(self.text):
            raise self.fault("Unexpected text after the dag block.")

        graph: nx.DiGraph[str] = nx.DiGraph(list(self.arrows))
        if not nx.is_directed_acyclic_graph(graph):
            last = max(self.arrows[a, b] for a, b in nx.find_cycle(graph))
            raise self.fault("The graph has a cycle.", last)
        roles = {role: tuple(v for v in self.variables if v in names) for role, names in self.roles.items()}
        arrows, latent = list(self.arrows), list(roles.pop("latent"))
        for a, b, at in self.shared.values():
            cause = f"cause of {a} and {b}"
            if cause in self.variables:
                raise self.fault(f"The name {cause!r} is needed for this shared cause.", at)
            if cause in latent:
                raise self.fault(f"The name {cause!r} would stand for two shared causes. Rename a variable.", at)
            arrows += [(cause, a), (cause, b)]
            latent.append(cause)
        return DagittyGraph(CausalGraph(arrows, variables=self.variables, latent=latent), **roles)

    def block(self, depth: int) -> dict[str, None]:
        """Read statements up to the closing brace, and return the variables they name."""
        if depth > _MAX_DEPTH:
            raise self.fault(f"Groups cannot nest more than {_MAX_DEPTH} levels deep.")
        members: dict[str, None] = {}
        left: dict[str, None] | None = None
        arrow, mark, chained = 0, "", False
        while True:
            if self.text.startswith("}", self.at):
                if left is not None:
                    raise self.fault("Expected a variable or a group after the arrow.")
                self.at += 1
                self.skip(_INSIDE if depth else _OUTSIDE)
                return members

            variable: str | None = None
            if self.take("{"):
                endpoint = self.block(depth + 1)
            else:
                start = self.at
                variable = self.name()
                if self.text.startswith("=", self.at):
                    if left is not None or variable != "bb":
                        raise self.fault("Only a bounding box can be assigned.", start)
                    self.coordinates(4)
                    continue
                if not variable.strip():
                    raise self.fault("A variable needs a name.", start)
                self.variables[variable] = None
                endpoint = {variable: None}
            members |= endpoint

            alone = left is None
            if left is None:
                chained = False
            else:
                chained |= self.connect(left, endpoint, mark, arrow)
                left = None

            if self.text.startswith("[", self.at):
                if variable is None and alone:
                    raise self.fault("A group cannot have properties.")
                self.take("[")
                self.properties(variable if alone else None, chained)
            elif self.text.startswith(("--", "<-@", "@"), self.at):
                raise self.fault("Only the arrows ->, <- and <-> are supported.")
            else:
                arrow = self.at
                if found := next((m for m in ("<->", "<-", "->") if self.take(m)), None):
                    left, mark = endpoint, found

    def connect(self, left: Iterable[str], right: dict[str, None], mark: str, at: int) -> bool:
        pairs = [(b, a) if mark == "<-" else (a, b) for a in left for b in right]
        for pair in pairs:
            if pair[0] == pair[1]:
                raise self.fault("An arrow must join two variables.", at)
            if mark == "<->":
                if frozenset(pair) in self.shared:
                    raise self.fault("The graph repeats an arrow.", at)
                self.shared[frozenset(pair)] = (*pair, at)
                continue
            if pair in self.arrows:
                raise self.fault("The graph repeats an arrow.", max(at, self.arrows[pair]))
            self.arrows[pair] = at
        return bool(pairs)

    def properties(self, variable: str | None, chained: bool) -> None:
        while not self.take("]"):
            start = self.at
            name = self.name()
            if name == "pos":
                if variable is None and not chained:
                    raise self.fault("The position of an arrow needs an arrow.", start)
                self.coordinates(2)
            elif variable is None:
                raise self.fault("An arrow can have only a position.", start)
            elif name in _ROLES:
                self.roles[_ROLES[name]][variable] = None
            else:
                raise self.fault("This property of a variable is not supported.", start)
            self.take(",")

    def coordinates(self, count: int) -> None:
        if not self.take("="):
            raise self.fault("Expected '='.")
        start = self.at
        if not re.fullmatch(",".join([_NUMBER] * count), self.quoted()):
            raise self.fault(f"Expected {count} numbers separated by commas.", start)

    def name(self) -> str:
        if self.text.startswith('"', self.at):
            return self.quoted()
        found = _BARE.match(self.text, self.at)
        if not found:
            raise self.fault("Expected a name.")
        self.at = found.end()
        self.skip()
        return found[0]

    def quoted(self) -> str:
        found = _QUOTED.match(self.text, self.at)
        if not found:
            raise self.fault("Expected text in double quotes, on one line.")
        self.at = found.end()
        self.skip()
        # Only a backslash before a quote is special. A doubled backslash stays doubled.
        return found[1].replace('\\"', '"')
