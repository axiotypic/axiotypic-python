"""Check a model against a causal graph before fitting it."""

from axiotypic.causal._check import CausalCheckError, Check, Code, Finding
from axiotypic.causal._dagitty import DagittyError, DagittyGraph, read_dagitty
from axiotypic.causal._effect import TotalEffect
from axiotypic.causal._graph import CausalGraph

__all__ = [
    "CausalCheckError",
    "CausalGraph",
    "Check",
    "Code",
    "DagittyError",
    "DagittyGraph",
    "Finding",
    "TotalEffect",
    "read_dagitty",
]
