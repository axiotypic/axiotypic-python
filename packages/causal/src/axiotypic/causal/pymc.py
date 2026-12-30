"""Read the inputs of a PyMC model, to check what the model really adjusts for.

This module needs the `pymc` extra.
"""

from __future__ import annotations

import warnings
from typing import Any

import pymc as pm
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Constant, Variable
from pytensor.graph.traversal import ancestors


def model_inputs(model: pm.Model, outcome: str) -> tuple[str, ...]:
    """Name each `pm.Data` container that the outcome depends on, directly or through a parameter.

    `outcome` is the name of an observed variable. A container that the model holds but never uses for this outcome is
    left out, so a covariate that was prepared and then dropped does not appear.

    PyMC gives no name to an array used without `pm.Data`. A warning says so if one has a row for each observation,
    because the check would then miss an input.
    """
    observed = {rv.name: rv for rv in model.observed_RVs}
    if outcome not in observed:
        raise ValueError(f"{outcome!r} is not an observed variable of the model. Choose from {', '.join(observed)}.")
    reached = set(ancestors([observed[outcome]]))
    rows = _rows(model.rvs_to_values[observed[outcome]])
    unnamed = [n for n in reached if isinstance(n, Constant) and _rows(n) == rows]
    if unnamed and rows > 1:
        warnings.warn(
            f"{outcome} depends on {len(unnamed)} array(s) with one row per observation and no name. "
            "Wrap each in pm.Data, or a check of these inputs is incomplete.",
            stacklevel=2,
        )
    return tuple(data.name for data in model.data_vars if data in reached)


def _rows(variable: Variable[Any, Any]) -> int:
    """Count the rows of an array that the model holds, or return zero for anything else."""
    if isinstance(variable, SharedVariable):
        value = variable.get_value(borrow=True)
    else:
        value = variable.data if isinstance(variable, Constant) else None
    shape = getattr(value, "shape", ())
    return int(shape[0]) if shape else 0
