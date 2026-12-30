"""Read the inputs of a PyMC model, and calculate a treatment effect from it.

This module needs the `pymc` extra.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pymc as pm
import xarray as xr
from pymc.distributions.moments import mean
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Constant, Variable
from pytensor.graph.traversal import ancestors
from pytensor.tensor.subtensor import AdvancedSubtensor

type _Array = npt.NDArray[Any]

# How far apart two columns can be and still count as equal, as a share of their size. This allows for float32.
_TOLERANCE = 1e-6


def model_inputs(model: pm.Model, outcome: str) -> tuple[str, ...]:
    """Name each `pm.Data` container that the outcome depends on, directly or through a parameter.

    `outcome` is the name of an observed variable. A container that the model holds but never uses for this outcome is
    left out, so a covariate that was prepared and then dropped does not appear.

    PyMC gives no name to an array used without `pm.Data`. A warning says so if one has a row for each observation,
    because the check would then miss an input.
    """
    return _named_inputs(model, outcome)


def average_effect(
    model: pm.Model,
    outcome: str,
    treatment: str,
    posterior: xr.Dataset | xr.DataTree,
    *,
    low: float = 0,
    high: float = 1,
    rows: npt.ArrayLike | None = None,
    columns: Mapping[str, Callable[[_Array], npt.ArrayLike]] | None = None,
    fixed: Collection[str] = (),
) -> xr.DataArray:
    """Average the change in the expected outcome when the treatment goes from `low` to `high`.

    The answer has one effect for each draw, in the units of the outcome. It averages over every row, or over the ones
    that `rows` chooses, as a mask or as positions. Every other input keeps its observed values, and the `held_fixed`
    attribute of the answer lists them.

    A model can hold an input that was calculated from the treatment, such as an interaction. Setting the treatment
    alone would leave it as it was and give a wrong effect. So this raises `ValueError` if an input looks like that:

    - `columns` says how to calculate each one from the treatment, such as `{"dose_age": lambda dose: dose * age}`. It
      must give the values that the model was fitted to.
    - `fixed` names an input that only looks as if it depends on the treatment.

    PyMC cannot tell that such an input depends on the treatment, so this compares their values, and it can miss one.
    An interaction that the model itself multiplies needs no check.
    """
    inputs = _named_inputs(model, outcome)
    columns = dict(columns or {})
    if treatment not in inputs:
        raise ValueError(f"{treatment!r} is not a pm.Data input of {outcome}. Choose from {', '.join(inputs)}.")
    for name in (*columns, *fixed):
        if name not in inputs or name == treatment:
            raise ValueError(f"{name!r} is not another pm.Data input of {outcome}.")
    _refuse_if_left_behind(model, outcome, treatment, described=columns, fixed=fixed)

    observed = np.asarray(model[treatment].get_value())
    settings = [_like(observed, np.full(observed.shape, value), treatment) for value in (low, high)]
    changes = [{treatment: setting} for setting in settings]
    for name, column in columns.items():
        fitted = np.asarray(model[name].get_value())
        if not _same(np.asarray(column(observed)), fitted):
            raise ValueError(f"The function for {name!r} does not give the values that the model was fitted to.")
        for setting, change in zip(settings, changes, strict=True):
            change[name] = _like(fitted, column(setting), name)
            _refuse_if_rows_mix(name, column, observed, setting, fitted, change[name])
    chosen = slice(None) if rows is None else _positions(rows, _rows(model.rvs_to_values[model[outcome]]))

    if isinstance(posterior, xr.DataTree):
        posterior = (posterior["posterior"] if "posterior" in posterior.children else posterior).to_dataset()
    averages = []
    for change in changes:
        with pm.do(model, change) as changed:
            average = pm.Deterministic("average_expected_outcome", mean(changed[outcome])[chosen].mean())
            draws = pm.compute_deterministics(posterior, var_names=[average.name], progressbar=False)
        averages.append(xr.DataArray(draws[average.name]))
    effect = (averages[1] - averages[0]).rename("effect")
    return effect.assign_attrs(held_fixed=[name for name in inputs if name != treatment and name not in columns])


def _named_inputs(model: pm.Model, outcome: str) -> tuple[str, ...]:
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
            stacklevel=3,  # where the caller used this module
        )
    return tuple(data.name for data in model.data_vars if data in reached)


@dataclass(frozen=True)
class _Input:
    """An array that the outcome depends on, with a row for each observation and a list of columns."""

    name: str | None
    columns: list[npt.NDArray[np.float64]]
    only_picks: bool
    """Whether the model only uses it to pick a parameter, such as the effect of a child."""


def _refuse_if_left_behind(
    model: pm.Model, outcome: str, treatment: str, *, described: Collection[str], fixed: Collection[str]
) -> None:
    """Raise if setting the treatment would leave an input that looks as if it was calculated from it."""
    inputs = list(_inputs_by_row(model, outcome))
    treatments = [column for entry in inputs if entry.name == treatment for column in entry.columns]
    if len(treatments) != 1:
        raise ValueError(f"{treatment} needs one value for each row of {outcome}, to compare the other inputs with it.")
    t = treatments[0]
    if np.ptp(t) == 0:
        raise ValueError(f"{treatment} has the same value in every row, so the model says nothing about its effect.")

    others = [entry for entry in inputs if entry.name != treatment and entry.name not in described]
    found = []
    for entry in others:
        if entry.name in fixed:
            continue
        label = "an array with no name" if entry.name is None else repr(entry.name)
        if len(entry.columns) > 1:
            label = f"a column of {label}"
        for column in entry.columns:
            partners = ((o.name, x) for o in others for x in o.columns if x is not column)
            reason = _reason(column, t, treatment, partners, only_picks=entry.only_picks)
            if reason:
                found.append(f"- {label} {reason}")
                break
    if found:
        raise ValueError(
            f"Setting {treatment} would leave these inputs as they were, but they seem to depend on it:\n"
            + "\n".join(found)
            + "\nSay in `columns` how to calculate each one, or name it in `fixed` if it does not really depend on it. "
            "Wrap an array with no name in pm.Data first."
        )


def _reason(
    d: npt.NDArray[np.float64],
    t: npt.NDArray[np.float64],
    treatment: str,
    partners: Iterator[tuple[str | None, npt.NDArray[np.float64]]],
    *,
    only_picks: bool,
) -> str | None:
    """Say why a column looks as if it was calculated from the treatment, or return None."""
    if np.ptp(d) == 0:
        return None
    if _combines(d, t, t**2, t**3):
        return f"is calculated from {treatment}"
    for name, x in partners:
        if _combines(d, x, t, t * x) and not _combines(d, x):
            return f"is a product of {treatment} and {name or 'another array'}"
    levels = np.unique(t)
    if len(levels) == 2 and not only_picks:
        for level in levels:
            here = d[t == level]
            if len(here) > 1 and np.ptp(here) == 0:
                return f"varies at only one value of {treatment}"
    return None


def _combines(d: npt.NDArray[np.float64], *terms: npt.NDArray[np.float64]) -> bool:
    """Whether a column is a constant plus a multiple of each term, apart from rounding.

    It tries about 1,000 rows first, because nearly every column fails there.
    """
    matrix = np.column_stack([np.ones_like(d), *terms])
    for step in (max(1, len(d) // 1000), 1):
        some, target = matrix[::step], d[::step]
        rest = target - some @ np.linalg.lstsq(some, target)[0]
        if np.abs(rest).max() > _TOLERANCE:
            return False
    return True


def _inputs_by_row(model: pm.Model, outcome: str) -> Iterator[_Input]:
    """List the arrays that the outcome depends on, each with a row for each observation.

    An array with one value for each child, say, is spread over the rows by the index that the model uses for it.
    """
    rows = _rows(model.rvs_to_values[model[outcome]])
    reached = list(ancestors([model[outcome]]))
    nodes = {v.owner for v in reached if v.owner is not None}
    named = set(model.data_vars)
    for array in reached:
        value = _value(array)
        if value is None or value.ndim == 0 or value.dtype.kind not in "biuf":
            continue
        uses = [node for node in nodes if any(i is array for i in node.inputs)]
        picks = [isinstance(node.op, AdvancedSubtensor) and node.inputs[0] is not array for node in uses]
        if value.ndim == 1:
            for node in uses:
                if not isinstance(node.op, AdvancedSubtensor) or node.inputs[0] is not array:
                    continue
                index = _value(node.inputs[1])
                if index is not None and index.shape == (rows,) and index.dtype.kind in "iu":
                    value = value[index]
                    break
        if len(value) == rows:
            columns = [_standardize(column) for column in value.reshape(rows, -1).T]
            yield _Input(array.name if array in named else None, columns, only_picks=all(picks))


def _standardize(column: _Array) -> npt.NDArray[np.float64]:
    centered = np.asarray(column, dtype=np.float64) - np.mean(column, dtype=np.float64)
    return centered / (np.abs(centered).max() or 1)


def _same(values: _Array, fitted: _Array) -> bool:
    if values.shape != fitted.shape:
        return False
    return bool(np.abs(values - fitted).max(initial=0) <= _TOLERANCE * np.abs(fitted).max(initial=0))


def _like(fitted: _Array, values: npt.ArrayLike, name: str) -> _Array:
    """Give new values the type of the ones that the model was fitted to."""
    values = np.asarray(values)
    if values.shape != fitted.shape:
        raise ValueError(f"The function for {name!r} gives a different shape when every row has the same treatment.")
    typed = values.astype(fitted.dtype)
    if fitted.dtype.kind in "biu" and (typed != values).any():
        raise ValueError(f"{name!r} holds the type {fitted.dtype}, which cannot hold the new values.")
    return typed


def _refuse_if_rows_mix(
    name: str,
    column: Callable[[_Array], npt.ArrayLike],
    observed: _Array,
    setting: _Array,
    fitted: _Array,
    changed: _Array,
) -> None:
    """Raise if the value of one row depends on the treatment of another, as it does with `t - t.mean()`.

    Set the treatment in every other row. Then each row has either its fitted value or its new one.
    """
    half = np.arange(len(observed)).reshape(-1, *[1] * (observed.ndim - 1)) % 2 == 0
    mixed = np.asarray(column(np.where(half, setting, observed)))
    distance = np.minimum(np.abs(mixed - fitted), np.abs(mixed - changed)).max(initial=0)
    if not distance <= _TOLERANCE * max(np.abs(fitted).max(initial=0), np.abs(changed).max(initial=0)):
        raise ValueError(
            f"The function for {name!r} gives a row another value when the treatment of other rows changes. "
            "Calculate a mean or a scale from the observed treatment once, outside the function."
        )


def _positions(rows: npt.ArrayLike, count: int) -> _Array:
    """Turn a mask or a list of positions into positions, and check that they fit the outcome."""
    chosen = np.asarray(rows)
    if chosen.dtype == bool:
        if chosen.shape != (count,):
            raise ValueError(f"The mask in `rows` needs {count} values, one for each row of the outcome.")
        chosen = np.flatnonzero(chosen)
    if chosen.ndim != 1 or chosen.size == 0:
        raise ValueError("`rows` must choose at least one row.")
    if chosen.dtype.kind not in "iu" or chosen.min() < 0 or chosen.max() >= count:
        raise ValueError(f"`rows` must be a mask, or positions from 0 to {count - 1}.")
    return chosen


def _value(variable: Variable[Any, Any]) -> _Array | None:
    """Return an array that the model holds, or None for anything else."""
    if isinstance(variable, SharedVariable):
        value = variable.get_value(borrow=True)
    else:
        value = variable.data if isinstance(variable, Constant) else None
    return value if isinstance(value, np.ndarray) else None


def _rows(variable: Variable[Any, Any]) -> int:
    """Count the rows of an array that the model holds, or return zero for anything else."""
    value = _value(variable)
    return 0 if value is None or value.ndim == 0 else len(value)
