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
from pytensor import tensor as pt
from pytensor.compile.sharedvalue import SharedVariable
from pytensor.graph.basic import Constant, Variable
from pytensor.graph.traversal import ancestors, walk
from pytensor.tensor.shape import Shape, Shape_i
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

    It also raises `ValueError` if the treatment changes another random variable that the outcome depends on, or if the
    outcome of one row depends on the treatment of other rows.
    """
    inputs = _named_inputs(model, outcome)
    columns = dict(columns or {})
    if treatment not in inputs:
        raise ValueError(f"{treatment!r} is not a pm.Data input of {outcome}. Choose from {', '.join(inputs)}.")
    for name in (*columns, *fixed):
        if name not in inputs or name == treatment:
            raise ValueError(f"{name!r} is not another pm.Data input of {outcome}.")
    covariates = _observed_covariates(model, outcome, treatment, columns)
    by_row = list(_inputs_by_row(model, outcome))
    treated = next((entry for entry in by_row if entry.name == treatment), None)
    if treated is None or len(treated.columns) != 1:
        raise ValueError(f"{treatment} needs one value for each row of {outcome}, to compare the other inputs with it.")
    _refuse_if_left_behind(
        treatment, treated.columns[0], [e for e in by_row if e is not treated and e.name not in columns], fixed
    )

    observed = np.asarray(model[treatment].get_value())
    for name, column in columns.items():
        if not _same(np.asarray(column(observed)), np.asarray(model[name].get_value())):
            raise ValueError(f"The function for {name!r} does not give the values that the model was fitted to.")
    low_everywhere, high_everywhere = (_like(observed, np.full(observed.shape, v), treatment) for v in (low, high))
    # A third setting treats half of the rows, to find out whether a row depends on the treatment of others. The half is
    # random, because an alternating one could treat every row of a child alike.
    half = np.random.default_rng(0).permutation(len(observed)) % 2 == 0
    mixed = np.where(half.reshape(-1, *[1] * (observed.ndim - 1)), high_everywhere, low_everywhere)
    changes = []
    for setting in (low_everywhere, high_everywhere, mixed):
        changes.append({**covariates, treatment: setting})
        for name, column in columns.items():
            changes[-1][name] = _like(np.asarray(model[name].get_value()), column(setting), name)
    chosen = slice(None) if rows is None else _positions(rows, _rows(model.rvs_to_values[model[outcome]]))
    treated_rows, other_rows = np.flatnonzero(half[treated.index]), np.flatnonzero(~half[treated.index])

    if isinstance(posterior, xr.DataTree):
        posterior = (posterior["posterior"] if "posterior" in posterior.children else posterior).to_dataset()
    results = []
    for change in changes:
        with pm.do(model, change) as changed:
            expected = mean(changed[outcome])
            parts = [expected[chosen].mean(), expected[treated_rows].sum(), expected[other_rows].sum()]
            summary = pm.Deterministic("average_expected_outcome", pt.stack(parts))
            draws = pm.compute_deterministics(posterior, var_names=[summary.name], progressbar=False)
        results.append(xr.DataArray(draws[summary.name]))
    lows, highs, mixtures = (result.values for result in results)
    _refuse_if_rows_mix(treatment, mixtures[..., 1:], np.stack([highs[..., 1], lows[..., 2]], axis=-1))
    effect = (results[1] - results[0]).isel({results[0].dims[-1]: 0}, drop=True).rename("effect")
    held = [name for name in inputs if name != treatment and name not in columns]
    return effect.assign_attrs(held_fixed=[*held, *covariates])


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
    index: npt.NDArray[np.intp]
    """The row of the array that each observation uses."""
    columns: list[npt.NDArray[np.float64]]
    only_picks: bool
    """Whether the model only uses it to pick a parameter, such as the effect of a child."""


def _observed_covariates(
    model: pm.Model, outcome: str, treatment: str, columns: Collection[str]
) -> dict[str, Variable[Any, Any]]:
    """Find the other observed variables that the outcome depends on, and their values.

    PyMC would draw new values for them. Raise if the treatment changes one of them, or a variable that the draws hold,
    because its values would not follow the treatment.
    """

    def inputs_except_shapes(variable: Variable[Any, Any]) -> list[Variable[Any, Any]]:
        # A variable can take its size from the treatment without depending on the values.
        node = variable.owner
        return [] if node is None or isinstance(node.op, (Shape, Shape_i)) else list(node.inputs)

    reached = set(ancestors([model[outcome]]))
    others = [rv for rv in model.basic_RVs if rv in reached and rv is not model[outcome]]
    changed = {model[name] for name in (treatment, *columns)}
    follow = [rv.name for rv in others if changed & set(walk([rv], inputs_except_shapes))]
    if follow:
        raise ValueError(
            f"In this model, {treatment} changes {', '.join(follow)}, which {outcome} depends on. The answer would "
            "leave out that part of the effect, because the draws hold what the treatment gave when the model was "
            "fitted. If only a prior uses the treatment, calculate that prior outside the model."
        )
    return {rv.name: model.rvs_to_values[rv] for rv in others if rv in model.observed_RVs}


def _refuse_if_left_behind(
    treatment: str, t: npt.NDArray[np.float64], others: list[_Input], fixed: Collection[str]
) -> None:
    """Raise if setting the treatment would leave an input that looks as if it was calculated from it."""
    if np.ptp(t) == 0:
        raise ValueError(f"{treatment} has the same value in every row, so the model says nothing about its effect.")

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

    An array with a row for each child, say, is spread over the observations by the index that the model uses for it.
    """
    rows = _rows(model.rvs_to_values[model[outcome]])
    reached = list(ancestors([model[outcome]]))
    nodes = {v.owner for v in reached if v.owner is not None}
    named = set(model.data_vars)
    lookups = []
    for node in nodes:
        if isinstance(node.op, AdvancedSubtensor) and not isinstance(node.op.idx_list[0], slice):
            index = _value(node.inputs[1])
            if index is not None and index.shape == (rows,) and index.dtype.kind in "iu":
                lookups.append((node.inputs[0], index))
    for array in reached:
        value = _value(array)
        if value is None or value.ndim == 0 or value.dtype.kind not in "biuf":
            continue
        index = _row_index(array, len(value), lookups, rows)
        if index is None:
            continue
        uses = [node for node in nodes if any(i is array for i in node.inputs)]
        picks = [isinstance(node.op, AdvancedSubtensor) and node.inputs[0] is not array for node in uses]
        columns = [_standardize(column) for column in value[index].reshape(rows, -1).T]
        yield _Input(array.name if array in named else None, index, columns, only_picks=all(picks))


def _row_index(
    array: Variable[Any, Any], length: int, lookups: list[tuple[Variable[Any, Any], _Array]], rows: int
) -> _Array | None:
    """Find the row of an array that each observation uses, or return None if it has no such rows."""
    fitting = [(source, index) for source, index in lookups if index.max(initial=0) < length]
    for source, index in fitting:
        if source is array:
            return index
    if length == rows:
        return np.arange(rows)
    # The model can calculate something for each child first, and spread the result.
    return next((index for source, index in fitting if array in ancestors([source])), None)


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


def _refuse_if_rows_mix(treatment: str, mixed: _Array, alone: _Array) -> None:
    """Raise if the outcome of one row depends on the treatment of another, as it does with `t - t.mean()`.

    `mixed` comes from treating half of the rows, and `alone` from giving every row the treatment of that half or of the
    other one. They differ only by rounding if each row depends on its own treatment.
    """
    gap = np.abs(mixed - alone)
    usable = np.isfinite(gap)
    tolerance = np.sqrt(np.finfo(alone.dtype).eps)
    if not usable.any() or gap[usable].max() > tolerance * np.abs(alone[usable]).max():
        raise ValueError(
            f"The expected outcome of a row changes when {treatment} changes in other rows. This happens if the model, "
            "or a function in `columns`, calculates a mean or a scale from the treatment. That changes once every row "
            "has the same treatment. Calculate it once, from the observed treatment, before you build the model."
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
