"""Average the likelihood of each group over the normal effects that a new group could have."""

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import xarray as xr

type Values = npt.NDArray[np.float64]
type Positions = npt.NDArray[np.intp]

# Use more points until that changes the logarithm by no more than this.
TOLERANCE = 1e-6

# The distance between the points of the first grid, in standard deviations of a normal curve with the same peak. For a
# normal curve, this grid already gives a relative error of about 1e-8.
FIRST_STEP = 1.0

# Before a sum counts as settled, compare it with one over a grid that is shifted by these shares of a step. If one grid
# holds the points of the other, both can miss a ripple that fits their steps. These shares are irrational, so a ripple
# cannot fit both grids. They come from the golden ratio, and from its relative for two directions.
SHIFTS = {1: np.array([0.6180339887]), 2: np.array([0.7548776662, 0.5698402910])}

# Leave out points where the function is below exp(-23), or 1e-10, of its peak. For a narrow peak, leave out fewer, so
# that the logarithm changes by no more than LEFT_OUT.
NEGLIGIBLE = 23
LEFT_OUT = TOLERANCE / 10
# How far from the average a standard normal value can be. Values further away have a probability of about 1e-15.
FARTHEST = 8

# The most points for one group at one draw.
MAX_POINTS = 50_000
MAX_SEARCHES = 100
# The number of looks at the peak that ask for a close fit.
CLOSE_SEARCHES = 5
# The longest first move of a center, in standard deviations along each direction. It gets longer while the moves climb.
FIRST_REACH = 4.0

# For one and two effects, the points next to a center: both ends of each direction, and the corners of a square.
ENDS = {1: np.array([[-1], [1]]), 2: np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])}
CORNERS = np.array([[-1, -1], [1, 1], [-1, 1], [1, -1]])
# Where to look around a center while searching for the peak. Two corners are enough to fit a curve with two effects.
LOOKS = {1: ENDS[1].astype(np.float64), 2: np.concatenate([ENDS[2], CORNERS[:2]]).astype(np.float64)}

# These limit memory: the rows in one call of the caller's function, and the draws to work on at a time.
ROWS_PER_CALL = 100_000
DRAWS_AT_ONCE = 250

# A whole number stands for one point of one draw. The lowest 42 bits hold its position, with the same number of bits
# for each effect. The steps of the grids can halve 11 times before a position is no longer a whole number.
POSITION_BITS = 42
MAX_HALVINGS = 11


def new_group_log_likelihood(
    log_likelihood: Callable[..., npt.ArrayLike],
    groups: npt.ArrayLike,
    scales: Sequence[npt.ArrayLike],
    inputs: Mapping[str, npt.ArrayLike],
    *,
    correlation: npt.ArrayLike | None = None,
) -> xr.DataArray:
    """Score each group as if it were new, by averaging its likelihood over the effects that a new group could have.

    At each draw, this multiplies the likelihoods of all rows of a group at one value of its effects. It then averages
    those products over the normal distribution of the effects. The result has one term for each group, so ArviZ can
    leave out a whole group at a time.

    The average is a sum over evenly spaced points around the peak of each group. The number of points grows until that
    changes the logarithm by no more than 1e-6, and a shifted set of points agrees.

    The search finds one peak. It can miss another one that is far away, or a narrow one on the side of a wide one. The
    score is then too low, and there is no error. A mixture is at risk if one part is about 20 times narrower than both
    another part and the spread of the effects. The README says how to score one.

    A DataArray with the dimensions `chain` and `draw` can have them in any order. The result keeps their labels, so it
    fits the draws that it came from.

    Args:
        log_likelihood: A function that returns the log likelihood of a row, with all constants. Its first arguments are
            the one or two effects of the group of that row, and the others are the inputs, by name. Each argument is an
            array with one value for each of many rows and draws, and so is the result.
        groups: The key of the group of each row, such as the number of a child.
        scales: The standard deviation of each effect, as one or two arrays with the shape `(chains, draws)`. The
            effects have mean zero.
        inputs: What else the function needs, such as the response. An array with one dimension has a value for each
            row. With two dimensions it has the shape `(chains, draws)`, and with three `(chains, draws, rows)`.
        correlation: The correlation of two effects, with the shape `(chains, draws)`. Without it they are independent.

    Returns:
        The log likelihood of each group, with the dimensions `chain`, `draw` and `group`. Groups are in the order of
        their first rows.

    Raises:
        ArithmeticError: If an average does not settle. The likelihood can have a jump, have a narrow peak on top of a
            much wider one, or be impossible to calculate at values that a new group could have.

    """
    keys, members = _members(groups)
    labels: dict[str, npt.NDArray[Any]] = {}
    scales = [_draws_first(f"scales[{position}]", scale, labels) for position, scale in enumerate(scales)]
    correlation = None if correlation is None else _draws_first("correlation", correlation, labels)
    inputs = {name: _draws_first(f"The input {name!r}", value, labels) for name, value in inputs.items()}
    factor = _factor(scales, correlation)
    chains, draws = factor.shape[:2]
    columns = {name: _column(name, value, (chains, draws, sum(map(len, members)))) for name, value in inputs.items()}
    factor = factor.reshape(-1, *factor.shape[2:])
    result = np.empty((chains * draws, len(members)))
    for position, start in itertools.product(range(len(members)), range(0, len(factor), DRAWS_AT_ONCE)):
        rows, part = members[position], slice(start, start + DRAWS_AT_ONCE)
        own = {
            name: (column if len(column) == 1 else column[part])[:, slice(None) if column.shape[1] == 1 else rows]
            for name, column in columns.items()
        }
        try:
            result[part, position] = _Average(log_likelihood, own, len(rows), factor[part]).calculate()
        except _UnsettledError as error:
            chain, draw = divmod(start + error.draw, draws)
            # The key of a group can identify a person, so give its position.
            raise ArithmeticError(
                f"The average for the group at position {position} did not settle at chain {chain}, draw {draw}. The "
                "likelihood can have a jump, have a narrow peak on top of a much wider one, or be impossible to "
                "calculate at values that a new group could have."
            ) from None
    coordinates = {"chain": np.arange(chains), "draw": np.arange(draws), **labels, "group": keys}
    return xr.DataArray(result.reshape(chains, draws, -1), coordinates, ("chain", "draw", "group"))


def _members(groups: npt.ArrayLike) -> tuple[npt.NDArray[Any], list[Positions]]:
    """Return the key and the rows of each group, in the order of their first rows."""
    column = np.asarray(groups)
    if column.ndim != 1 or not column.size:
        raise ValueError("groups needs one key for each row.")
    # xarray knows every kind of missing value, including those of pandas and a mask.
    if (missing := xr.DataArray(groups).isnull().values).any():
        raise ValueError(f"Row {np.argmax(missing)} has no group.")
    members: dict[Any, list[int]] = {}
    for row, key in enumerate(column.tolist()):
        members.setdefault(key, []).append(row)
    rows = [np.array(positions) for positions in members.values()]
    return column[[positions[0] for positions in rows]], rows


def _draws_first(what: str, value: npt.ArrayLike, labels: dict[str, npt.NDArray[Any]]) -> npt.ArrayLike:
    """Put the chains and draws of a labeled array first. Add their labels, or check them against earlier ones."""
    if not isinstance(value, xr.DataArray) or not {"chain", "draw"} <= set(value.dims):
        return value
    for name in ("chain", "draw"):
        if name in value.coords:
            own = value[name].values
            if not np.array_equal(labels.setdefault(name, own), own):
                raise ValueError(f"{what} has other {name} labels than the arrays before it. Select the same draws.")
    return value.transpose("chain", "draw", ...)


def _factor(scales: Sequence[npt.ArrayLike], correlation: npt.ArrayLike | None) -> Values:
    """Return a matrix for each draw that turns independent standard normal values into effects."""
    if len(scales) not in LOOKS:
        raise ValueError("scales needs a list with one or two arrays, one for each effect.")
    arrays = [_unmasked(scale) for scale in scales]
    shape = arrays[0].shape
    if any(array.ndim != 2 or array.shape != shape or not array.size for array in arrays):
        raise ValueError("Each array in scales needs the shape (chains, draws).")
    if not all((np.isfinite(array) & (array >= 0)).all() for array in arrays):
        raise ValueError("scales needs finite standard deviations of zero or more.")
    factor = np.zeros((*shape, len(arrays), len(arrays)))
    factor[..., 0, 0] = arrays[0]
    if len(arrays) == 1:
        if correlation is not None:
            raise ValueError("A correlation needs two effects.")
        return factor
    rho = np.zeros(shape) if correlation is None else _unmasked(correlation)
    if rho.shape != shape:
        raise ValueError("correlation needs the shape (chains, draws).")
    if not (np.abs(rho) <= 1).all():
        raise ValueError("correlation needs numbers from -1 to 1.")
    factor[..., 1, 0] = arrays[1] * rho
    factor[..., 1, 1] = arrays[1] * np.sqrt((1 - rho) * (1 + rho))
    return factor


def _unmasked(value: npt.ArrayLike) -> Values:
    """Return numbers with NaN in place of masked values, because asarray would expose the values under the mask."""
    values: Values = np.ma.filled(np.ma.asarray(value, dtype=np.float64), np.nan)
    return values


def _column(name: str, value: npt.ArrayLike, shape: tuple[int, int, int]) -> npt.NDArray[Any]:
    """Return an input with the shape (all draws, rows), where either can be one."""
    array = np.asarray(value)
    chains, draws, rows = shape
    shapes = {0: (), 1: (rows,), 2: (chains, draws), 3: shape}
    if array.shape != shapes.get(array.ndim):
        raise ValueError(
            f"The input {name!r} has the shape {array.shape}. It needs one value for each row, ({rows},), for each "
            f"draw, ({chains}, {draws}), or for both, {shape}."
        )
    # asarray drops a mask and would expose the values underneath it.
    if np.ma.is_masked(value) or array.dtype.kind not in "biuf" or np.isnan(array).any():
        raise ValueError(f"The input {name!r} needs a number for each value.")
    return array.reshape(-1 if array.ndim > 1 else 1, rows if array.ndim in (1, 3) else 1)


class _UnsettledError(Exception):
    def __init__(self, draw: int) -> None:
        super().__init__(draw)
        self.draw = draw


class _Average:
    """The averages of one group, for all draws.

    They are over independent standard normal values, which the effects are made from. So a standard deviation of zero
    needs no special case. For a smooth function that falls to zero on all sides, the error of a sum over evenly spaced
    points falls exponentially as they get closer. See Trefethen and Weideman (2014), https://doi.org/10.1137/130932132.
    Each draw has its own center and directions, which fit a normal curve to the peak. A poor fit costs time but no
    accuracy, because the sum does not depend on where the points start.
    """

    def __init__(
        self,
        log_likelihood: Callable[..., npt.ArrayLike],
        columns: Mapping[str, npt.NDArray[Any]],
        row_count: int,
        factor: Values,
    ) -> None:
        self._log_likelihood = log_likelihood
        self._columns = columns
        self._row_count = row_count
        self._factor = factor
        self._size = factor.shape[-1]
        self._centers = np.zeros(factor.shape[:2])
        # The columns are the directions, each as long as one standard deviation of the fitted curve.
        self._axes = np.broadcast_to(np.eye(self._size), factor.shape).copy()

    def calculate(self) -> Values:
        return self._sum(self._find_peaks())

    def _score(self, draws: Positions, points: Values) -> Values:
        """Return the log likelihood plus the log density of the standard normal values, at one point for each entry.

        A point is in the directions of its draw, measured from the center.
        """
        result = np.empty(len(draws))
        step = max(1, ROWS_PER_CALL // self._row_count)
        for start in range(0, len(draws), step):
            part = slice(start, start + step)
            own = draws[part]
            values = self._centers[own] + np.einsum("nij,nj->ni", self._axes[own], points[part])
            effects = np.einsum("nij,nj->in", self._factor[own], values)
            shape = (len(own), self._row_count)
            inputs = {
                name: np.broadcast_to(column if len(column) == 1 else column[own], shape).reshape(-1)
                for name, column in self._columns.items()
            }
            with np.errstate(all="ignore"):
                rows = np.asarray(
                    self._log_likelihood(*(np.repeat(effect, self._row_count) for effect in effects), **inputs),
                    dtype=np.float64,
                )
            if rows.shape != (math.prod(shape),):
                raise ValueError("log_likelihood needs to return one number for each value of its arguments.")
            result[part] = rows.reshape(shape).sum(axis=1) - 0.5 * (values**2).sum(axis=1)
        return result

    def _find_peaks(self) -> Values:
        """Move each center near the peak, and fit the directions to the curve there. Return the scores."""
        size, looks = self._size, LOOKS[self._size]
        draws = np.arange(len(self._centers))
        peaks = self._score(draws, np.zeros((len(draws), size)))
        reach = np.full((len(draws), 1), FIRST_REACH)
        for search in range(MAX_SEARCHES):
            scores = self._score(np.tile(draws, len(looks)), np.repeat(looks, len(draws), axis=0))
            scores = scores.reshape(len(looks), -1)
            peak = peaks[draws]
            # Fit a parabola to points one standard deviation from the center.
            slope = np.empty((len(draws), size))
            bend = np.empty((len(draws), size, size))
            with np.errstate(invalid="ignore"):
                drops = [2 * peak - low - high for low, high in itertools.batched(scores, 2, strict=True)]
                for axis in range(size):
                    slope[:, axis] = (scores[2 * axis + 1] - scores[2 * axis]) / 2
                    bend[:, axis, axis] = drops[axis]
                if size == 2:
                    bend[:, 0, 1] = bend[:, 1, 0] = (drops[2] - drops[0] - drops[1]) / 2
            usable = np.isfinite(bend).all(axis=(1, 2)) & np.isfinite(slope).all(axis=1)
            bend[~usable] = np.eye(size)
            slope[~usable] = 0
            bends, turns = np.linalg.eigh(bend)
            slopes = np.einsum("nij,ni->nj", turns, slope)
            curved = bends > 0
            divisor = np.where(curved, bends, 1)
            # Where the curve bends upward, climb with longer steps. Where it is flat, take a wider look.
            stretch = np.where(curved, np.minimum(1 / np.sqrt(divisor), 4), 2)
            step = np.where(curved, np.clip(slopes / divisor, -reach, reach), np.sign(slopes))
            # A point that is impossible, or that the function cannot calculate, says nothing about the curve near the
            # center. Look closer.
            stretch[~usable] = 0.25
            step = np.einsum("nij,nj->ni", turns, step)
            tried = self._score(draws, step)

            # Take the highest point, so that every move climbs and the search cannot go back and forth.
            move = np.zeros_like(step)
            for position, score in [*zip(looks, scores, strict=True), (step, tried)]:
                higher = score > peak
                peak = np.where(higher, score, peak)
                move = np.where(higher[:, None], position, move)
            # The last point was the top of the parabola.
            reach = np.where(higher[:, None], 4 * reach, FIRST_REACH)
            peaks[draws] = peak
            axes = self._axes[draws]
            self._centers[draws] += np.einsum("nij,nj->ni", axes, move)
            self._axes[draws] = axes @ (turns * stretch[:, None, :])
            # A poor fit needs more points, which costs more than another look. At a corner the fit may never be close,
            # so after a few looks accept a rougher one.
            ratio, distance = (1.5, 0.5) if search < CLOSE_SEARCHES else (4, 3)
            fits = curved & (stretch * ratio >= 1) & (stretch <= ratio)
            far = ~(usable & fits.all(axis=1) & (np.linalg.norm(move, axis=1) <= distance))
            draws, reach = draws[far], reach[far]
            if not len(draws):
                return peaks
        raise _UnsettledError(int(draws[0]))

    def _sum(self, peaks: Values) -> Values:
        """Return the logarithm of the average of each draw, from a sum over a grid that gets finer until it settles."""
        size, count = self._size, len(peaks)
        bits = POSITION_BITS // size
        shifts = bits * np.arange(size)
        # The number of the position that is halfway in each direction. It stands for the center.
        middle = 1 << (bits - 1)
        # How far apart the points of the first grid are.
        first = 1 << MAX_HALVINGS
        reference = peaks.copy()
        # How much a unit cube of these directions holds, in the independent standard normal values.
        volume = np.linalg.slogdet(self._axes)[1]
        # Leave out points that are this far below the peak. A function with one peak is no higher beyond them. So what
        # is left out is no more than their height, times the size of the region that a new group could be in. A narrow
        # peak holds little itself, so a low and wide part can matter as much.
        width = 2 * (FARTHEST + np.linalg.norm(self._centers, axis=1))
        negligible = np.maximum(size * np.log(width / math.sqrt(2 * math.pi)) - volume - math.log(LEFT_OUT), NEGLIGIBLE)
        total = np.zeros(count)
        used = np.zeros(count, dtype=np.intp)

        def check(points: Positions) -> None:
            """Stop if so many more points would be too many."""
            over = used + np.bincount(points >> POSITION_BITS, minlength=count) > MAX_POINTS
            if over.any():
                raise _UnsettledError(int(np.argmax(over)))

        def scored(points: Positions, shift: Values | float = 0.0) -> tuple[Positions, Values]:
            """Return the draw and the score of each point."""
            draws = points >> POSITION_BITS
            np.add(used, np.bincount(draws, minlength=count), out=used)
            positions = (points[:, None] >> shifts & ((1 << bits) - 1)) - middle
            scores = self._score(draws, positions * (FIRST_STEP / first) + shift)
            if (invalid := np.isnan(scores)).any():
                raise _UnsettledError(int(draws[invalid][0]))
            return draws, scores

        def summed(draws: Positions, scores: Values) -> Values:
            with np.errstate(over="ignore"):
                sums: Values = np.bincount(draws, np.exp(scores - reference[draws]), minlength=count)
            return sums

        def add(points: Positions) -> npt.NDArray[np.bool_]:
            """Add the values at some points to the totals, and return which points matter."""
            draws, scores = scored(points)
            np.maximum.at(peaks, draws, scores)
            np.add(total, summed(draws, scores), out=total)
            matters: npt.NDArray[np.bool_] = scores > (peaks - negligible)[draws]
            return matters

        # Spread from the center over the first grid, until every point at the edge is negligible.
        neighbors = (ENDS[size] * first << shifts).sum(axis=1)
        edge = (np.arange(count) << POSITION_BITS) + (middle << shifts).sum()
        previous = edge[:0]
        inside, outside = [], []
        for _ in range(middle // first - 1):
            check(edge)
            matters = add(edge)
            inside.append(edge[matters])
            outside.append(edge[~matters])
            # A neighbor of a point that matters is new, unless it was in the previous edge or does not matter.
            near = _distinct(edge[matters][:, None] + neighbors)
            edge, previous = np.setdiff1d(near, np.concatenate([previous, *outside]), assume_unique=True), edge
            if not len(edge):
                break
        else:
            raise _UnsettledError(int(edge[0] >> POSITION_BITS))

        points = np.concatenate(inside)
        grids = [points]
        result = np.empty(count)
        unsettled = np.ones(count, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            sums = [np.log(total)]
            for doubling in range(size * MAX_HALVINGS):
                # For one effect, add a point halfway between each two. For two effects, add one in the middle of each
                # square. The new squares stand on a corner, so it takes two of these to halve the steps.
                halvings, turned = divmod(doubling, size)
                moves = CORNERS if size == 2 and not turned else ENDS[size]
                points = points[unsettled[points >> POSITION_BITS]]
                # There are at least as many new points as points that matter, so check before making them.
                check(points)
                new = _distinct(points[:, None] + (moves * (first >> (halvings + 1)) << shifts).sum(axis=1))
                points = np.concatenate([points, new[add(new)]])
                grids.append(points)
                sums.append(np.log(total / 2 ** (doubling + 1)))
                if len(sums) <= size:
                    continue
                # Compare with the grids up to the one that has steps twice as long in every direction. The changes are
                # about the errors of those grids, so they are a cautious limit for the last one.
                changes = np.max([np.abs(sums[-1] - coarser) for coarser in sums[-size - 1 : -1]], axis=0)
                settled = unsettled & (changes <= TOLERANCE)
                if not settled.any():
                    continue
                # Shift the grid that has steps twice as long. It has the fewest points, and it already gave this sum.
                level = doubling + 1 - size
                coarse = grids[level][settled[grids[level] >> POSITION_BITS]]
                check(coarse)
                shifted = np.log(summed(*scored(coarse, SHIFTS[size] * FIRST_STEP / 2 ** (level // size))) / 2**level)
                settled &= np.abs(sums[-1] - shifted) <= TOLERANCE
                result[settled] = sums[-1][settled]
                unsettled &= ~settled
                if not unsettled.any():
                    averages: Values = (
                        reference + result + volume + size * math.log(FIRST_STEP / math.sqrt(2 * math.pi))
                    )
                    return averages
        raise _UnsettledError(int(np.argmax(unsettled)))


def _distinct(points: Positions) -> Positions:
    """Return each point once, in order. For these numbers, this is faster than NumPy's unique."""
    ordered = np.sort(points, axis=None)
    distinct: Positions = ordered[np.diff(ordered, prepend=-1) != 0]
    return distinct
