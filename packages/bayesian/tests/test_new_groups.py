"""Compare the scores of new groups with exact answers, dense grids and the cases that the .NET tests use."""

import json
from functools import partial

import arviz as az
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from axiotypic.bayesian import _new_groups, new_group_log_likelihood
from saved_files import FILES
from scipy import special, stats

CHAINS, DRAWS = 2, 5


def normal(level, slope, *, y, x, mean, noise):
    return stats.norm.logpdf(y, mean + level + slope * x, noise)


def beta_binomial(effect, *, y, trials, mean, precision):
    p = special.expit(mean + effect)
    return stats.betabinom.logpmf(y, trials, p * precision, (1 - p) * precision)


def draws(rng, low, high):
    return rng.uniform(low, high, (CHAINS, DRAWS))


def test_one_effect_agrees_with_dotnet():
    cases = json.loads((FILES / "group_average.json").read_text(encoding="utf-8"))
    mean, scale = cases["mean"], [[[cases["standardDeviation"]]]]

    def yes_no(effect, *, y, slope, difficulty):
        return -np.logaddexp(0, np.where(y == 1, -1, 1) * slope * (mean + effect - difficulty))

    def counts(effect, *, y):
        return stats.poisson.logpmf(y, np.exp(mean + effect))

    def student_t(effect, *, y):
        return stats.t.logpdf(y, cases["degreesOfFreedom"], mean + effect, cases["scale"])

    for name, function in {"yesNo": yes_no, "counts": counts, "studentT": student_t}.items():
        rows = [case["rows"] for case in cases[name]]
        groups = np.repeat(np.arange(len(rows)), [len(values) for values in rows])
        inputs = {"y": np.concatenate(rows)}
        if name == "yesNo":
            item = np.concatenate([np.arange(len(values)) for values in rows])
            inputs |= {"slope": np.array(cases["slopes"])[item], "difficulty": np.array(cases["difficulties"])[item]}
        scores = new_group_log_likelihood(function, groups, scale, inputs)
        assert np.allclose(scores[0, 0], [case["average"] for case in cases[name]], rtol=0, atol=1e-9), name


@pytest.mark.parametrize("correlation", [-1, -0.9, 0, 0.9, 1])
def test_normal_responses_with_a_level_and_a_slope_have_an_exact_answer(correlation):
    rng = np.random.default_rng(20261230)
    sizes = [1, 2, 3, 50, 7]
    groups = rng.permutation(np.repeat(["a", "b", "c", "d", "e"], sizes))
    # Some groups are many standard deviations from the average.
    x, y = rng.normal(size=63), rng.normal(size=63) + np.where(groups == "e", 40, 0)
    level, slope, noise, mean = draws(rng, 0.5, 2), draws(rng, 0.1, 1), draws(rng, 0.3, 2), draws(rng, -1, 1)
    inputs = {"y": y, "x": x, "mean": mean, "noise": noise}
    scores = new_group_log_likelihood(
        normal, groups, [level, slope], inputs, correlation=np.full((CHAINS, DRAWS), correlation)
    )

    assert scores.dims == ("chain", "draw", "group")
    assert scores["group"].values.tolist() == list(dict.fromkeys(groups.tolist()))
    for chain, draw in np.ndindex(CHAINS, DRAWS):
        at = (chain, draw)
        between = level[at] * slope[at] * correlation
        covariance = np.array([[level[at] ** 2, between], [between, slope[at] ** 2]])
        for key in "abcde":
            design = np.column_stack([np.ones((groups == key).sum()), x[groups == key]])
            spread = design @ covariance @ design.T + noise[at] ** 2 * np.eye(len(design))
            exact = stats.multivariate_normal.logpdf(y[groups == key], np.full(len(design), mean[at]), spread)
            assert scores.sel(group=key)[at] == pytest.approx(exact, rel=0, abs=1e-8)


@pytest.mark.parametrize("rows", [1, 50])
def test_beta_binomial_responses_agree_with_a_dense_grid(rows):
    rng = np.random.default_rng(rows)
    x, y = rng.normal(size=rows), rng.binomial(20, rng.beta(2, 4, size=rows))
    mean, precision, level, slope = -0.7, 6.0, 1.3, 0.6

    def scores(size, **options):
        inputs = {"y": y, "trials": 20, "mean": np.array([[mean]]), "precision": np.array([[precision]]), "x": x}

        def function(level, slope=0, *, x, **inputs):
            return beta_binomial(level + slope * x, **inputs)

        scales = [np.array([[level]]), np.array([[slope]])][:size]
        return new_group_log_likelihood(function, np.zeros(rows), scales, inputs, **options).item()

    # Cover 9 standard deviations of each effect.
    grid, step = np.linspace(-9, 9, 361, retstep=True)
    density = stats.norm.logpdf(grid)
    one = beta_binomial(level * grid[:, None], y=y, trials=20, mean=mean, precision=precision).sum(axis=1)
    assert scores(1) == pytest.approx(special.logsumexp(one + density, b=step), rel=0, abs=1e-8)

    for correlation in (-0.9, 0.5):
        weights = np.zeros((len(grid), len(grid)))
        rest = slope * np.sqrt(1 - correlation**2) * grid
        for row in range(rows):
            effect = (level + slope * correlation * x[row]) * grid[:, None] + rest * x[row]
            weights += beta_binomial(effect, y=y[row], trials=20, mean=mean, precision=precision)
        exact = special.logsumexp(weights + density[:, None] + density, b=step**2)
        assert scores(2, correlation=[[correlation]]) == pytest.approx(exact, rel=0, abs=1e-8)


def test_a_slope_that_does_not_vary_adds_nothing():
    rng = np.random.default_rng(3)
    groups, x, y = rng.integers(0, 4, 30), rng.normal(size=30), rng.normal(size=30)
    level = draws(rng, 0.5, 2)
    inputs = {"y": y, "x": x, "mean": 0.2, "noise": 0.7}
    two = new_group_log_likelihood(normal, groups, [level, np.zeros_like(level)], inputs)
    one = new_group_log_likelihood(lambda level, **inputs: normal(level, 0, **inputs), groups, [level], inputs)
    neither = new_group_log_likelihood(normal, groups, [np.zeros_like(level)] * 2, inputs)
    assert np.allclose(two, one, rtol=0, atol=1e-9)
    rows = normal(0, 0, **inputs)
    assert np.allclose(neither, [rows[groups == key].sum() for key in neither["group"].values], rtol=0, atol=1e-9)


def test_corners_and_long_tails_settle():
    # The Laplace distribution has a corner at its peak.
    y, scale, width = np.array([0.0, 0.4, -2.5]), 1.3, 0.5
    scores = new_group_log_likelihood(
        lambda effect, *, y: stats.laplace.logpdf(y, effect, width), np.arange(3), [[[scale]]], {"y": y}
    )
    sides = [special.log_ndtr((sign * y - scale**2 / width) / scale) - sign * y / width for sign in (1, -1)]
    exact = np.logaddexp(*sides) + scale**2 / (2 * width**2) - np.log(2 * width)
    assert np.allclose(scores[0, 0], exact, rtol=0, atol=1e-5)

    # With one row, most of a level and a slope is free to vary along a line. A long tail makes that region wide.
    scores = new_group_log_likelihood(
        lambda level, slope, *, y: stats.t.logpdf(y, 3, level + slope, 0.3),
        np.arange(3),
        [[[scale]], [[0.8]]],
        {"y": y},
    )
    grid, step = np.linspace(-9, 9, 20_001, retstep=True)
    rows = stats.t.logpdf(y[:, None], 3, np.hypot(scale, 0.8) * grid, 0.3)
    exact = special.logsumexp(rows + stats.norm.logpdf(grid), b=step, axis=1)
    assert np.allclose(scores[0, 0], exact, rtol=0, atol=1e-8)


def narrow_on_wide(effects, narrow):
    """An equal mixture of a narrow and a wide normal curve, both centered on the effects."""
    curves = [sum(stats.norm.logpdf(effect, 0, scale) for effect in effects) for scale in (narrow, 1)]
    return np.logaddexp(*curves) - np.log(2)


@pytest.mark.parametrize("narrow", [0.1, 0.01])
def test_a_narrow_peak_on_a_wide_one_has_an_exact_answer(narrow):
    score = new_group_log_likelihood(lambda effect, *, y: narrow_on_wide([effect], narrow), [1], [[[1.0]]], {"y": 0})
    exact = np.log(stats.norm.pdf(0, 0, np.hypot(1, [narrow, 1])).mean())
    assert score.item() == pytest.approx(exact, rel=0, abs=1e-8)


@pytest.mark.parametrize("narrow", [1e-6, 1e-11, 1e-14])
@pytest.mark.parametrize("size", [1, 2])
def test_a_peak_too_narrow_for_the_wide_one_below_it_is_an_error(narrow, size, monkeypatch):
    """The wide curve is far below the peak but holds as much, so leaving it out would give a wrong score."""
    monkeypatch.setattr(_new_groups, "MAX_POINTS", 2000)
    with pytest.raises(ArithmeticError, match="a narrow peak on top of a much wider one"):
        new_group_log_likelihood(lambda *effects, y: narrow_on_wide(effects, narrow), [1], [[[1.0]]] * size, {"y": 0})


def ripple(effect, waves):
    return 0.005 * (np.cos(2 * np.pi * waves * effect) - 1)


def score_with_ripple(direction, waves):
    def function(*effects, y):
        return ripple(sum(share * effect for share, effect in zip(direction, effects, strict=True)), waves)

    return new_group_log_likelihood(function, [1], [[[1.0]]] * len(direction), {"y": 0}).item()


@pytest.mark.parametrize(
    ("direction", "waves"),
    [([1], 1), ([1], 2), ([1], 4), ([1], 8), ([1, 0], 1), ([1, 0], 2), ([0, 1], 2), ([1, 1], 2), ([1, -1], 2)],
)
def test_a_ripple_that_fits_the_steps_is_not_missed(direction, waves):
    """With two waves, the ripple is zero at every whole and half step. The function still has one peak."""
    grid, step = np.linspace(-9, 9, 100_001, retstep=True)
    exact = special.logsumexp(ripple(np.linalg.norm(direction) * grid, waves) + stats.norm.logpdf(grid), b=step)
    assert score_with_ripple(direction, waves) == pytest.approx(exact, rel=0, abs=1e-7)


@pytest.mark.parametrize("narrow", [0.05, 0.01, 0.0001])
def test_the_parts_of_a_mixture_can_be_scored_one_at_a_time(narrow):
    # The README gives this for a mixture with a part so narrow that one call for the whole mixture can miss it.
    rng = np.random.default_rng(20261231)
    y, scale, share = rng.normal(0, 1.5, 20), draws(rng, 0.8, 1.2), draws(rng, 0.1, 0.9)
    parts, exact = [], []
    for width in (narrow, 1):
        inputs = {
            "y": y,
            "x": np.zeros(20),
            "mean": np.zeros((CHAINS, DRAWS)),
            "noise": np.full((CHAINS, DRAWS), width),
        }
        parts.append(new_group_log_likelihood(partial(normal, slope=0), np.arange(20), [scale], inputs))
        exact.append(stats.norm.logpdf(y, 0, np.hypot(scale, width)[..., None]))
    share = xr.DataArray(share, dims=("chain", "draw"))
    scores = np.logaddexp(np.log(share) + parts[0], np.log1p(-share) + parts[1])
    share = share.values[..., None]
    assert np.allclose(scores, np.logaddexp(np.log(share) + exact[0], np.log1p(-share) + exact[1]), rtol=0, atol=1e-9)


def test_a_ripple_that_needs_too_many_points_is_an_error():
    with pytest.raises(ArithmeticError, match="did not settle"):
        score_with_ripple([1, 0], 4)


def test_scores_keep_the_labels_of_the_draws():
    """After thinning, xarray would otherwise match draw 1 of the scores with nothing, and draw 5 of the fit too."""
    rng = np.random.default_rng(8)
    every = {"chain": [0, 1], "draw": np.arange(11)}
    fit = xr.Dataset({"mean": (("chain", "draw"), draws(rng, -1, 1).repeat(3, axis=1)[:, :11])}, every)
    fit["scale"] = np.exp(fit["mean"])
    tree = xr.DataTree.from_dict({"posterior": fit, "log_likelihood": fit[["mean"]].rename(mean="rows")})
    tree = tree.isel(draw=slice(None, None, 5))
    mean, scale = tree["posterior/mean"], tree["posterior/scale"]

    def scores(mean, scale):
        inputs = {"y": [0.1, 0.7, 0.4], "x": 0, "mean": mean, "noise": 1.0}
        return new_group_log_likelihood(lambda level, **rest: normal(level, 0, **rest), [1, 1, 2], [scale], inputs)

    found = scores(mean, scale)
    assert found["draw"].values.tolist() == [0, 5, 10]
    tree["log_likelihood/groups"] = found
    assert np.array_equal(tree["log_likelihood/groups"], scores(mean.values, scale.values))
    # Labels on only one of the arrays are enough.
    assert scores(mean.values, scale)["draw"].values.tolist() == [0, 5, 10]
    assert scores(mean, scale.values)["draw"].values.tolist() == [0, 5, 10]


def test_labeled_arrays_can_have_draws_before_chains():
    # With as many chains as draws, the shape cannot show the order.
    rng = np.random.default_rng(9)
    names = ("chain", "draw")
    mean, scale, rho = (xr.DataArray(rng.uniform(0.2, 0.8, (3, 3)), dims=names) for _ in range(3))
    shift = xr.DataArray(rng.normal(size=(3, 3, 4)), dims=(*names, "row"))

    def scores(change):
        inputs = {"y": np.arange(4.0), "x": [1, 2, 1, 2], "mean": change(mean), "noise": 1.0, "shift": change(shift)}
        return new_group_log_likelihood(
            lambda level, slope, *, shift, **rest: normal(level + shift, slope, **rest),
            [1, 1, 2, 2],
            [change(scale), change(scale)],
            inputs,
            correlation=change(rho),
        )

    assert np.array_equal(scores(lambda array: array.transpose(..., "chain")), scores(lambda array: array))


@pytest.mark.parametrize("name", ["chain", "draw"])
def test_arrays_with_other_labels_are_refused(name):
    ones = xr.DataArray(ONES, {"chain": np.arange(CHAINS), "draw": np.arange(DRAWS)}, ("chain", "draw"))
    other = ones.assign_coords({name: ones[name] + 1})
    arguments = {"groups": [1], "log_likelihood": lambda *_, y, mean: y + mean}
    for scales, rho, mean, what in [
        ([ones, other], None, 0, r"scales\[1\]"),
        ([ones, ones], other, 0, "correlation"),
        ([ones, ones], None, other, "The input 'mean'"),
    ]:
        with pytest.raises(ValueError, match=f"{what} has other {name} labels"):
            new_group_log_likelihood(scales=scales, correlation=rho, inputs={"y": 0, "mean": mean}, **arguments)


def test_inputs_can_vary_by_row_and_by_draw():
    rng = np.random.default_rng(4)
    groups = np.array(["b", "a", "b", "a"])
    y, shift = rng.normal(size=4), rng.normal(size=(CHAINS, DRAWS, 4))
    level, noise = draws(rng, 0.5, 2), draws(rng, 0.5, 2)

    def function(level, *, y, shift, noise, observed):
        return np.where(observed, stats.norm.logpdf(y, shift + level, noise), 0)

    inputs = {"y": y, "shift": xr.DataArray(shift), "noise": noise, "observed": np.array([True, True, True, False])}
    scores = new_group_log_likelihood(function, groups, [xr.DataArray(level)], inputs)
    assert scores["group"].values.tolist() == ["b", "a"]
    for at in np.ndindex(CHAINS, DRAWS):
        spread = level[at] ** 2 + noise[at] ** 2 * np.eye(2)
        both = stats.multivariate_normal.logpdf(y[[0, 2]], shift[at][[0, 2]], spread)
        one = stats.norm.logpdf(y[1], shift[at][1], np.sqrt(spread[0, 0]))
        assert np.allclose(scores[at], [both, one], rtol=0, atol=1e-9)


def test_many_draws_and_rows_give_the_same_scores_in_parts(monkeypatch):
    rng = np.random.default_rng(5)
    groups, y = np.repeat([0, 1], [1, 300]), rng.normal(size=301)
    inputs = {"y": y, "x": rng.normal(size=301), "mean": draws(rng, -1, 1), "noise": 1.5}
    scales = [draws(rng, 0.5, 2), draws(rng, 0.5, 2)]
    whole = new_group_log_likelihood(normal, groups, scales, inputs)
    monkeypatch.setattr(_new_groups, "DRAWS_AT_ONCE", 3)
    monkeypatch.setattr(_new_groups, "ROWS_PER_CALL", 700)
    assert np.array_equal(new_group_log_likelihood(normal, groups, scales, inputs), whole)


def test_arviz_leaves_out_one_group_at_a_time():
    rng = np.random.default_rng(6)
    groups = np.repeat(np.arange(12), 5)
    y = rng.normal(size=60) + rng.normal(size=12)[groups]
    mean, scale = rng.normal(0, 0.2, (4, 250)), rng.uniform(0.7, 1.3, (4, 250))
    scores = new_group_log_likelihood(
        lambda level, **inputs: normal(level, 0, **inputs),
        groups,
        [scale],
        {"y": y, "x": 0, "mean": mean, "noise": 1.0},
    )
    posterior = xr.Dataset({"mean": (("chain", "draw"), mean), "scale": (("chain", "draw"), scale)})
    tree = xr.DataTree.from_dict({"posterior": posterior, "log_likelihood": scores.to_dataset(name="y")})
    result = az.loo(tree, pointwise=True)
    assert result.n_data_points == 12
    assert result.elpd_i.dims == ("group",)
    assert result.elpd == pytest.approx(result.elpd_i.sum().item())


ONES = np.ones((CHAINS, DRAWS))


def box(effect, *, y, width):
    return np.where(np.abs(y - effect) < width, 0.0, -np.inf)


def test_an_average_that_does_not_settle_is_an_error(monkeypatch):
    monkeypatch.setattr(_new_groups, "MAX_POINTS", 5000)
    monkeypatch.setattr(_new_groups, "DRAWS_AT_ONCE", 2)
    # Only one draw has a jump that matters. The others allow every value.
    width = np.full((CHAINS, DRAWS), 1e6)
    width[1, 2] = 0.7
    inputs = {"y": [0.1, 0.2], "width": width}
    ones = np.ones((CHAINS, DRAWS))
    for function, scales in ((box, [ones]), (lambda level, slope, **rest: box(level + slope, **rest), [ones, ones])):
        with pytest.raises(ArithmeticError, match="position 0 did not settle at chain 1, draw 2") as error:
            new_group_log_likelihood(function, ["Ann", "Ben"], scales, inputs)
        assert "Ann" not in str(error.value)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 0.0])
def test_a_function_that_fails_everywhere_or_nearly_so(value):
    def function(effect, *, y):
        return np.full_like(effect, value)

    if value == 0:
        assert new_group_log_likelihood(function, [1], [[[2.0]]], {"y": 0}).item() == pytest.approx(0, abs=1e-9)
        return
    with pytest.raises(ArithmeticError, match="did not settle"):
        new_group_log_likelihood(function, [1], [[[2.0]]], {"y": 0})


def test_a_function_that_fails_far_from_the_center():
    # The search looks closer, but the sum needs every value.
    def function(effect, *, y):
        return np.where(effect > 2, np.nan, stats.norm.logpdf(y, effect, 1))

    with pytest.raises(ArithmeticError, match="impossible to calculate"):
        new_group_log_likelihood(function, [1], [[[1.0]]], {"y": 0.0})


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"groups": []}, "one key for each row"),
        ({"groups": [[1, 2, 3]]}, "one key for each row"),
        ({"groups": [1.0, np.nan, 2.0]}, "Row 1 has no group"),
        ({"groups": np.array(["a", "b", None], dtype=object)}, "Row 2 has no group"),
        ({"groups": pd.Series(["a", pd.NA, "b"], dtype="string")}, "Row 1 has no group"),
        ({"groups": np.ma.masked_array([1, 2, 3], [0, 0, 1])}, "Row 2 has no group"),
        ({"scales": []}, "one or two arrays"),
        ({"scales": [ONES] * 3}, "one or two arrays"),
        ({"scales": [np.ones(3)]}, r"\(chains, draws\)"),
        ({"scales": [ONES, ONES[:1]]}, r"\(chains, draws\)"),
        ({"scales": [np.ones((2, 0))]}, r"\(chains, draws\)"),
        ({"scales": [-ONES]}, "zero or more"),
        ({"scales": [ONES, ONES * np.nan]}, "zero or more"),
        ({"scales": [ONES * np.inf]}, "zero or more"),
        ({"scales": [np.ma.masked_array(ONES, ONES)]}, "zero or more"),
        ({"correlation": ONES}, "needs two effects"),
        ({"scales": [ONES] * 2, "correlation": 0.5}, "correlation needs the shape"),
        ({"scales": [ONES] * 2, "correlation": ONES * 1.01}, "from -1 to 1"),
        ({"scales": [ONES] * 2, "correlation": ONES * np.nan}, "from -1 to 1"),
        ({"inputs": {"y": [1.0, 2.0]}}, r"'y' has the shape \(2,\)"),
        ({"inputs": {"y": np.ones((DRAWS, CHAINS))}}, r"'y' has the shape \(5, 2\)"),
        ({"inputs": {"y": np.ones((CHAINS, DRAWS, 3, 1))}}, "'y' has the shape"),
        ({"inputs": {"y": [1.0, np.nan, 2.0]}}, "'y' needs a number"),
        ({"inputs": {"y": np.ma.masked_array([1.0, 7.0, 2.0], [0, 1, 0])}}, "'y' needs a number"),
        ({"inputs": {"y": ["1", "2", "3"]}}, "'y' needs a number"),
        ({"log_likelihood": lambda effect, y: 0.0}, "one number for each value"),
        ({"log_likelihood": lambda effect, y: np.zeros(1)}, "one number for each value"),
    ],
)
def test_input_errors(changes, message):
    arguments = {
        "log_likelihood": lambda effect, y: stats.norm.logpdf(y, effect),
        "groups": [1, 1, 2],
        "scales": [ONES],
        "inputs": {"y": [0.1, 0.2, 0.3]},
    }
    with pytest.raises(ValueError, match=message):
        new_group_log_likelihood(**arguments | changes)
