import re
from pathlib import Path

import pytest
from axiotypic.causal import CausalGraph, Code

pm = pytest.importorskip("pymc")
np = pytest.importorskip("numpy")

xr = pytest.importorskip("xarray")
pytensor = pytest.importorskip("pytensor")

from axiotypic.causal.pymc import average_effect, model_inputs  # noqa: E402

ROWS = 12


def model(*, use_hearing=True, name_age=True):
    pick = np.random.default_rng(1)
    with pm.Model() as built:
        letters = pm.Data("letters", pick.normal(size=ROWS))
        hearing = pm.Data("hearing_c", pick.normal(size=ROWS))
        child = pm.Data("child_idx", np.arange(ROWS) % 4)
        pm.Data("plot_grid", np.linspace(0, 1, 5))
        age = pick.normal(size=ROWS)
        age = pm.Data("age", age) if name_age else age
        beta = pm.Normal("beta", shape=3)
        child_effect = pm.Normal("child_effect", shape=4)
        mean = beta[0] * letters + beta[1] * age + child_effect[child]
        if use_hearing:
            mean = mean + beta[2] * hearing
        pm.Binomial("words", n=20, logit_p=pm.Deterministic("mean", mean), observed=pick.integers(0, 20, ROWS))
        pm.Normal("other_outcome", observed=pick.normal(size=ROWS))
    return built


def test_only_inputs_that_reach_the_outcome_are_named():
    assert set(model_inputs(model(), "words")) == {"letters", "hearing_c", "child_idx", "age"}
    assert model_inputs(model(), "other_outcome") == ()


def test_a_covariate_that_was_prepared_but_not_used_fails_the_check():
    effect = CausalGraph.from_dagitty(
        "dag { age -> {letters words} hearing -> {letters words} letters -> words }"
    ).total_effect("letters", "words")
    names = {"hearing_c": "hearing"}

    def check(built):
        inputs = {i: names.get(i, i) for i in model_inputs(built, "words")}
        return effect.check_model(inputs, declared=["age", "hearing"], other=["child_idx"])

    assert check(model()).passed
    assert check(model(use_hearing=False)).codes == {Code.SET_MISMATCH, Code.OPEN_BACK_DOOR}


def test_an_unnamed_array_gives_a_warning():
    with pytest.warns(UserWarning, match=r"1 array\(s\) with one row per observation"):
        assert "age" not in model_inputs(model(name_age=False), "words")


def test_the_outcome_must_be_observed():
    with pytest.raises(ValueError, match="not an observed variable"):
        model_inputs(model(), "beta")


COUNT = 120
CHILDREN = 30
PICK = np.random.default_rng(6)
CHILD = np.arange(COUNT) % CHILDREN
TREATED = np.repeat([0.0, 1.0], COUNT // 2)
AGE = PICK.normal(10, 3, COUNT)
AGE_Z = (AGE - AGE.mean()) / AGE.std()
UNSEEN = PICK.normal(size=COUNT)
"""Something that the models below do not hold."""


@pytest.fixture(autouse=True)
def without_a_compiler():
    """Run PyTensor in Python, which starts sooner."""
    with pytensor.config.change_flags(mode="FAST_COMPILE"):
        yield


def trial_model(product=None, *, treated=TREATED, age=AGE, wrap=pm.Data, outcome=None):
    with pm.Model() as built:
        t = pm.Data("treated", treated)
        score = (
            pm.Normal("start") + pm.Normal("gain") * t + pm.Normal("child", shape=CHILDREN)[pm.Data("child_idx", CHILD)]
        )
        if age is not None:
            score = score + pm.Normal("per_year") * pm.Data("age", age)
        if product is not None:
            shape = product.shape[1:]
            score = score + pm.math.dot(
                wrap("extra", product).reshape((COUNT, -1)), pm.Normal("more", shape=shape or 1)
            )
        score = pm.Deterministic("score", score)
        if outcome:
            outcome(score)
        else:
            pm.Binomial("words", n=20, logit_p=score, observed=np.full(COUNT, 9))
    return built


def draws(built, seed=1):
    pick = np.random.default_rng(seed)
    shapes = {rv.name: tuple(rv.shape.eval()) for rv in built.free_RVs}
    return xr.Dataset(
        {
            name: (("chain", "draw", *(f"{name}_{i}" for i in range(len(shape)))), pick.normal(0, 0.3, (2, 25, *shape)))
            for name, shape in shapes.items()
        }
    )


def by_formula(d, change, rows=slice(None)):
    """The effect in words for each draw, when treatment adds `change` to the score."""
    untreated = d["start"].values[..., None] + d["child"].values[..., CHILD] + d["per_year"].values[..., None] * AGE

    def expected(score):
        return 20 / (1 + np.exp(-score))

    return (expected(untreated + change) - expected(untreated))[..., rows].mean(-1)


def refusal(built, **options):
    with pytest.raises(ValueError, match="they seem to depend on it") as error:
        average_effect(built, "words", "treated", draws(built), **options)
    return str(error.value)


def accepted(built, **options):
    return average_effect(built, "words", "treated", draws(built), **options).attrs["held_fixed"]


def test_the_effect_matches_the_formula():
    built = trial_model()
    d = draws(built)
    effect = average_effect(built, "words", "treated", d)
    np.testing.assert_allclose(effect, by_formula(d, d["gain"].values[..., None]), rtol=0, atol=1e-12)
    assert effect.dims == ("chain", "draw")
    assert effect.name == "effect"
    assert effect.attrs["held_fixed"] == ["child_idx", "age"]


def test_the_effect_with_an_interaction_matches_the_formula():
    built = trial_model(TREATED * AGE_Z)
    d = draws(built)
    change = d["gain"].values[..., None] + d["more"].values * AGE_Z
    effect = average_effect(built, "words", "treated", d, columns={"extra": lambda t: t * AGE_Z})
    np.testing.assert_allclose(effect, by_formula(d, change), rtol=0, atol=1e-12)
    assert effect.attrs["held_fixed"] == ["child_idx", "age"]
    alone = average_effect(built, "words", "treated", d, fixed=["extra"])
    assert np.abs(alone - effect).max() > 0.1
    assert alone.attrs["held_fixed"] == ["child_idx", "age", "extra"]


def test_an_interaction_inside_the_model_needs_no_description():
    with pm.Model() as built:
        t = pm.Data("treated", TREATED)
        score = pm.Normal("gain") * t + pm.Normal("more") * t * pm.Data("age", AGE_Z)
        pm.Bernoulli("words", logit_p=score, observed=np.ones(COUNT, int))
    d = draws(built)
    score = d["gain"].values[..., None] + d["more"].values[..., None] * AGE_Z
    expected = (1 / (1 + np.exp(-score)) - 0.5).mean(-1)
    np.testing.assert_allclose(average_effect(built, "words", "treated", d), expected, rtol=0, atol=1e-12)


def test_rows_can_be_a_mask_or_positions():
    built = trial_model()
    d = draws(built)
    mask = AGE > 10
    expected = by_formula(d, d["gain"].values[..., None], mask)
    for rows in (mask, list(np.flatnonzero(mask))):
        np.testing.assert_allclose(
            average_effect(built, "words", "treated", d, rows=rows), expected, rtol=0, atol=1e-12
        )


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (np.ones(5, bool), "needs 120 values"),
        (np.zeros(COUNT, bool), "at least one row"),
        ([], "at least one row"),
        ([COUNT], "from 0 to 119"),
        ([-1], "from 0 to 119"),
        (TREATED, "must be a mask"),
    ],
)
def test_rows_that_do_not_fit_are_refused(rows, message):
    built = trial_model()
    with pytest.raises(ValueError, match=message):
        average_effect(built, "words", "treated", draws(built), rows=rows)


def test_a_dose_can_go_between_any_two_values():
    dose = np.linspace(0, 3, COUNT)
    built = trial_model(treated=dose)
    d = draws(built)
    low, high = (average_effect(built, "words", "treated", d, low=0, high=h) for h in (1.5, 3))
    both = average_effect(built, "words", "treated", d, low=1.5, high=3)
    np.testing.assert_allclose(low + both, high, rtol=0, atol=1e-12)


@pytest.mark.parametrize("form", ["dataset", "tree", "group of a tree"])
def test_the_draws_can_come_with_saved_scores_or_in_a_tree(form):
    built = trial_model()
    d = draws(built)
    expected = average_effect(built, "words", "treated", d)
    saved = d.assign(score=(("chain", "draw", "row"), np.zeros((2, 25, COUNT))))
    tree = xr.DataTree.from_dict({"posterior": saved, "prior": saved * 0})
    posterior = {"dataset": saved, "tree": tree, "group of a tree": tree["posterior"]}[form]
    np.testing.assert_array_equal(average_effect(built, "words", "treated", posterior), expected)


@pytest.mark.parametrize(
    ("product", "treated", "reason"),
    [
        pytest.param(TREATED * AGE, TREATED, "'extra' is a product of treated and age", id="product"),
        pytest.param((TREATED - 0.4) * AGE_Z, TREATED, "'extra' is a product of treated and age", id="both centered"),
        pytest.param(3 - 1e-4 * TREATED * AGE, TREATED, "'extra' is a product of treated and age", id="rescaled"),
        pytest.param(1e5 * TREATED * AGE, 1e5 * TREATED, "'extra' is a product of treated and age", id="large"),
        pytest.param(TREATED * AGE_Z**2, TREATED, "'extra' varies at only one value of treated", id="curve of age"),
        pytest.param(TREATED * UNSEEN, TREATED, "'extra' varies at only one value of treated", id="not an input"),
        pytest.param(TREATED * (AGE > 10), TREATED, "'extra' varies at only one value of treated", id="band of age"),
        pytest.param(1 - TREATED, TREATED, "'extra' is calculated from treated", id="the other arm"),
        pytest.param(UNSEEN**2, UNSEEN, "'extra' is calculated from treated", id="square of a dose"),
        pytest.param(UNSEEN * AGE, UNSEEN, "'extra' is a product of treated and age", id="product with a dose"),
        pytest.param(
            np.column_stack([UNSEEN, TREATED * np.sin(AGE)]),
            TREATED,
            "a column of 'extra' varies at only one value of treated",
            id="several columns",
        ),
        pytest.param(
            np.column_stack([UNSEEN, (TREATED - 0.5) * UNSEEN]),
            TREATED,
            "a column of 'extra' is a product of treated and extra",
            id="beside its partner",
        ),
    ],
)
def test_an_input_calculated_from_the_treatment_is_refused(product, treated, reason):
    assert f"- {reason}\n" in refusal(trial_model(product, treated=treated))


def test_a_treatment_coded_as_plus_and_minus_needs_one_description():
    """Either column could be the product of the other, so both are named until one is described."""
    coded = TREATED - 0.5
    built = trial_model(coded * AGE_Z, treated=coded)
    assert "'age' is a product of treated and extra" in refusal(built)
    assert accepted(built, low=-0.5, high=0.5, columns={"extra": lambda t: t * AGE_Z}) == ["child_idx", "age"]


def test_an_array_with_no_name_is_refused():
    built = trial_model(TREATED * AGE, wrap=lambda _, value: pytensor.tensor.as_tensor(value))
    with pytest.warns(UserWarning, match="no name") as caught:
        message = refusal(built)
    assert "- an array with no name is a product of treated and age\n" in message
    assert {w.filename for w in caught} == {__file__}


def test_a_smooth_curve_with_its_own_copy_of_the_treatment():
    dose = np.linspace(0, 3, COUNT)

    def curve(copy):
        with pm.Model() as built:
            t = pm.Data("treated", dose)
            smooth = pm.gp.HSGP(m=[4], c=1.5, cov_func=pm.gp.cov.ExpQuad(1, ls=1.0))
            at = {"none": t[:, None], "unnamed": dose[:, None]}
            at = at[copy] if copy in at else pm.Data(copy, dose[:, None])
            score = pm.Normal("gain") * t + smooth.prior("smooth", X=at)
            pm.Normal("words", score, 1, observed=np.zeros(COUNT))
        return built

    with pytest.warns(UserWarning, match="no name"):
        assert "- an array with no name is calculated from treated\n" in refusal(curve("unnamed"))
    named = curve("dose")
    assert "- 'dose' is calculated from treated\n" in refusal(named)
    d = draws(named)
    described = average_effect(named, "words", "treated", d, columns={"dose": lambda t: t[:, None]})
    np.testing.assert_allclose(described, average_effect(curve("none"), "words", "treated", d), rtol=0, atol=1e-12)
    assert np.abs(described - d["gain"]).max() > 0.01


@pytest.mark.parametrize("extra", [UNSEEN, (UNSEEN > 0.5).astype(float), AGE_Z**2, AGE_Z * UNSEEN, np.ones(COUNT)])
def test_other_inputs_are_left_alone(extra):
    assert accepted(trial_model(extra)) == ["child_idx", "age", "extra"]


def test_an_index_that_only_varies_when_treated_is_left_alone():
    """A trial where only the first period has untreated rows, so the period varies only among the treated."""
    period = np.where(TREATED == 0, 0, np.arange(COUNT) % 3)
    with pm.Model() as built:
        score = (
            pm.Normal("gain") * pm.Data("treated", TREATED) + pm.Normal("by", shape=3)[pm.Data("period_idx", period)]
        )
        pm.Normal("words", score, 1, observed=np.zeros(COUNT))
    d = draws(built)
    np.testing.assert_allclose(average_effect(built, "words", "treated", d), d["gain"], rtol=0, atol=1e-12)


def test_one_value_for_each_child():
    """The treatment and an interaction can have a row for each child, which the model spreads over the observations."""
    treated, need = np.arange(CHILDREN) % 2.0, PICK.normal(size=CHILDREN)
    with pm.Model() as built:
        child = pm.Data("child_idx", CHILD)
        score = pm.Normal("gain") * pm.Data("treated", treated)[child] + pm.Normal("per") * pm.Data("need", need)[child]
        score = score + pm.Normal("more") * pm.Data("treated_need", treated * need)[child]
        pm.Normal("words", score, 1, observed=np.zeros(COUNT))
    assert "'treated_need' is a product of treated and need" in refusal(built)
    d = draws(built)
    effect = average_effect(built, "words", "treated", d, columns={"treated_need": lambda t: t * need})
    np.testing.assert_allclose(effect, d["gain"] + d["more"] * need[CHILD].mean(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("multiply_first", [False, True])
def test_several_values_for_each_child(multiply_first):
    """The model can spread the values of each child over the observations before or after it multiplies them."""
    treated, needs = np.arange(CHILDREN) % 2.0, PICK.normal(size=(CHILDREN, 2))
    with pm.Model() as built:
        child = pm.Data("child_idx", CHILD)
        product, more = pm.Data("treated_needs", treated[:, None] * needs), pm.Normal("more", shape=2)
        added = pm.math.dot(product, more)[child] if multiply_first else pm.math.dot(product[child], more)
        score = pm.Normal("gain") * pm.Data("treated", treated)[child] + added
        pm.Normal("words", score, 1, observed=np.zeros(COUNT))
    assert "a column of 'treated_needs' varies at only one value of treated" in refusal(built)
    d = draws(built)
    effect = average_effect(built, "words", "treated", d, columns={"treated_needs": lambda t: t[:, None] * needs})
    np.testing.assert_allclose(effect, d["gain"] + d["more"].values @ needs[CHILD].mean(0), rtol=0, atol=1e-12)


def test_a_treatment_that_picks_a_parameter():
    arm = TREATED.astype(int)
    with pm.Model() as built:
        pm.Normal("words", pm.Normal("arm", shape=3)[pm.Data("treated", arm)], 1, observed=np.zeros(COUNT))
    d = draws(built)
    effect = average_effect(built, "words", "treated", d, low=0, high=2)
    np.testing.assert_allclose(effect, d["arm"][..., 2] - d["arm"][..., 0], rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match=r"'treated' holds the type int\d+, which cannot hold"):
        average_effect(built, "words", "treated", d, high=0.5)


def test_what_the_check_can_miss():
    """A centered treatment times something that the model does not hold looks like any other input."""
    assert "extra" in accepted(trial_model((TREATED - 0.5) * UNSEEN))


@pytest.mark.parametrize(
    "wrong", [lambda t: t * AGE, lambda t: (t * AGE_Z)[:5], lambda t: 0.0], ids=["values", "rows", "one number"]
)
def test_a_description_that_does_not_match_the_data_is_refused(wrong):
    built = trial_model(TREATED * AGE_Z)
    with pytest.raises(ValueError, match="function for 'extra' does not give the values"):
        average_effect(built, "words", "treated", draws(built), columns={"extra": wrong})


MIXES = "changes when treated changes in other rows"


@pytest.mark.parametrize("treated", [TREATED, np.arange(COUNT) % 2.0], ids=["in blocks", "alternating"])
def test_a_description_that_mixes_rows_is_refused(treated):
    """It gives the fitted values, but once every row has the same treatment, `t - t.mean()` is zero."""
    built = trial_model((treated - treated.mean()) * AGE_Z, treated=treated)
    with pytest.raises(ValueError, match=MIXES):
        average_effect(built, "words", "treated", draws(built), columns={"extra": lambda t: (t - t.mean()) * AGE_Z})
    d = draws(built)
    effect = average_effect(built, "words", "treated", d, columns={"extra": lambda t: (t - treated.mean()) * AGE_Z})
    untreated = d["start"].values[..., None] + d["child"].values[..., CHILD] + d["per_year"].values[..., None] * AGE
    scores = [untreated + d["gain"].values[..., None] * t + d["more"].values * (t - 0.5) * AGE_Z for t in (0, 1)]
    without, with_it = (20 / (1 + np.exp(-score)) for score in scores)
    np.testing.assert_allclose(effect, (with_it - without).mean(-1), rtol=0, atol=1e-12)


def test_a_description_that_centers_within_each_child_is_refused():
    treated = (UNSEEN > 0).astype(float)

    def within(t):
        return t - np.array([t[i == CHILD].mean() for i in range(CHILDREN)])[CHILD]

    built = trial_model(within(treated), treated=treated)
    with pytest.raises(ValueError, match=MIXES):
        average_effect(built, "words", "treated", draws(built), columns={"extra": within})


@pytest.mark.parametrize(
    "use",
    [
        pytest.param(lambda t: t - t.mean(), id="centered"),
        pytest.param(lambda t: t / t.std(), id="scaled"),
        pytest.param(
            lambda t: pm.gp.Latent(cov_func=pm.gp.cov.ExpQuad(1, ls=1.0)).prior("curve", X=t[:, None]),
            id="Gaussian process",
            marks=pytest.mark.filterwarnings("ignore:Detected variables likely created by GP objects"),
        ),
    ],
)
def test_a_model_that_mixes_rows_is_refused(use):
    with pm.Model() as built:
        pm.Normal("words", pm.Normal("gain") * use(pm.Data("treated", TREATED)), 1, observed=np.zeros(COUNT))
    with pytest.raises(ValueError, match=MIXES):
        accepted(built)


@pytest.mark.parametrize(
    ("build", "changed"),
    [
        pytest.param(lambda t: pm.Normal("m", pm.Normal("a") * t, 1), "m", id="latent"),
        pytest.param(lambda t: pm.Normal("m", pm.Normal("a") * t, 1, observed=UNSEEN), "m", id="observed"),
        pytest.param(lambda t: pm.Normal("k", pm.Normal("m", pm.Normal("a") * t, 1), 1), "m, k", id="two steps"),
        pytest.param(lambda t: pm.Normal("b", 0, 1 / t.std()) * t, "b", id="prior"),
    ],
)
def test_a_random_variable_that_the_treatment_changes_is_refused(build, changed):
    """The draws hold its values under the observed treatment, so the effect through it would be lost."""
    with pm.Model() as built:
        t = pm.Data("treated", TREATED)
        pm.Normal("words", pm.Normal("gain") * t + build(t), 1, observed=np.zeros(COUNT))
    with pytest.raises(ValueError, match=f"treated changes {changed}, which words depends on"):
        accepted(built)


def test_a_random_variable_that_a_described_input_changes_is_refused():
    with pm.Model() as built:
        t, product = pm.Data("treated", TREATED), pm.Data("extra", TREATED * AGE_Z)
        pm.Normal("words", pm.Normal("gain") * t + pm.Normal("m", product, 1), 1, observed=np.zeros(COUNT))
    with pytest.raises(ValueError, match="treated changes m, which words depends on"):
        accepted(built, columns={"extra": lambda t: t * AGE_Z})


def test_a_random_variable_that_only_takes_its_size_from_the_treatment_is_left_alone():
    with pm.Model() as built:
        t = pm.Data("treated", TREATED, dims="row")
        score = pm.Normal("gain") * t + pm.Normal("noise", dims="row") + pm.Normal("more", shape=t.shape)
        pm.Normal("words", score, 1, observed=np.zeros(COUNT))
    d = draws(built)
    np.testing.assert_allclose(average_effect(built, "words", "treated", d), d["gain"], rtol=0, atol=1e-12)


def test_an_observed_covariate_keeps_its_values():
    """PyMC would otherwise draw new values for it."""
    with pm.Model() as built:
        other = pm.Normal("other", pm.Normal("average"), 1, observed=AGE_Z)
        score = pm.Normal("gain") * pm.Data("treated", TREATED) + other
        pm.Poisson("words", pm.math.exp(score), observed=np.ones(COUNT, int))
    d = draws(built)
    effect = average_effect(built, "words", "treated", d)
    np.testing.assert_allclose(effect, (np.exp(d["gain"]) - 1) * np.exp(AGE_Z).mean(), rtol=0, atol=1e-12)
    assert effect.attrs["held_fixed"] == ["other"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"treatment": "age_z"}, "'age_z' is not a pm.Data input of words. Choose from treated, child_idx, age"),
        ({"fixed": ["agee"]}, "'agee' is not another pm.Data input"),
        ({"fixed": ["treated"]}, "'treated' is not another pm.Data input"),
        ({"columns": {"agee": lambda t: t}}, "'agee' is not another pm.Data input"),
        ({"outcome": "gain"}, "not an observed variable"),
    ],
)
def test_a_wrong_name_is_refused(change, message):
    built = trial_model()
    arguments = {"outcome": "words", "treatment": "treated"} | change
    with pytest.raises(ValueError, match=message):
        average_effect(built, posterior=draws(built), **arguments)


def test_a_treatment_that_never_varies_is_refused():
    with pytest.raises(ValueError, match="same value in every row"):
        accepted(trial_model(treated=np.ones(COUNT)))


def test_a_treatment_that_cannot_be_compared_by_row_is_refused():
    with pm.Model() as built:
        pm.Normal("words", pm.Normal("gain") * pm.Data("treated", 1.0), 1, observed=np.zeros(COUNT))
    with pytest.raises(ValueError, match="one value for each row of words"):
        accepted(built)


def test_an_outcome_with_no_expected_value_is_refused():
    built = trial_model(
        outcome=lambda score: pm.Censored(
            "words", pm.Normal.dist(score, 1), lower=0, upper=None, observed=np.ones(COUNT)
        )
    )
    with pytest.raises(NotImplementedError, match="no mean"):
        accepted(built)


def test_single_precision():
    with pytensor.config.change_flags(floatX="float32"):
        built = trial_model(TREATED * AGE_Z, age=AGE_Z)
        assert "'extra' is a product of treated and age" in refusal(built)
        assert accepted(built, columns={"extra": lambda t: t * AGE_Z}) == ["child_idx", "age"]


def test_the_model_is_not_changed():
    built = trial_model(TREATED * AGE_Z)
    average_effect(built, "words", "treated", draws(built), columns={"extra": lambda t: t * AGE_Z})
    np.testing.assert_array_equal(built["treated"].get_value(), TREATED)
    np.testing.assert_array_equal(built["extra"].get_value(), TREATED * AGE_Z)
    assert "average_expected_outcome" not in built.named_vars


def test_the_examples_in_the_readme_run(capsys):
    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    graph, *_ = re.findall(r"```python\n(.*?)```", text, re.DOTALL)
    section = re.search(r"### Read the inputs from a PyMC model\n.*?(?=\n## )", text, re.DOTALL)
    fit, *after = re.findall(r"```python\n(.*?)```", section.group(), re.DOTALL)
    names = {"tutored": TREATED, "attainment": AGE_Z, "passed": (UNSEEN > 0).astype(int)}
    exec(graph, names)
    exec(fit, names)
    names["posterior"] = draws(names["model"])
    capsys.readouterr()
    for block in after:
        exec(block, names)
    assert len(after) == 2
    assert len(capsys.readouterr().out.split()) == 2
    assert names["held"] == ["prior"]
