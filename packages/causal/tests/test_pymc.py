import pytest
from axiotypic.causal import CausalGraph, Code

pm = pytest.importorskip("pymc")
np = pytest.importorskip("numpy")

from axiotypic.causal.pymc import model_inputs  # noqa: E402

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
