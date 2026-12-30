import pytest
from axiotypic.causal import CausalGraph, Code


@pytest.fixture
def effect():
    return CausalGraph.from_dagitty(
        "dag { age -> {letters words} hearing -> {letters words} letters -> words }"
    ).total_effect("letters", "words")


NAMES = {"letters_post": "letters", "age": "age", "hearing_c": "hearing"}


def test_a_complete_model_passes(effect):
    check = effect.check_model(NAMES, declared=["age", "hearing"])
    assert check.passed
    assert check.adjustment == ("age", "hearing")


def test_a_covariate_dropped_while_fitting_is_found(effect):
    fitted = {k: v for k, v in NAMES.items() if k != "hearing_c"}
    check = effect.check_model(fitted, declared=["age", "hearing"])
    assert check.codes == {Code.SET_MISMATCH, Code.OPEN_BACK_DOOR}
    assert "the model lacks hearing" in str(check)
    assert "letters <- hearing -> words" in str(check)


def test_an_extra_covariate_differs_from_the_plan():
    effect = CausalGraph([("t", "y"), ("w", "y")]).total_effect("t", "y")
    assert effect.check_model(["t", "w"]).passed
    assert effect.check_model(["t", "w"], declared=[]).codes == {Code.SET_MISMATCH}


def test_every_input_must_be_placed(effect):
    check = effect.check_model({**NAMES, "child_idx": "child_idx"})
    assert check.codes == {Code.UNKNOWN_INPUT}
    check = effect.check_model({**NAMES, "child_idx": "child_idx"}, other=["child_idx"])
    assert check.passed
    assert check.other_inputs == ("child_idx",)
    assert "not checked: child_idx" in str(check)


def test_the_treatment_must_be_there_and_the_outcome_must_not(effect):
    assert Code.TREATMENT_ABSENT in effect.check_model(["age", "hearing"]).codes
    assert Code.OUTCOME_INPUT in effect.check_model(["letters", "age", "hearing", "words"]).codes


def test_a_coarse_confounder_is_adjusted_for_only_in_part(effect):
    names = {"letters": "letters", "age_band": "age", "hearing": "hearing"}
    check = effect.check_model(names, coarse=["age_band"])
    assert check.passed
    (finding,) = check.findings
    assert finding.code is Code.COARSE_INPUT
    assert finding.path == "letters <- age -> words"
    # The exact value is in the model too, so the band leaves nothing out.
    assert effect.check_model({**names, "age_months": "age"}, coarse=["age_band"]).findings == ()


def test_a_coarse_input_that_the_question_does_not_need_is_not_mentioned():
    effect = CausalGraph([("t", "y"), ("w", "y")]).total_effect("t", "y")
    assert effect.check_model(["t", "w"], coarse=["w"]).findings == ()


def test_coarse_inputs_on_the_same_path_do_not_hide_each_other():
    effect = CausalGraph.from_dagitty("dag { c1 -> {t c2} c2 -> y t -> y }").total_effect("t", "y")
    check = effect.check_model(["t", "c1", "c2"], coarse=["c1", "c2"])
    assert check.passed
    assert [(f.variables, f.path) for f in check.findings] == [
        (("c1",), "t <- c1 -> c2 -> y"),
        (("c2",), "t <- c1 -> c2 -> y"),
    ]
    # An exact value of either blocks the path.
    assert effect.check_model(["t", "c1", "c2"], coarse=["c2"]).findings == ()


def test_a_coarse_input_can_fail_to_block_a_path_that_adjustment_opened():
    effect = CausalGraph.from_dagitty("dag { t -> y a -> {t c} b -> {c y} c -> d }").total_effect("t", "y")
    (finding,) = effect.check_model(["t", "a", "d"], coarse=["a"]).findings
    assert (finding.code, finding.variables) == (Code.COARSE_INPUT, ("a",))
    assert finding.path == "t <- a -> c <- b -> y"
    assert effect.check_model(["t", "a", "b", "d"], coarse=["a"]).findings == ()


def test_a_coarse_input_is_not_blamed_for_a_variable_that_the_model_lacks():
    effect = CausalGraph.from_dagitty("dag { w -> {t y} t -> y v -> y }").total_effect("t", "y")
    assert effect.check_model(["t", "v"], coarse=["v"]).codes == {Code.OPEN_BACK_DOOR}


@pytest.mark.parametrize("option", ["coarse", "other"])
def test_options_name_inputs_of_the_model(effect, option):
    with pytest.raises(ValueError, match="not an input"):
        effect.check_model(NAMES, **{option: ["typo"]})
