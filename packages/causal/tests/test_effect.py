import pytest
from axiotypic.causal import CausalCheckError, CausalGraph, Code


def test_a_shared_cause_must_be_adjusted_for(tutoring):
    effect = tutoring.total_effect("tutoring", "passed")
    check = effect.check()
    assert not check.passed
    (finding,) = check.findings
    assert finding.code is Code.OPEN_BACK_DOOR
    assert finding.variables == ("prior",)
    assert finding.path == "tutoring <- prior -> passed"
    assert effect.check(["prior"]).require().findings == ()
    assert list(effect.minimal_sets()) == [{"prior"}]
    assert effect.optimal_set() == {"prior"}


def test_a_mediator_and_a_shared_effect_must_not_be(tutoring):
    effect = tutoring.total_effect("tutoring", "passed")
    assert effect.check(["prior", "practice"]).codes == {Code.BLOCKED_CAUSAL_PATH}
    check = effect.check(["prior", "reply"])
    assert check.codes == {Code.OUTCOME_DESCENDANT, Code.OPENED_COLLIDER}
    with pytest.raises(CausalCheckError, match="passed affects reply"):
        check.require()


def test_the_report_reads_as_text(tutoring):
    text = str(tutoring.total_effect("tutoring", "passed").check(["practice"]))
    assert text.splitlines()[0] == "Fail: effect of tutoring on passed, given practice"
    assert "Path: tutoring -> practice -> passed" in text


def test_a_randomized_treatment_still_rejects_mediators():
    # Nothing causes the treatment here, so a rule that looks only at its causes would accept any set.
    graph = CausalGraph.from_dagitty("dag { arm -> sessions -> reading ability -> {sessions reading} }")
    effect = graph.total_effect("arm", "reading")
    assert effect.check().passed
    assert effect.check(["sessions"]).codes == {Code.BLOCKED_CAUSAL_PATH, Code.OPENED_COLLIDER}


def test_a_latent_shared_cause_can_be_set_aside_only_by_name():
    graph = CausalGraph.from_dagitty(
        "dag { ability [latent] ability -> {letters words} age -> {letters words} letters -> words }"
    )
    effect = graph.total_effect("letters", "words")
    assert list(effect.minimal_sets()) == []
    assert effect.check(["age"]).findings[0].path == "letters <- ability -> words"

    assumed = graph.without_latent("ability").total_effect("letters", "words").check(["age"])
    assert assumed.passed
    assert assumed.set_aside == ("ability",)
    assert "Assumes no confounding by ability" in str(assumed)
    with pytest.raises(ValueError, match="not a latent variable"):
        graph.without_latent("age")


def test_a_data_set_can_lack_what_the_question_needs(tutoring):
    columns = ["child", "tutoring", "practice", "passed"]
    assert list(tutoring.observing(columns).total_effect("tutoring", "passed").minimal_sets()) == []
    named = {"attainment_band": "prior", "tutoring": "tutoring", "passed": "passed"}
    assert list(tutoring.observing(named).total_effect("tutoring", "passed").minimal_sets()) == [{"prior"}]


def test_no_causal_path_is_advisory():
    check = CausalGraph([("c", "a"), ("c", "b")]).total_effect("a", "b").check(["c"])
    assert check.passed
    assert check.codes == {Code.NO_CAUSAL_PATH}


def test_latent_ends_are_not_checked_further():
    effect = CausalGraph([("t", "y"), ("c", "t"), ("c", "y")], latent=["t"]).total_effect("t", "y")
    assert effect.check().codes == {Code.LATENT_ENDPOINT}
    assert list(effect.minimal_sets()) == []
    assert effect.optimal_set() is None


@pytest.mark.parametrize("names", [["passed"], ["tutoring"], ["Prior"]])
def test_a_wrong_name_is_an_error(tutoring, names):
    with pytest.raises(ValueError, match=r"Adjust for|not a variable"):
        tutoring.total_effect("tutoring", "passed").check(names)


def test_a_single_string_is_not_a_list_of_letters(tutoring):
    with pytest.raises(TypeError, match="several names"):
        tutoring.total_effect("tutoring", "passed").check("prior")
