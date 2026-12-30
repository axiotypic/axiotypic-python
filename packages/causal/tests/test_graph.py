import networkx as nx
import pytest
from axiotypic.causal import CausalGraph, DagittyError, read_dagitty


def test_a_cycle_is_an_error():
    with pytest.raises(ValueError, match="cycle: a -> b -> a"):
        CausalGraph([("a", "b"), ("b", "a")])


def test_networkx_round_trip():
    graph = CausalGraph([("a", "b")], variables=["c"], latent=["a"])
    copy = CausalGraph.from_networkx(graph.to_networkx(), latent=graph.latent)
    assert copy == graph
    assert hash(copy) == hash(graph)
    assert copy != graph.without_latent("a")
    with pytest.raises(nx.NetworkXError, match="Frozen"):
        graph._graph.add_edge("b", "c")


def test_dagitty_comments_are_skipped():
    text = "// A note with { and ->\ndag { a -> b // why\n/* c -> a */ b -> d }\n"
    assert read_dagitty(text).graph.arrows == (("a", "b"), ("b", "d"))


def test_a_shared_cause_that_nobody_measured_is_latent():
    graph = read_dagitty('dag { a <-> b a -> b {c d} <-> a [pos="1,2"] }').graph
    assert graph.latent == {"cause of a and b", "cause of c and a", "cause of d and a"}
    check = graph.total_effect("a", "b").check(["c"])
    assert check.findings[0].path == "a <- cause of a and b -> b"
    assert check.findings[0].variables == ()


@pytest.mark.parametrize("text", ["a <-> a", "a <-> b b <-> a", "'cause of a and b' a <-> b"])
def test_a_shared_cause_joins_two_variables_once(text):
    with pytest.raises(DagittyError, match=r"two variables|repeats|is needed"):
        read_dagitty("dag { " + text.replace("'", '"') + " }")


def test_two_shared_causes_never_become_one():
    # Both would be called "cause of a and b and c".
    with pytest.raises(DagittyError, match="two shared causes"):
        read_dagitty('dag { "a and b" <-> c  a <-> "b and c" }')


def test_a_lagged_arrow_from_a_fixed_variable_starts_at_the_second_wave():
    graph = CausalGraph([("ability", "words")], variables=["arm"])
    waves = graph.over_waves(["t1", "t2", "t3"], fixed=["arm", "ability"], lagged=[("arm", "words")], carry_over=False)
    assert set(waves.arrows) == {
        *(("ability", f"words_t{w}") for w in (1, 2, 3)),
        ("arm", "words_t2"),
        ("arm", "words_t3"),
    }


def test_waves_repeat_the_graph():
    graph = CausalGraph([("arm", "letters"), ("letters", "words"), ("ability", "words")], latent=["ability"])
    waves = graph.over_waves(["t1", "t2", "t3"], fixed=["arm", "ability"], lagged=[("words", "letters")])
    assert waves.latent == {"ability"}
    assert set(waves.arrows) == {
        *(("arm", f"letters_t{w}") for w in (1, 2, 3)),
        *(("ability", f"words_t{w}") for w in (1, 2, 3)),
        *((f"letters_t{w}", f"words_t{w}") for w in (1, 2, 3)),
        *((f"{v}_t{w}", f"{v}_t{w + 1}") for v in ("letters", "words") for w in (1, 2)),
        *((f"words_t{w}", f"letters_t{w + 1}") for w in (1, 2)),
    }
    # Reading at the first wave confounds letters and reading at the second.
    assert not waves.total_effect("letters_t2", "words_t2").check().passed
    assert waves.total_effect("letters_t2", "words_t2").check(["words_t1", "letters_t1"]).passed


@pytest.mark.parametrize(
    "options",
    [{"fixed": ["b"]}, {"fixed": ["typo"]}, {"lagged": [("b", "typo")]}, {"fixed": ["a"], "lagged": [("b", "a")]}],
)
def test_waves_that_make_no_sense_are_errors(options):
    with pytest.raises(ValueError, match=r"fixed|not a variable"):
        CausalGraph([("a", "b")]).over_waves(["t1", "t2"], **options)


@pytest.mark.parametrize("waves", [[], ["t1", "t1"], "t1"])
def test_waves_need_distinct_names(waves):
    with pytest.raises(ValueError, match="distinct"):
        CausalGraph([("a", "b")]).over_waves(waves)
