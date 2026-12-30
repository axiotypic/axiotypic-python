"""Compare every answer with the ones that DAGitty gave."""

from itertools import chain, combinations

import pytest
from axiotypic.causal import Code, DagittyError, read_dagitty


def subsets(names):
    return chain.from_iterable(combinations(names, n) for n in range(len(names) + 1))


def test_adjustment(graph, record):
    observed = [v for v in graph.variables if v not in graph.latent]
    assert record["adjustment"] or len(observed) < 2
    for answer in record["adjustment"]:
        effect = graph.total_effect(answer["treatment"], answer["outcome"])
        rest = [v for v in observed if v not in (effect.treatment, effect.outcome)]
        valid = {frozenset(s) for s in answer["valid"]}
        for chosen in subsets(rest):
            check = effect.check(chosen)
            assert check.passed == (frozenset(chosen) in valid), str(check)
        found = list(effect.minimal_sets())
        assert len(found) == len(set(found))
        assert set(found) == {frozenset(s) for s in answer["minimal"]}


def test_optimal_set_is_valid_and_needs_no_latent_variable(graph, record):
    for answer in record["adjustment"]:
        best = graph.total_effect(answer["treatment"], answer["outcome"]).optimal_set()
        assert best is None or sorted(best) in [sorted(s) for s in answer["valid"]]
        reaches = answer["outcome"] in next(
            r["descendants"] for r in record["relatives"] if r["variable"] == answer["treatment"]
        )
        if reaches and answer["valid"] and not graph.latent:
            assert best is not None


def test_dagitty_text(case):
    # .NET refuses <->, as its reader has no variable for the shared cause. Here it becomes a latent variable.
    shared = [a for a in case["arrows"] if a["mark"] == "<->"]
    if case["line"] and not shared:
        with pytest.raises(DagittyError) as error:
            read_dagitty(case["text"])
        assert (error.value.line, error.value.column) == (case["line"], case["column"])
        return

    read = read_dagitty(case["text"])
    causes = [f"cause of {a['from']} and {a['to']}" for a in shared]
    arrows = [(c, a[end]) for c, a in zip(causes, shared, strict=True) for end in ("from", "to")]
    arrows += [(a["from"], a["to"]) for a in case["arrows"] if a not in shared]
    assert sorted(read.graph.variables) == sorted(case["variables"] + causes)
    assert sorted(read.graph.arrows) == sorted(arrows)
    assert sorted(read.graph.latent) == sorted(case["latent"] + causes)
    assert sorted(read.treatments) == sorted(case["treatments"])
    assert sorted(read.outcomes) == sorted(case["outcomes"])
    assert sorted(read.adjusted) == sorted(case["adjusted"])


def test_every_failure_has_a_reason(graph, record):
    for answer in record["adjustment"]:
        effect = graph.total_effect(answer["treatment"], answer["outcome"])
        for name in graph.variables:
            if name in (effect.treatment, effect.outcome):
                continue
            check = effect.check([name])
            assert (Code.LATENT_INPUT in check.codes) == (name in graph.latent)
            for finding in check.findings:
                assert finding.message
                assert set(finding.variables) <= set(graph.variables)
