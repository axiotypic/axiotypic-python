import json
from pathlib import Path

import pytest
from axiotypic.causal import CausalGraph

DATA = Path(__file__).parents[3] / "test-data" / "axiotypic-dotnet" / "causal"


def pytest_generate_tests(metafunc):
    if "record" in metafunc.fixturenames:
        records = json.loads((DATA / "graphs.json").read_text(encoding="utf-8"))["graphs"]
        metafunc.parametrize("record", records, ids=[r["name"] for r in records])
    if "case" in metafunc.fixturenames:
        metafunc.parametrize("case", json.loads((DATA / "dagitty.json").read_text(encoding="utf-8"))["cases"])


@pytest.fixture
def graph(record):
    """The graph that a record describes."""
    return CausalGraph(
        [(a["from"], a["to"]) for a in record["arrows"]],
        variables=[v["name"] for v in record["variables"]],
        latent=[v["name"] for v in record["variables"] if v["latent"]],
    )


@pytest.fixture
def tutoring():
    """Prior attainment is a shared cause, practice carries part of the effect, and both ends affect a reply."""
    return CausalGraph.from_dagitty(
        "dag { prior -> {tutoring passed} tutoring -> {practice passed reply} practice -> passed passed -> reply }"
    )
