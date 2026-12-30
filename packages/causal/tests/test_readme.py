"""Run the examples in the README, and compare what the first one prints."""

import re
from pathlib import Path
from types import SimpleNamespace

README = Path(__file__).parents[1] / "README.md"


def test_the_examples_run(capsys):
    text = README.read_text(encoding="utf-8")
    blocks = re.findall(r"```(python|text)\n(.*?)```", text, re.DOTALL)
    names = {"frame": SimpleNamespace(columns=["tutoring", "passed"])}
    ran = 0
    for language, block in blocks:
        if language == "text":
            assert capsys.readouterr().out == block
        elif "axiotypic.causal.pymc" not in block:
            exec(block, names)
            ran += 1
    assert ran == 5
    printed = capsys.readouterr().out
    assert "[frozenset({'prior'})]" in printed
    assert "This data set cannot answer the question by adjustment." in printed
