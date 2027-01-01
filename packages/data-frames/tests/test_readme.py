"""Run the examples in the README with the survey that .NET wrote."""

import re
import shutil
from pathlib import Path

README = Path(__file__).parents[1] / "README.md"


def test_the_examples_print_what_the_readme_says(capsys, monkeypatch, tmp_path):
    shutil.copy(Path(__file__).parents[3] / "test-data" / "axiotypic-dotnet" / "numerics" / "survey.arrow", tmp_path)
    monkeypatch.chdir(tmp_path)
    text = README.read_text(encoding="utf-8")
    names = {}
    for block in re.findall(r"```python\n(.*?)```", text, re.DOTALL):
        exec(block, names)
    outputs = re.findall(r"```text\n(.*?)```", text, re.DOTALL)
    assert len(outputs) == 3
    assert capsys.readouterr().out == "".join(outputs)
