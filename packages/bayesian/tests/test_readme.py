"""Run the examples in the README with fits that .NET saved."""

import re
import shutil
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from axiotypic.bayesian import read_draws
from saved_files import FILES, needs_netcdf

README = Path(__file__).parents[1] / "README.md"
# The file that each name in the README stands for.
EXAMPLES = {"schools": "hierarchical", "pooled": "pooled", "regression": "scored", "curve": "curve"}


@needs_netcdf
@pytest.mark.filterwarnings("ignore:Estimated shape parameter of Pareto:UserWarning")
def test_the_examples_run(capsys, monkeypatch, tmp_path):
    for name, file in EXAMPLES.items():
        shutil.copy(FILES / f"{file}.axiotypic", tmp_path / f"{name}.axiotypic")
    monkeypatch.chdir(tmp_path)
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)
    # The tests do not need PyMC.
    blocks = [block for block in blocks if "import pymc" not in block]
    assert len(blocks) == 5
    names = {}
    for block in blocks:
        exec(block, names)
    printed = capsys.readouterr().out
    assert "school.slope1.effect[A]" in printed
    assert "elpd_diff" in printed
    error, tau = names["schools"]["constant_data/sigma"], names["schools"]["posterior/tau"]
    gap = names["schools"]["observed_data/obs"] - names["schools"]["posterior/mu"]
    exact = -0.5 * (np.log(2 * np.pi * (error**2 + tau**2)) + gap**2 / (error**2 + tau**2))
    assert np.allclose(names["scores"], exact.transpose("chain", "draw", "school"), rtol=0, atol=1e-9)
    with xr.open_datatree("schools.nc", engine="h5netcdf") as saved:
        assert set(saved.children) == {"posterior", "sample_stats"}
    assert set(names["tree"].children) >= {"posterior_predictive", "observed_data"}
    assert np.allclose(names["curve"], read_draws("curve.axiotypic")["posterior/grid"], rtol=0, atol=1e-12)
