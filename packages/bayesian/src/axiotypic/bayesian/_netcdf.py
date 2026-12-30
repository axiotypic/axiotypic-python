"""Write a DataTree as netCDF without the loss of a name or a label."""

import importlib.util
import os
import tempfile
from pathlib import Path

import xarray as xr


def write_netcdf(tree: xr.DataTree, path: str | os.PathLike[str]) -> None:
    """Write a tree from `read_draws` as netCDF, and replace any file at the path.

    A failure leaves the earlier file as it was. This needs the `netcdf` extra.
    """
    if importlib.util.find_spec("h5netcdf") is None:
        raise ImportError("netCDF needs h5netcdf. Install axiotypic-bayesian with its netcdf extra.")
    path = Path(path)
    for group in tree.children.values():
        for name, variable in group.variables.items():
            texts = [name]
            for value in variable.attrs.values():
                texts.extend(value if isinstance(value, list) else [value])
            if variable.dtype.kind in "OU":
                texts.extend(variable.values.flat)
            if any(isinstance(text, str) and "\0" in text for text in texts):
                raise ValueError(f"netCDF cannot hold the null character in the names or labels of {name!r}.")

    # Without this, xarray declares NaN as the mark for a missing value. The file has no missing values.
    encoding = {
        f"/{key}": {name: {"_FillValue": None} for name, item in group.variables.items() if item.dtype.kind == "f"}
        for key, group in tree.children.items()
    }
    with tempfile.TemporaryDirectory(dir=path.absolute().parent) as directory:
        temporary = Path(directory) / "draws.nc"
        tree.to_netcdf(temporary, engine="h5netcdf", encoding=encoding)
        # The libraries can lose a name without an error. This reads the names and not the draws.
        with xr.open_datatree(temporary, engine="h5netcdf") as saved:
            for key, group in tree.children.items():
                if set(saved[key].variables) != set(group.variables):
                    raise ValueError(f"netCDF did not keep the name of every variable in the group {key!r}.")
        os.replace(temporary, path)
