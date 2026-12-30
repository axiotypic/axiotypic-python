"""Open the draws that Axiotypic saved in .NET as the DataTree that ArviZ uses."""

from axiotypic.bayesian._draws import read_draws
from axiotypic.bayesian._file import SavedDrawsError
from axiotypic.bayesian._netcdf import write_netcdf

__all__ = ["SavedDrawsError", "read_draws", "write_netcdf"]
