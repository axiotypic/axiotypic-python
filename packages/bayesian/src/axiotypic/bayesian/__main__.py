"""List the variables in a file of saved draws, and write them as netCDF."""

import argparse
import io
import sys
from pathlib import Path

from axiotypic.bayesian import read_draws, write_netcdf


def main() -> None:
    """Run the command."""
    parser = argparse.ArgumentParser(
        prog="python -m axiotypic.bayesian", description="List the variables in a file of draws that Axiotypic saved."
    )
    parser.add_argument("draws", type=Path, help="the file of saved draws")
    parser.add_argument("--netcdf", type=Path, metavar="FILE", help="write the tree here, and replace any file")
    parser.add_argument(
        "--no-log-likelihood", action="store_true", help="omit saved log likelihoods, which can reveal responses"
    )
    arguments = parser.parse_args()
    # The encoding of a redirected output, such as cp1252 on Windows, may not have every letter of a name.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        tree = read_draws(arguments.draws, include_log_likelihood=not arguments.no_log_likelihood)
        if arguments.netcdf:
            if arguments.netcdf.exists() and arguments.netcdf.samefile(arguments.draws):
                raise ValueError("The netCDF file would replace the saved draws.")
            write_netcdf(tree, arguments.netcdf)
    except (ImportError, OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    for name, group in tree.children.items():
        print(name)
        for variable, draws in group.data_vars.items():
            sizes = ", ".join(f"{str(size)!r}: {length}" for size, length in draws.sizes.items())
            print(f"  {str(variable)!r} ({sizes})")


if __name__ == "__main__":
    main()
