# axiotypic-python

Open-source Python packages for research. They work with the libraries that you already use, such as PyMC, ArviZ and
networkx. Where a package has a counterpart in [axiotypic-dotnet](https://github.com/axiotypic/axiotypic-dotnet), both
give the same results.

| Package | What it does |
| --- | --- |
| [`axiotypic-bayesian`](packages/bayesian/README.md) | Opens a Bayesian fit from .NET in ArviZ, and scores how well a model predicts a new child or group |
| [`axiotypic-causal`](packages/causal/README.md) | Checks a model against a causal graph before you fit it, and says what is wrong |
| [`axiotypic-data-frames`](packages/data-frames/README.md) | Reads a data frame from .NET into pandas or Polars, with the labels of coded answers |

The packages have not reached version 1.0.0, so a new release can change an API.

## Install a package

The packages are not on PyPI yet, and have no release. Install one from the archive that GitHub makes of a commit. Put the
ID of a [commit on `main`](https://github.com/axiotypic/axiotypic-python/commits/main) in place of `COMMIT`:

```shell
uv add "axiotypic-causal @ https://github.com/axiotypic/axiotypic-python/archive/COMMIT.tar.gz#subdirectory=packages/causal"
```

For another package, change both names. Put any extras after the first one, such as `axiotypic-bayesian[arviz,netcdf]`.

An address that starts with `git+https` does not work, because uv
[cannot read a repository that uses SHA-256](https://github.com/astral-sh/uv/issues/22533).

The packages need Python 3.13 or later. All of them share one version.

## Contribute

See the [contributor guide](CONTRIBUTING.md) and the [security policy](SECURITY.md). The code has the
[MIT license](LICENSE).
