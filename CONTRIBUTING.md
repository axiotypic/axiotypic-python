# Contribute a change

For a bug, [open an issue](https://github.com/axiotypic/axiotypic-python/issues/new/choose) or go straight to a pull
request. For a feature or a change to a public API, open an issue first and wait until a maintainer agrees. For a security
problem, follow the [security policy](SECURITY.md) instead.

## Set up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), and Git 2.30 or later, which can read commit IDs
of 64 characters. Then:

```shell
uv run pytest
```

This installs Python and everything else the first time. CI also runs these:

| Command | What it does |
| --- | --- |
| `uv run ruff check` | Checks the code. Add `--fix` to correct what it can. |
| `uv run ruff format` | Corrects the format |
| `uv run --group pymc pytest` | Also runs the tests that need PyMC |
| `uv run --group pymc mypy` | Checks the types |
| `pnpm install`, then `pnpm lint` | Checks Markdown and spelling. This needs Node.js 26 and [pnpm](https://pnpm.io/installation). |

## Rules

- **Use what Python has.** Build on libraries that researchers already use. A package here should add something that they
  lack.
- **Same behavior as .NET.** A package with a counterpart in
  [axiotypic-dotnet](https://github.com/axiotypic/axiotypic-dotnet) gives the same results. Where it does more or less,
  its README says so and a test covers it.
- **Dependencies.** A package needs as few as it can. A modeling or data frame library goes in an extra, so that nobody
  has to install PyMC to check a graph.
- **Data frames.** Take column names or arrays, not one library's data frame. Then pandas, Polars and Arrow all work.
- **Errors.** A message says where a problem is. It can name a column but never contains the data, which can be personal.
- **Types.** Every public function has type hints, and `mypy --strict` passes.
- **Tests.** A bug fix needs a test that fails without it.
- **Commits and pull requests.** Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), with the
  package as the scope, such as `fix(causal): …`. Mark a breaking change with `!` and explain it in the body. If AI wrote
  any of a pull request, say so in its description.

`docs/agents`, the skills and some files at the root are copies from
[axiotypic/standards](https://github.com/axiotypic/standards), which a check in CI protects. Change them there.

## Test data from .NET

`test-data/axiotypic-dotnet` holds files from axiotypic-dotnet, in a folder for each family there. `source.json` names
them and the commit. Both repositories test them. To change a case, change it there first. After it merges, copy the
files from a checkout of that repository:

```shell
uv run eng/copy_test_data.py ../axiotypic-dotnet origin/main
```

## Add a package

1. Copy `pyproject.toml` and `LICENSE` from `packages/causal` to a new folder in `packages`, and change the names. Put the
   code in `src/axiotypic/<name>`, with an empty `py.typed`. Do not add `src/axiotypic/__init__.py`, because every package
   shares that namespace.
2. Add the package to `dev`, `tool.uv.sources`, `mypy_path` and mypy's `files` in the root `pyproject.toml`, and to the
   table in [README.md](README.md).
3. Write its `README.md`, then run `uv lock`.

Every package shares one version, which follows [Semantic Versioning](https://semver.org). Before 1.0.0, a breaking change
or a feature raises the second number, and a fix raises the third.
