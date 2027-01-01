# axiotypic-bayesian

This package does two things for a Bayesian analysis with [ArviZ](https://python.arviz.org/):

- It opens a fit from .NET. `Axiotypic.Statistics.Bayesian` saves its draws to a file, and this package reads that file
  as the [DataTree](https://docs.xarray.dev/en/stable/generated/xarray.DataTree.html) that ArviZ uses. It can also write
  the tree as netCDF, for other tools.
- It [scores a new child or group](#score-a-new-child-or-group) for a fit from PyMC, Stan or any other sampler.

## Open a fit from .NET

```python
import arviz as az
from axiotypic.bayesian import read_draws, write_netcdf

tree = read_draws("schools.axiotypic")
print(az.summary(tree, ci_prob=0.9))
az.plot_forest(tree)
write_netcdf(tree, "schools.nc")
```

For draws from the prior, add `group="prior"` to a call of ArviZ. Open the netCDF file with
`xarray.open_datatree("schools.nc")`.

The package needs only NumPy and xarray. The extra `arviz` adds ArviZ, and `netcdf` adds what `write_netcdf` needs. To
draw a plot, ArviZ also needs a plotting library, such as `arviz[matplotlib]`. See
[how to install a package](../../README.md#install-a-package).

On Python 3.15, leave out the extra `netcdf` for now. It needs h5py, which has no ready-made package for that version yet.

To list the variables in a file, or write it as netCDF, without any code:

```shell
python -m axiotypic.bayesian schools.axiotypic
python -m axiotypic.bayesian schools.axiotypic --netcdf schools.nc
```

## Before you share a tree or a netCDF file

Check what it reveals. A reader who knows the model can often work out a response from its log likelihoods and the
parameters. To leave out the `log_likelihood` group, use `read_draws(path, include_log_likelihood=False)` or the option
`--no-log-likelihood`.

The attribute `training_data` describes the original file. It is `derived` if that file has log likelihoods or variables
marked as having a value for each training row, and it stays so when you leave the log likelihoods out. Even if it is
`none`, group keys and element names can identify people. Predictions and observed values that you supply also go into
the tree.

## Leave one out and compare fits

In .NET, [save the log likelihoods](https://github.com/axiotypic/axiotypic-dotnet/blob/main/bayesian/Saved-draws.md#save-log-likelihoods-for-loo-and-waic)
with the fit. The tree then has each response in `log_likelihood`. For example, `y` has the dimensions `chain`, `draw` and
`y_row`. For totals by group, the last dimension is `y_group`, with the keys of the groups, and LOO leaves out a whole
group at a time.

```python
pooled = read_draws("pooled.axiotypic")
regression = read_draws("regression.axiotypic")
score = az.loo(pooled, var_name="y", pointwise=True)
print(score.elpd, score.pareto_k)
print(az.compare({"pooled": pooled, "regression": regression}, var_name="y"))
```

`var_name` chooses the response. Check that both fits use the same responses in the same order, because saved draws cannot
show it. Look at the estimates of Pareto k before you rely on a score.

If some measurements of a response are only known to be in a range, such as "above 40", the attribute `kind` of its log
likelihood is `censored`. Each of those rows then has the log of a probability, and each exact row the log of a density.
So also check that both fits have the same ranges.

## Score a new child or group

Leaving out one row predicts another row of a group that the model already knows. To score a prediction for a group that
it has never seen, such as a new child or school, average over the effects that a new group could have. At each draw,
`new_group_log_likelihood` multiplies the likelihoods of all rows of a group at one value of its effects. It then averages
those products over the normal distribution of the effects.

This example has one row for each of eight schools, and an effect for each school with the standard deviation `tau`:

```python
import numpy as np
from axiotypic.bayesian import new_group_log_likelihood

schools = az.load_arviz_data("centered_eight")


def log_likelihood(effect, *, y, mean, error):
    return -0.5 * np.log(2 * np.pi) - np.log(error) - 0.5 * ((y - mean - effect) / error) ** 2


scores = new_group_log_likelihood(
    log_likelihood,
    groups=schools["observed_data/school"],
    scales=[schools["posterior/tau"]],
    inputs={
        "y": schools["observed_data/obs"],
        "mean": schools["posterior/mu"],
        "error": schools["constant_data/sigma"],
    },
)
schools["log_likelihood/new_school"] = scores
print(az.loo(schools, var_name="new_school"))
```

The function gives the log likelihood of one row, with all constants. It gets the effect first, then the inputs by name.
Each is an array with one value for each of many rows and draws, so use functions that work on whole arrays. An input can
have one value for each row, for each draw or for both. The scores keep the chain and draw labels of the arrays from the
fit, so you can add them to a fit that you thinned.

If each child has a level and a slope, the function takes both effects, and `scales` has two standard deviations. Add
`correlation` if the model has one. PyMC can make the function:

```python
import pymc as pm
import pytensor
import pytensor.tensor as pt

level, slope, y, age, mean, precision = pt.dvectors("level", "slope", "y", "age", "mean", "precision")
p = pm.math.sigmoid(mean + level + slope * age)
words = pm.BetaBinomial.dist(alpha=p * precision, beta=(1 - p) * precision, n=20)
log_likelihood = pytensor.function([level, slope, y, age, mean, precision], pm.logp(words, y))
```

To check that you wrote the same likelihood as the model, call the function with the fitted effects. Compare the result
with the log likelihoods that PyMC calculates.

- **Which effects it accepts.** One or two normal effects with mean zero, which no other group shares. If the effects have
  a mean, add it inside the function. For three or more effects, refit the model without each group or fold.
- **Accuracy.** The average is a sum over evenly spaced points around the peak. The number of points grows until that
  changes the logarithm by no more than 1e-6, and a shifted set of points agrees. If it does not settle, the call
  raises an `ArithmeticError` and returns nothing. A likelihood with a jump does this, and one with a very narrow peak on
  top of a wide one can.
- **Its limit.** It looks for one peak. It can miss a second one that is far away, or a narrow one on the side of a wide
  one. The score is then too low, and there is no error. See [the models at risk](#mixtures-with-a-narrow-part).
- **Time.** At each draw, it calculates each row about 60 times for one effect and about 1,100 times for two. A
  beta-binomial model with 100 rows and 1,000 draws took about 1 second for one effect and 15 for two, on one processor
  core. To save time, score every fifth draw, for example.
- **Fits from .NET.** A saved file does not have the likelihood. Average
  [in .NET](https://github.com/axiotypic/axiotypic-dotnet/blob/main/bayesian/Held-out-data.md#score-an-entire-new-group)
  before you save the fit, or write the function here.

An average over a few simulated effects can be far too low, because it can miss the values that fit a group well. That
can also cause high estimates of Pareto k.

### Mixtures with a narrow part

A mixture can have a narrow part for most responses and a wide part for outliers. Its likelihood then has a narrow peak
on a wide one, and `new_group_log_likelihood` can miss the narrow one. In tests with normal parts, some scores were
wrong when the standard deviation of the narrow part was about 20 times smaller than those of the wide part and the
effect. At 100 times smaller, more than half were wrong for groups of one row. With two effects, some calls raised an
error and others gave a wrong score. A Student-t likelihood, which also allows outliers, gave correct scores in similar
tests with one effect.

If each group has one row, score each part by itself. Then add the averages, where `share` is the share of the narrow
part:

```text
np.logaddexp(np.log(share) + narrow_scores, np.log1p(-share) + wide_scores)
```

That is wrong for groups with more rows, because each row can come from either part. Compare some of those scores with a
sum over a much finer grid, or refit the model without each group or fold.

## Compare predictions with observations

The file has no predictions and no observed responses. Pass them to `read_draws` with the names of the responses. This
example simulates new observations for a model with an intercept and a standard deviation of 1:

```python
y = np.array([0.5, 1.5, 1.0])
mean = pooled["posterior/mean"].values
predicted = np.random.default_rng(7).normal(mean[..., None], 1, size=(*mean.shape, len(y)))
tree = read_draws("pooled.axiotypic", posterior_predictive={"y": predicted}, observed_data={"y": y})
az.plot_ppc_dist(tree, kind="ecdf", num_samples=10)
```

Give finite numbers in the order of the fitted rows. Predictions have the shape `(chains, draws, rows)` and observations
have the shape `(rows,)`. The names and the numbers of rows must match each other. The numbers of rows must also match any
log likelihoods that the file has for each row.

## What the tree holds

| Draws in .NET | Groups | Sample dimensions |
| --- | --- | --- |
| `PriorDraws` | `prior` | `chain`, `draw` |
| `Posterior` | `posterior`, `sample_stats`, and `log_likelihood`, `posterior_predictive` and `observed_data` if they exist | `chain`, `draw` |
| `ResampledPosterior` | `posterior` | `sample` |
| `UpdatedPosterior` | Refused, because the draws have weights and ArviZ would ignore them | |
| `ImportedPosterior`, and any draws that began with one | Refused | |

For weighted draws that did not begin with an import, call `Resample()` in .NET, save the result and open that file.

**`sample_stats`** has `lp`, `energy`, `acceptance_rate`, `tree_depth`, `n_steps` and `diverging` for each draw.

**Labels.** Each dimension keeps its name. Its labels are the column names of a design, the group keys or the element
names, or else the positions from 0. A group effect has the attribute `design_column`, the column that it multiplies.

**Proportions.** A set of proportions has every share, also the last one, which the others determine. If each group has
its own set, one dimension holds them all, with labels such as `A, speech` for the share `speech` of child `A`.

**Tables of effects.** One dimension holds the cells of a table, with labels such as `2024, small`.

**Approximate curves.** The coefficients of a curve have the attributes `curve_center`, `curve_half_width` and
`curve_kernel`. With them you can calculate the curve at any input in its interval:

```python
coefficients = read_draws("curve.axiotypic")["posterior/trend.coefficients"]
center, half_width = coefficients.attrs["curve_center"], coefficients.attrs["curve_half_width"]
inputs = np.array([0.5, 4, 8])
waves = np.arange(1, coefficients.shape[-1] + 1)
angles = np.pi * waves * (inputs[:, None] - center + half_width) / (2 * half_width)
curve = coefficients.values @ (np.sin(angles) / np.sqrt(half_width)).T  # chains, draws, inputs
```

**What it leaves out.** The tree does not have the values on the sampler's own scale, the largest energy increase of each
transition, the likelihood that .NET recorded for each response, or the checks of an update.

### Names that change

**Dimensions.** Two dimensions with the same name and the same labels become one. If the labels or their order differ, the
first keeps its name, such as `item`, and the others become `item_2`, `item_3` and so on. Two dimensions without labels
stay apart, because nothing shows that their elements match.

**Repeated columns.** If a design has two columns with one name, their labels get positions, such as `Intercept (0)` and
`Intercept (1)`. The attribute `saved_labels` has the names from the file.

**Reserved names.** Some names would make a variable disappear or cause an error:

| Name in the file | Reason | Name in the tree |
| --- | --- | --- |
| A dimension with the name of a variable | A tree has one list of names for both | `item_2` |
| `chain`, `draw`, `sample` | ArviZ uses them for the draws | `sample_2` |
| `ci_bound`, `label`, `summary` | `az.summary` adds dimensions with these names | `summary_2` |
| `__values__` | xarray reads it from netCDF as a variable with no name | `__values___2` |
| `.`, `..` | They mean a group | `_` |
| Any name with `/` or a null character | `/` separates groups, and netCDF cannot hold a null character | `cost_benefit` |
| Any name with `_nc4_non_coord_` | h5netcdf removes this text | `_nc4-non_coord_` in its place |

A warning says when a variable gets another name, and the attribute `saved_name` has the name from the file.
`write_netcdf` raises an error rather than lose a name or a label.

## Resampled draws

These draws are in no order, so an effective sample size means nothing for them. The tree gives them one dimension,
`sample`, and `az.summary(tree)`, `az.rhat(tree)`, `az.ess(tree)` and `az.mcse(tree)` then raise an error. For means and
intervals, use `az.summary(tree, kind="stats", sample_dims="sample")`.

**Do not use `az.ess` or `az.mcse` with `sample_dims="sample"`.** They treat the draws as one chain and give a number that
is wrong.

## Compare the results with .NET

The means and standard deviations agree, and so do split R-hat and most bulk sample sizes. For the interval that .NET
shows, use `ci_prob=0.9`. The other differences come from the methods:

| Result | .NET | ArviZ 1.4 |
| --- | --- | --- |
| Interval | 90% unless you choose another | 89% unless you choose another |
| Tail sample size | At 5% and 95% | At the ends of the interval, so at 5.5% and 94.5% unless you set `ci_prob=0.9` or `prob=(0.05, 0.95)` |
| Tail sample size, if the 95% point is exactly a draw | That draw is in the upper tail | It is not |
| Bulk and tail sample sizes, if half a chain has an odd number of draws | Ends the sum of autocorrelations where R's `posterior` package does | Can add one more pair |
| Rank R-hat, odd chains | Measures distances from the median of all draws | Leaves out the middle draw of each chain first |
| Rank R-hat, ties | The two draws nearest the median are equally far from it, and share a rank | Rounding can give them different ranks |
| Sample size for the mean, short chains | Adds pairs up to the first one that is not positive | Also stops a few lags before the end |
| R-hat of a single chain | Compares its two halves | NaN |
| A quantity that never changes | The sample sizes are NaN | The sample sizes are the number of draws |
| LOO, if the smallest ratios in the tail are equal | Fits the tail | Can skip the fit, report NaN for Pareto k and use the ratios as they are |

[`test_diagnostics.py`](tests/test_diagnostics.py) applies the .NET rules to the same draws and gets the .NET results. LOO
agrees within `1e-10` for the fit in the tests that has no such tie.

## Files that it reads

It reads versions 1 to 5 of the format `axiotypic.posterior`, as
[Rules for saved files](https://github.com/axiotypic/axiotypic-dotnet/blob/main/docs/saved-files.md) describes. A newer
version of the format needs a newer version of this package.

A file is treated as untrusted. The package checks its size, its checksum, the position of each array and the format
before it reads anything else, and nothing in a file can name a type or run code. A `SavedDrawsError` has a `word` for the
kind of problem, from the [list](https://github.com/axiotypic/axiotypic-dotnet/blob/main/docs/saved-files.md#errors) that
.NET also uses.

It checks every part that it uses, with the same ranges as .NET. It does not check the parts that the tree leaves out. It
also accepts keys that differ only in case where .NET ignores case, and dimensions that nothing uses. .NET never writes
either.
