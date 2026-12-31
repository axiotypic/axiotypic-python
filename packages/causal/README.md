# axiotypic-causal

Check a model against a causal graph before you fit it. You draw which variables affect which. The check says whether the
model's inputs give the effect that you want and, if not, which path is wrong.

A pass means that the inputs are right if the graph is right. It cannot tell you whether the graph is right, or whether
the data can support the comparison.

After you fit a PyMC model, `average_effect` can calculate the effect from it.

## Ask a question

Suppose prior attainment affects who gets tutoring and who passes an exam. Tutoring also leads to more practice.

```python
from axiotypic.causal import CausalGraph

graph = CausalGraph.from_dagitty("""
dag {
  prior -> {tutoring passed}
  tutoring -> {practice passed}
  practice -> passed
}
""")
effect = graph.total_effect("tutoring", "passed")

print(effect.check(["practice"]))
```

```text
Fail: effect of tutoring on passed, given practice
- blocked_causal_path: practice carries part of the effect. Adjusting for it removes that part. Path: tutoring -> practice -> passed
- open_back_door: A shared cause links tutoring and passed. Consider adjusting for prior. Path: tutoring <- prior -> passed
```

To find what to adjust for:

```python
print(list(effect.minimal_sets()))  # [frozenset({'prior'})]
print(effect.optimal_set())  # the most precise valid set in a linear model
```

The graph can come from [DAGitty](https://www.dagitty.net) text, from networkx with `CausalGraph.from_networkx`, or from
pairs of names. Mark a variable that nobody observed as `latent`.

## Check a model

`check_model` takes the inputs that the model really has. Map each one to its variable if the names differ:

```python
check = effect.check_model(
    {"tutoring": "tutoring", "attainment_band": "prior", "school_idx": "school_idx"},
    declared=["prior"],
    coarse=["attainment_band"],
    other=["school_idx"],
)
check.require()  # raises CausalCheckError if the check failed
```

- `declared` is the plan. The check fails if the model adjusts for anything else, so a covariate that was lost on the way
  shows up.
- `coarse` names inputs that hold a variable only roughly, such as age in bands. The check says where the differences
  within a band can still confound the effect.
- `other` names inputs that are not in the graph on purpose. The check lists them, and fails on any other unknown name.

### Read the inputs from a PyMC model

Install the `pymc` extra. Then take the names from the model itself, not from a list that can differ from it:

```python
import pymc as pm
from axiotypic.causal.pymc import model_inputs

with pm.Model() as model:
    t = pm.Data("tutoring", tutored)
    prior = pm.Data("attainment_z", attainment)
    score = pm.Normal("start") + pm.Normal("b_t") * t + pm.Normal("b_prior") * prior + pm.Normal("b_both") * t * prior
    pm.Bernoulli("passed", logit_p=score, observed=passed)

names = {"attainment_z": "prior"}
inputs = {name: names.get(name, name) for name in model_inputs(model, "passed")}
effect.check_model(inputs, declared=["prior"]).require()
```

`model_inputs` lists each `pm.Data` container that the outcome depends on. It leaves out one that the model holds but
never uses. It warns about an array of observations with no name, because it cannot tell what that is.

### Calculate the effect from a PyMC model

A coefficient is rarely the effect that you want to report. `average_effect` gives it in the units of the outcome: here,
the change in the chance of passing. It sets the treatment to 0 and then to 1 in every row, and averages the change in
the expected outcome. There is one answer for each draw, so you can summarize it with ArviZ.

```python
from axiotypic.causal.pymc import average_effect

change = average_effect(model, "passed", "tutoring", posterior)  # such as idata.posterior
print(float(change.median()), float((change > 0).mean()))
```

Use `low` and `high` for other values, and `rows` to average over some of the rows.

**Multiply an interaction inside the model**, as `t * prior` above. Then setting the treatment changes the interaction
too. If the model holds the product as data of its own, PyMC leaves it as it was and the effect is wrong. The same
happens to a smooth curve that has its own copy of the treatment. So `average_effect` raises an error if another input
looks as if it was calculated from the treatment. You can then say how to calculate it, with
`columns={"tutoring_prior": lambda t: t * attainment}`. If it only looks that way, name it in `fixed`.

The check compares values, so it can miss one:

- a product of a centered treatment and something that the model does not hold
- an index that joins the treatment to something else, such as one number for each arm and school
- values that reach the rows through two indexes, such as from school to child and from child to row

`change.attrs["held_fixed"]` lists every named input and every other observed variable that kept its values. Look for one
that depends on the treatment. It should also not be something that the treatment changes, such as practice, because the
answer would leave out that part of the effect. The graph can tell you:

```python
held = [names.get(name, name) for name in change.attrs["held_fixed"]]
effect.check(held).require()
```

`average_effect` also raises an error in two cases where the model cannot answer the question this way:

- **The treatment changes another random variable that the outcome depends on**, such as a model that estimates practice
  too. The draws hold the values of practice that went with the observed treatment.
- **The outcome of one row depends on the treatment of other rows**, such as `t - t.mean()`. The mean changes once every
  row has the same treatment. Calculate it before you build the model.

PyMC has no expected value for some outcomes, such as a censored, truncated or categorical one. It raises an error for
them.

## Work with a data set

A published data set often lacks some variables. `observing` treats those as latent, so you can find out whether the data
can answer your question before you ask for more:

```python
effect = graph.observing(frame.columns).total_effect("tutoring", "passed")
if not list(effect.minimal_sets()):
    print("This data set cannot answer the question by adjustment.")
```

It takes column names, so it works with pandas, Polars and Arrow.

## Studies with several waves

`over_waves` repeats a graph at each wave, with arrows from one wave to the next:

```python
waves = graph.over_waves(["t1", "t2"], fixed=["prior"], lagged=[("practice", "tutoring")])
print(waves.total_effect("tutoring_t2", "passed_t2").check(["prior"]))
```

A `fixed` variable has one copy. The others are named after their wave, such as `tutoring_t2`.

## Set a latent variable aside

Sometimes no set works because of a latent cause, such as general ability, and you still want to know whether the rest is
right. `graph.without_latent("ability")` leaves it out. Every check on that graph then states the assumption, so a report
cannot hide it.

## How this compares with other tools

The answers match DAGitty's on every graph in the test data. The names of the findings match those of
[Axiotypic.Causal](https://github.com/axiotypic/axiotypic-dotnet/tree/main/causal) for .NET. Two things differ from the
.NET reader: this one skips comments, and turns `a <-> b` into a latent cause of both.
