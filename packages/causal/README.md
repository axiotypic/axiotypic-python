# axiotypic-causal

Check a model against a causal graph before you fit it. You draw which variables affect which. The check says whether the
model's inputs give the effect that you want and, if not, which path is wrong.

A pass means that the inputs are right if the graph is right. It cannot tell you whether the graph is right, or whether
the data can support the comparison.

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
from axiotypic.causal.pymc import model_inputs

names = {"attainment_z": "prior"}
inputs = {name: names.get(name, name) for name in model_inputs(model, "passed")}
effect.check_model(inputs, declared=["prior"]).require()
```

`model_inputs` lists each `pm.Data` container that the outcome depends on. It leaves out one that the model holds but
never uses. It warns about an array of observations with no name, because it cannot tell what that is.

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
