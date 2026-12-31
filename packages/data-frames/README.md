# axiotypic-data-frames

Read a data frame from .NET into pandas or Polars, and keep its labels. A survey stores many answers as codes, such as 1
for "Very poor". pandas and Polars can open the file, but they drop the labels. pandas can also change a large number if
its column has gaps.

## Write the file in .NET

This example turns an SPSS survey into an Arrow file. `ArrowFrame` can write any data frame.

```csharp
using Axiotypic.DataFrames.Arrow;
using Axiotypic.DataFrames.Spss;

using var survey = File.OpenRead("survey.sav");
using var file = File.Create("survey.arrow");
ArrowFrame.WriteFile(SpssFrames.Read(survey).Frame, file);
```

## Read it in Python

Install the package with its `pandas` or `polars` extra.

```python
from axiotypic.data_frames import read_arrow

survey = read_arrow("survey.arrow")
print(survey.labels["satisfaction"])

answers = survey.to_pandas()  # or survey.to_polars()
print(answers["satisfaction"].mean())
```

```text
{1.0: 'Very poor', 2.0: 'Poor', 3.0: 'Fair', 4.0: 'Good', 5.0: 'Very good', 98.0: "Don't know", 99.0: 'Refused'}
3.25
```

The columns hold the codes, so you can calculate with them. To have labels in place of the codes, name the columns:

```python
labeled = survey.replace_codes("satisfaction").to_pandas()
print(labeled["satisfaction"].value_counts(sort=False))
```

```text
satisfaction
Very poor     1
Poor          0
Fair          1
Good          1
Very good     1
Don't know    0
Refused       0
Name: count, dtype: int64
```

Each column becomes a `category` in pandas and an `Enum` in Polars. It has the label of every value in the order from
.NET, even one that no row has. pandas treats the order as a ranking only if the column was an ordered category in .NET.
For another column, call `.cat.as_ordered()` if its labels are a ranking.

If a value has no label, `replace_codes` stops with an error. This happens if a column labels only some of its values,
such as the two ends of a scale. Keep the codes of that column.

## Missing answers

A missing answer stays missing, with or without labels. The SPSS reader puts the reason in a second column:

```python
print(answers["satisfaction_reason"].value_counts())
```

```text
satisfaction_reason
Don't know    1
Refused       1
Name: count, dtype: int64
```

- If .NET has a label for a missing answer, such as "Not asked", it is in `labels` with the code `None`. `replace_codes`
  does not make it a category. A count would show 0 for it, although answers are missing for that reason.
- Blank text is not a missing answer. SPSS makes no difference between the two, so its gaps in text can arrive as blank
  text.

## Types

| In .NET | In pandas | In Polars |
| --- | --- | --- |
| Whole number | `int32`, or `Int32` if .NET allows gaps. Other sizes follow the same rule. | `Int32` |
| True or false | `bool`, or `boolean` if .NET allows gaps | `Boolean` |
| `double` | `float64`, with NaN for a gap | `Float64`, with null for a gap |
| `decimal` | `Decimal` from Python, which is exact | `Decimal` |
| Date | `datetime64`, at midnight | `Date` |
| Date with a time | `datetime64`, with its time zone | `Datetime`, with its time zone |
| Category of text | `category` | `Enum` |
| Category of anything else | `category` | The values alone. Polars has no such category, so it loses the order and any category that no row has. |

pandas and Polars keep all seven decimal places of a time. In `labels`, a time that uses the seventh is text, because a
`datetime` in Python has six.

The formulas of statsmodels cannot use `Int32` or `boolean`. Drop the gaps and change the type first, such as with
`answers.dropna(subset=["age"]).astype({"age": "int64"})`.

`survey.table` is the pyarrow table, with everything that the file holds.

## Errors

`read_arrow` raises a `ValueError` for:

- a damaged file, or one that is not an Arrow file
- labels in a newer format than this version knows. It does not read the data without them.
- two columns with the same name
- a category that changes between parts of the file

No message from this package contains a value from the file, because the file can hold data about people. A message from
pandas or Polars can.

An Arrow file has no checksum, so nobody can detect every change to it.

## Limits

- The file does not hold the wording of the questions. In .NET, `SpssFrames.Read` returns them beside the frame.
- `read_arrow` reads what `ArrowFrame.WriteFile` writes. For the output of `WriteStream`, read the table with pyarrow and
  pass it to `LabeledFrame`.
