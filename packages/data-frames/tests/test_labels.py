"""Read files that .NET wrote. `SharedFiles.cs` in axiotypic-dotnet holds the same values, in the same order."""

import contextlib
import json
import math
import re
import subprocess
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from axiotypic.data_frames import LabeledFrame, read_arrow

FILES = Path(__file__).parents[3] / "test-data" / "axiotypic-dotnet" / "numerics"
KEY = b"axiotypic.labels.v1"

LEAP_DAY = datetime(2024, 2, 29, 9, 30, tzinfo=UTC)
NEXT_DAY = datetime(2024, 3, 1, 9, 30, tzinfo=UTC)
LABELS = {
    "often": [(5, "Always"), (4, "Often"), (1, "Never"), (2, "Rarely"), (None, "Not asked")],
    "grade": [("top", "Best"), ("low", "Below target"), ("medium", "On target"), ("high", "Above target")],
    "consent": [("y", "Yes"), ("n", "No")],
    "member": [(True, "Member"), (False, "Guest")],
    "score": [(1.5, "Lowest"), (math.inf, "Off the scale")],
    "rate": [(float(np.float32(0.1)), "Tenth"), (float(np.float32(0.2)), "Fifth")],
    "amount": [(Decimal("1.20"), "Fee"), (Decimal("-0.05"), "Refund")],
    "visit": [(date(2024, 2, 29), "Leap day"), (date(2024, 3, 1), "Next day")],
    "start": [(LEAP_DAY, "First session"), (NEXT_DAY, "Second session")],
    "arrival": [(LEAP_DAY, "First arrival"), (NEXT_DAY, "Second arrival")],
    "saved": [(LEAP_DAY, "First save"), (NEXT_DAY, "Second save")],
    "large": [(9007199254740993, "Largest"), (0, "Zero")],
}
# What the rows hold after replace_codes. The second is missing in every column.
LABELED = {
    "often": ["Always", None, "Never"],
    "grade": ["Above target", None, "Below target"],
    "consent": ["No", None, "Yes"],
    "member": ["Member", None, "Guest"],
    "score": ["Lowest", None, "Off the scale"],
    "rate": ["Tenth", None, "Fifth"],
    "amount": ["Fee", None, "Refund"],
    "visit": ["Leap day", None, "Next day"],
    "start": ["First session", None, "Second session"],
    "arrival": ["First arrival", None, "Second arrival"],
    "saved": ["First save", None, "Second save"],
    "large": ["Largest", None, "Zero"],
}
# A category keeps the order of its values. Otherwise the order is that of the labels.
LEVELS = {name: [label for code, label in labels if code is not None] for name, labels in LABELS.items()}
LEVELS["grade"] = ["Below target", "On target", "Above target", "Best"]


@pytest.fixture
def typed():
    return read_arrow(FILES / "typed.arrow")


def pandas_values(series):
    return [None if missing else value for value, missing in zip(series, series.isna(), strict=True)]


def with_metadata(name="often", schema=None, **metadata):
    """Returns the typed table with other metadata on one column, or on the schema."""
    table = pa.ipc.open_file(FILES / "typed.arrow").read_all()
    index = table.column_names.index(name)
    field = table.schema.field(index).with_metadata({key.replace("_", "."): value for key, value in metadata.items()})
    return table.set_column(index, field, table[index]).replace_schema_metadata(schema)


@pytest.mark.parametrize("file", ["typed", "empty"])
def test_every_label_survives_in_order(file):
    labels = read_arrow(FILES / f"{file}.arrow").labels
    assert {name: list(codes.items()) for name, codes in labels.items()} == LABELS


@pytest.mark.parametrize("name", LABELED)
def test_labels_replace_codes_in_pandas(typed, name):
    column = typed.replace_codes(name).to_pandas()[name]
    assert pandas_values(column) == LABELED[name]
    assert list(column.cat.categories) == LEVELS[name]
    assert column.cat.ordered == (name == "grade")


@pytest.mark.parametrize("name", LABELED)
def test_labels_replace_codes_in_polars(typed, name):
    column = typed.replace_codes(name).to_polars()[name]
    assert column.to_list() == LABELED[name]
    assert column.dtype == pl.Enum(LEVELS[name])


def test_labels_survive_without_rows():
    frame = read_arrow(FILES / "empty.arrow").replace_codes(*LABELED)
    assert frame.labels == {}
    pandas, polars = frame.to_pandas(), frame.to_polars()
    assert len(pandas) == len(polars) == 0
    for name, levels in LEVELS.items():
        assert list(pandas[name].cat.categories) == levels
        assert polars[name].dtype == pl.Enum(levels)


def test_the_label_of_a_missing_answer_is_not_a_category(typed):
    # It would count as 0, although the second answer is missing for that reason.
    assert typed.labels["often"][None] == "Not asked"
    counts = typed.replace_codes("often").to_pandas()["often"].value_counts(sort=False)
    assert counts.to_dict() == {"Always": 1, "Often": 0, "Never": 1, "Rarely": 0}


def test_times_keep_their_seventh_decimal_place():
    precise = read_arrow(FILES / "precise.arrow")
    assert {name: list(codes) for name, codes in precise.labels.items()} == {
        "start": ["2024-02-29T09:30:00.1234567Z", "2024-02-29T09:30:00.1234568Z"],
        "arrival": ["2024-02-29T11:30:00.1234567+02:00", "2024-02-29T11:30:00.1234568+02:00"],
        "epoch": ["1969-12-31T23:59:59.9999999", "1970-01-01T00:00:00.0000001"],
        "whole": [LEAP_DAY, "2024-02-29T09:30:00.0000001Z", NEXT_DAY],
    }
    labeled = precise.replace_codes(*precise.labels)
    for name in precise.labels:
        assert labeled.to_polars()[name].to_list() == ["First", None, "Second"]
        assert pandas_values(labeled.to_pandas()[name]) == ["First", None, "Second"]
    assert labeled.to_polars()["whole"].dtype == pl.Enum(["First", "Between", "Second"])
    # The first and last rows of each other column are 100 or 200 nanoseconds apart in the data too.
    pandas, polars = precise.to_pandas(), precise.to_polars()
    for name, apart in {"start": 100, "arrival": 100, "epoch": 200}.items():
        assert (pandas[name][2] - pandas[name][0]).value == apart
        assert (polars[name][2:3].to_physical() - polars[name][:1].to_physical()).item() == apart


def test_a_time_needs_its_own_label():
    # One tick from the label is another time.
    labels = json.dumps({"l": 2, "v": {"First": "2024-02-29T09:30:00.0000001Z", "Second": "2024-03-01T09:30:00Z"}})
    with pytest.raises(ValueError, match=r"^Column 'start' has a value with no label\.$"):
        LabeledFrame(with_metadata("start", axiotypic_labels_v1=labels)).replace_codes("start")


def test_a_date_that_python_cannot_hold_is_not_in_the_error():
    labels = {"axiotypic.labels.v1": '{"l":1,"v":{"Leap day":"2024-02-29"}}'}
    column = pa.array([2147483647], pa.int32()).cast(pa.date32())
    frame = LabeledFrame(pa.table([column], pa.schema([pa.field("visit", pa.date32(), metadata=labels)])))
    with pytest.raises(ValueError, match=r"^Column 'visit' has a value with no label\.$"):
        frame.replace_codes("visit")


def test_replace_codes_leaves_the_rest_alone(typed):
    replaced = typed.replace_codes("often")
    assert list(replaced.labels) == [name for name in LABELS if name != "often"]
    assert typed.to_pandas()["often"].dtype == "Int32"
    assert replaced.table.drop(["often"]).equals(typed.table.drop(["often"]), check_metadata=True)


def test_values_do_not_change_in_pandas(typed):
    frame = typed.to_pandas()
    assert {name: pandas_values(frame[name]) for name in ["row", "often", "grade", "band", "note", "large"]} == {
        "row": [3, 1, 2],
        "often": [5, None, 1],
        "grade": ["high", None, "low"],
        "band": [20, None, 10],
        "note": ["", None, "seen"],
        "large": [9007199254740993, None, 0],
    }
    assert pandas_values(frame["amount"]) == [Decimal("1.20"), None, Decimal("-0.05")]
    assert pandas_values(frame["visit"]) == [pd.Timestamp(2024, 2, 29), None, pd.Timestamp(2024, 3, 1)]
    assert pandas_values(frame["arrival"]) == [LEAP_DAY, None, NEXT_DAY]
    assert list(frame["band"].cat.categories) == [10, 20, 30]
    assert frame["band"].cat.ordered
    # The name of the type for text, and of an offset, depends on the version of pandas.
    assert frame.dtypes.astype(str).to_dict() | {"consent": "", "note": "", "arrival": ""} == {
        "row": "int32",
        "often": "Int32",
        "grade": "category",
        "band": "category",
        "consent": "",
        "note": "",
        "member": "boolean",
        "score": "float64",
        "rate": "float32",
        "amount": "object",
        "visit": "datetime64[ms]",
        "start": "datetime64[us, UTC]",
        "arrival": "",
        "saved": "datetime64[ms, UTC]",
        "large": "Int64",
    }


def test_values_do_not_change_in_polars(typed):
    frame = typed.to_polars()
    assert frame["row"].to_list() == [3, 1, 2]
    assert frame["large"].to_list() == [9007199254740993, None, 0]
    assert frame["note"].to_list() == ["", None, "seen"]
    assert frame["score"].to_list() == [1.5, None, math.inf]
    assert frame["amount"].to_list() == [Decimal("1.20"), None, Decimal("-0.05")]
    assert frame["visit"].to_list() == [date(2024, 2, 29), None, date(2024, 3, 1)]
    assert frame["arrival"].to_list() == [LEAP_DAY, None, NEXT_DAY]
    assert frame["grade"].dtype == pl.Enum(["low", "medium", "high", "top"])
    assert frame["band"].to_list() == [20, None, 10]


def test_a_missing_answer_never_becomes_a_value(typed):
    for frame in (typed, typed.replace_codes(*LABELED)):
        assert frame.to_pandas().isna().sum().to_dict() == {
            name: int(name != "row") for name in frame.table.column_names
        }
        assert frame.to_polars().null_count().row(0, named=True) == {
            name: int(name != "row") for name in frame.table.column_names
        }


def test_the_reasons_for_missing_answers_survive():
    survey = read_arrow(FILES / "survey.arrow").replace_codes("satisfaction")
    expected = {
        "satisfaction": ["Very poor", "Very good", None, None, "Good", "Fair", None],
        "satisfaction_reason": [None, None, "Don't know", "Refused", None, None, None],
        "wait": [12, 30.5, None, None, None, 45, None],
        "wait_reason": [None, None, "Left before being seen", "Not recorded", "900", None, None],
    }
    pandas, polars = survey.to_pandas(), survey.to_polars()
    assert {name: pandas_values(pandas[name]) for name in expected} == expected
    assert polars.select(list(expected)).to_dict(as_series=False) == expected
    # The survey labels the codes for missing answers too, so they are categories that no row has.
    assert polars["satisfaction"].dtype.categories.to_list()[-2:] == ["Don't know", "Refused"]


@pytest.mark.parametrize(
    "table",
    [
        with_metadata(axiotypic_labels_v2=b"{}"),
        with_metadata(axiotypic_labels_v1=b'{"d":"na_int32","l":0}', axiotypic_labels_v2=b"{}"),
        with_metadata(axiotypic_labels=b"{}"),
    ],
    ids=["newer", "both", "no version"],
)
def test_labels_of_an_unknown_version_are_refused(table):
    with pytest.raises(ValueError, match="'often' have a format that this version cannot read"):
        LabeledFrame(table)


def test_labels_of_the_whole_frame_are_refused():
    with pytest.raises(ValueError, match="have a format that this version cannot read"):
        LabeledFrame(with_metadata(schema={"axiotypic.labels.v2": "{}"}))


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("often", "{Secret"),
        ("often", '["Secret"]'),
        ("often", '{"d":"na_int32","v":{"Secret":1}}'),
        ("often", '{"d":"na_int32","l":2,"v":{"Secret":1}}'),
        ("often", '{"d":"na_int32","l":2,"v":{"Secret":1,"Secret":2}}'),
        ("often", '{"d":"na_int32","l":2,"v":{"Secret":1,"Other":1}}'),
        ("often", '{"d":"na_string","l":1,"v":{"Other":"Secret"}}'),
        ("often", '{"d":"na_int64","l":1,"v":{"Secret":2147483648}}'),
        ("often", '{"d":"na_int32","l":1,"v":{"Other":["Secret"]}}'),
        ("often", '{"d":"na_int32","l":1,"v":["Secret"]}'),
        ("often", '{"l":1,"v":' + "[" * 100_000),
        ("consent", '{"d":"na_int32","l":1,"v":{"Secret":1}}'),
        ("score", '{"d":"float64","l":1,"v":{"Other":"Secret"}}'),
        ("amount", '{"d":"na_decimal","l":1,"v":{"Other":"Secret"}}'),
        ("visit", '{"d":"na_date","l":1,"v":{"Other":"Secret"}}'),
        ("start", '{"d":"na_datetime","l":1,"v":{"Other":"Secret"}}'),
        ("start", '{"d":"na_datetime","l":1,"v":{"Secret":"2024-02-29T09:30:00.12345678Z"}}'),
    ],
    ids=[
        "not JSON",
        "not an object",
        "no length",
        "wrong length",
        "label twice",
        "code twice",
        "text for a number",
        "too large",
        "nested",
        "no labels",
        "too deep",
        "number for text",
        "text for a decimal number",
        "text for an exact number",
        "text for a date",
        "text for a time",
        "too precise",
    ],
)
def test_damaged_labels_are_refused(name, text):
    with pytest.raises(ValueError, match=f"^The labels of column '{name}' are damaged, or do not fit its type.$"):
        LabeledFrame(with_metadata(name, axiotypic_labels_v1=text))


@pytest.mark.parametrize(
    ("name", "labels", "message"),
    [
        ("often", {"Always": 5}, "Column 'often' has a value with no label."),
        ("grade", {"Above target": "high", "Below target": "low"}, "Column 'grade' has a value with no label."),
        (
            "grade",
            {"Best": "top", "Low": "low", "Middle": "medium", "High": "high", "Secret": "other"},
            "Column 'grade' has a label for a value that is not one of its categories.",
        ),
    ],
    ids=["code", "category", "label"],
)
def test_codes_and_labels_must_match(name, labels, message):
    frame = LabeledFrame(with_metadata(name, axiotypic_labels_v1=json.dumps({"l": len(labels), "v": labels})))
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        frame.replace_codes(name)


@pytest.mark.parametrize("name", ["row", "absent"])
def test_a_column_needs_labels(typed, name):
    with pytest.raises(ValueError, match=f"no column '{name}', or the column has no labels"):
        typed.replace_codes(name)


def test_every_column_needs_its_own_name():
    with pytest.raises(ValueError, match="2 columns have the name 'answer'"):
        LabeledFrame(pa.table([[1], [2]], names=["answer", "answer"]))


def test_the_categories_must_not_change_within_a_file():
    parts = [pa.array(levels).dictionary_encode() for levels in (["low", "high"], ["high"])]
    with pytest.raises(ValueError, match="categories of column 'grade' differ between parts"):
        LabeledFrame(pa.table({"grade": pa.chunked_array(parts)}))


def test_a_table_can_have_several_parts(typed):
    table = pa.concat_tables([typed.table, typed.table])
    assert table["grade"].num_chunks == 2
    frame = LabeledFrame(table).replace_codes(*LABELED)
    assert {name: frame.to_polars()[name].to_list() for name in LABELED} == {
        name: values * 2 for name, values in LABELED.items()
    }
    assert pandas_values(frame.to_pandas()["grade"]) == LABELED["grade"] * 2


def test_an_arrow_stream(typed, tmp_path):
    with pa.ipc.new_stream(tmp_path / "typed.arrows", typed.table.schema) as writer:
        writer.write_table(typed.table)
    with pytest.raises(ValueError, match="not an Arrow file"):
        read_arrow(tmp_path / "typed.arrows")
    assert LabeledFrame(pa.ipc.open_stream(tmp_path / "typed.arrows").read_all()).labels == typed.labels


def test_polars_reads_a_name_as_it_is():
    frame = LabeledFrame(pa.table({"^.*$": pa.array(["b", "a"]).dictionary_encode(), "x": [1, 2]})).to_polars()
    assert frame.schema == {"^.*$": pl.Enum(["b", "a"]), "x": pl.Int64}


def test_a_missing_file_is_not_a_damaged_one(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_arrow(tmp_path / "absent.arrow")


@pytest.mark.parametrize("file", ["survey", "typed", "precise"])
def test_a_damaged_file_gives_a_frame_or_a_safe_error(file, tmp_path):
    data = (FILES / f"{file}.arrow").read_bytes()
    frame = read_arrow(FILES / f"{file}.arrow")
    texts = {value for column in frame.table.columns for value in column.to_pylist()}
    texts |= {label for labels in frame.labels.values() for label in labels.values()}
    texts = {text for text in texts if isinstance(text, str) and len(text) > 2}
    cut = [data[:length] for length in range(0, len(data), 31)]
    changed = [data[:index] + bytes([data[index] ^ 0xFF]) + data[index + 1 :] for index in range(0, len(data), 11)]
    path = tmp_path / "damaged.arrow"
    errors = []
    for damaged in cut + changed:
        path.write_bytes(damaged)
        try:
            frame = read_arrow(path)
        except ValueError as error:
            errors.append(error)
            continue
        for convert in (frame.to_pandas, frame.to_polars):
            # A damaged type, such as an unknown time zone, stops pandas or Polars instead.
            with contextlib.suppress(Exception, pl.exceptions.PanicException):
                convert()
    assert len(errors) > len(cut)
    assert {type(error) for error in errors} == {ValueError}
    assert not [error for error in errors if any(text in str(error) for text in texts)]


def test_reading_needs_neither_pandas_nor_polars():
    # Without pandas, pyarrow cannot give a time in nanoseconds, and its message would contain the time.
    code = """
import sys

class Absent:
    def find_spec(self, name, path=None, target=None):
        if name in ("pandas", "polars"):
            raise ModuleNotFoundError(name=name)

sys.meta_path.insert(0, Absent())
import pyarrow as pa
from axiotypic.data_frames import LabeledFrame, read_arrow

survey = read_arrow(sys.argv[1]).replace_codes("satisfaction")
print(survey.table["satisfaction"][0])
print(read_arrow(sys.argv[2]).replace_codes("start").table["start"].to_pylist())
labels = {"axiotypic.labels.v1": '{"l":1,"v":{"Start":"2024-02-29T09:30:00"}}'}
field = pa.field("start", pa.timestamp("ns"), metadata=labels)
table = pa.table([pa.array([1709199000123456789], field.type)], pa.schema([field]))
try:
    LabeledFrame(table).replace_codes("start")
except ValueError as error:
    print(error)
"""
    command = [sys.executable, "-c", code, FILES / "survey.arrow", FILES / "precise.arrow"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.stderr == ""
    assert result.stdout.splitlines() == [
        "Very poor",
        "['First', None, 'Second']",
        "Column 'start' has a value with no label.",
    ]
