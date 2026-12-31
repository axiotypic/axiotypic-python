"""Read the Arrow files that .NET writes, with the labels that it stores in the metadata of each column.

The README of Axiotypic.DataFrames.Arrow describes them:
https://github.com/axiotypic/axiotypic-dotnet/tree/main/numerics/src/Axiotypic.DataFrames.Arrow
"""

import json
import os
import re
from collections import Counter
from collections.abc import Mapping
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow as pa

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

LABELS = b"axiotypic.labels.v1"
ANY_LABELS = b"axiotypic.labels"

# A time in .NET has seven decimal places, and one in Python has six. This finds what Python would drop.
DROPPED = re.compile(r"\.\d{6}(\d+)")
NANOSECONDS = {"s": 10**9, "ms": 10**6, "us": 10**3, "ns": 1}


class LabeledFrame:
    """A data frame from .NET, with a label for each code.

    `table` holds the data as a pyarrow table. `labels` holds the labels of each column that has some, by code and in
    the order that .NET gave them. A label for a missing answer has the code `None`. The code of a time is a `datetime`.
    If the time has a seventh decimal place, which Python cannot hold, the code is its text.

    To read a file, call `read_arrow`. To read an Arrow stream, pass the table that pyarrow reads from it.
    """

    table: pa.Table
    labels: Mapping[str, Mapping[Any, str]]

    def __init__(self, table: pa.Table) -> None:
        for name, count in Counter(table.column_names).items():
            if count > 1:
                raise ValueError(f"{count} columns have the name {name!r}. Give each its own name in .NET.")
        if any(key.startswith(ANY_LABELS) for key in table.schema.metadata or {}):
            raise ValueError("The labels have a format that this version cannot read. Update axiotypic-data-frames.")
        for field, column in zip(table.schema, table.columns, strict=True):
            if pa.types.is_dictionary(field.type) and any(
                not chunk.dictionary.equals(column.chunk(0).dictionary) for chunk in column.chunks
            ):
                raise ValueError(f"The categories of column {field.name!r} differ between parts of the file.")
        self.table = table
        self.labels = {field.name: labels for field in table.schema if (labels := _read_labels(field))}

    def replace_codes(self, *columns: str) -> "LabeledFrame":
        """Return a frame in which these columns hold labels in place of codes.

        Each becomes a category with the label of every value in its order, even one that no row has. A missing answer
        stays missing. Its label is not a category, because a count would show 0 for it.
        """
        table = self.table
        for name in columns:
            if name not in self.labels:
                raise ValueError(f"The frame has no column {name!r}, or the column has no labels.")
            labels = {code: label for code, label in self.labels[name].items() if code is not None}
            column = table[name].combine_chunks()
            is_category = pa.types.is_dictionary(column.type)
            ordered = is_category and column.type.ordered
            if not is_category:
                column = column.dictionary_encode()
            if pa.types.is_timestamp(column.dictionary.type):
                labels = {_nanoseconds(code): label for code, label in labels.items()}
                scale = NANOSECONDS[column.dictionary.type.unit]
                counts = column.dictionary.cast(pa.int64()).to_pylist()
                codes = [count if count is None else count * scale for count in counts]
            else:
                try:
                    codes = column.dictionary.to_pylist()
                except (ArithmeticError, ValueError):
                    # A damaged date or decimal number has no label. The message of pyarrow can contain it.
                    codes = [None]
            if not labels.keys() >= set(codes):
                raise ValueError(f"Column {name!r} has a value with no label.")
            levels = codes if is_category else list(labels)
            if len(levels) < len(labels):
                raise ValueError(f"Column {name!r} has a label for a value that is not one of its categories.")
            position = {code: index for index, code in enumerate(levels)}
            labeled = pa.DictionaryArray.from_arrays(
                pa.array([position[code] for code in codes], pa.int32()).take(column.indices),
                pa.array([labels[code] for code in levels], pa.string()),
                ordered=ordered,
            )
            table = table.set_column(table.column_names.index(name), name, labeled)
        return LabeledFrame(table)

    def to_pandas(self) -> "pd.DataFrame":
        """Return the data as a pandas data frame. This needs the `pandas` extra.

        Columns have the usual types of pandas, with one exception. If .NET allows gaps in whole numbers or in true and
        false, the type is one that can hold a gap, such as `Int64`. The usual type could change a large number.
        """
        import pandas as pd

        nullable = {
            pa.bool_(): pd.BooleanDtype(),
            pa.int8(): pd.Int8Dtype(),
            pa.int16(): pd.Int16Dtype(),
            pa.int32(): pd.Int32Dtype(),
            pa.int64(): pd.Int64Dtype(),
            pa.uint8(): pd.UInt8Dtype(),
            pa.uint16(): pd.UInt16Dtype(),
            pa.uint32(): pd.UInt32Dtype(),
            pa.uint64(): pd.UInt64Dtype(),
        }
        return pd.DataFrame(
            {
                field.name: column.to_pandas(
                    types_mapper=nullable.get if field.nullable else None, date_as_object=False
                )
                for field, column in zip(self.table.schema, self.table.columns, strict=True)
            }
        )

    def to_polars(self) -> "pl.DataFrame":
        """Return the data as a Polars data frame. This needs the `polars` extra.

        A category of text becomes an `Enum`, which keeps the order and the categories that no row has. Polars has no
        category of numbers or dates, so such a column holds its values alone.
        """
        import polars as pl

        columns = {}
        # One column at a time, because Polars crashes if damaged metadata is not text.
        for name, column in zip(self.table.column_names, self.table.columns, strict=True):
            if pa.types.is_dictionary(column.type):
                category = column.combine_chunks()
                columns[name] = pl.Series(category.dictionary_decode())
                if pa.types.is_string(column.type.value_type):
                    columns[name] = columns[name].cast(pl.Enum(category.dictionary.to_pylist()))
            else:
                columns[name] = pl.Series(column)
        return pl.DataFrame(columns)


def read_arrow(path: str | os.PathLike[str]) -> LabeledFrame:
    """Read a file that `ArrowFrame.WriteFile` wrote in .NET.

    It raises a `ValueError` if the file is damaged, or if it has labels in a format that this version does not know. No
    message contains a value from the file.
    """
    # From memory, because pyarrow would ask a file for as many bytes as a damaged size says.
    data = Path(path).read_bytes()
    try:
        table = pa.ipc.open_file(data).read_all()
        # Without this check, a damaged file could make a later step read outside its memory.
        table.validate(full=True)
    except (KeyError, NotImplementedError, OSError, ValueError):
        raise ValueError("This is not an Arrow file, or it is damaged.") from None
    return LabeledFrame(table)


def _read_labels(field: pa.Field) -> dict[Any, str]:
    metadata = field.metadata or {}
    if any(key.startswith(ANY_LABELS) and key != LABELS for key in metadata):
        raise ValueError(
            f"The labels of column {field.name!r} have a format that this version cannot read. "
            "Update axiotypic-data-frames."
        )
    if LABELS not in metadata:
        return {}
    kind = field.type.value_type if pa.types.is_dictionary(field.type) else field.type
    try:
        content = json.loads(metadata[LABELS], parse_float=Decimal)
        codes = content.get("v", {})
        labels = dict(zip(_read_codes(list(codes.values()), kind), codes, strict=True))
        # A code or a label that occurs twice leaves too few.
        complete = len(labels) == content["l"]
    except (ArithmeticError, AttributeError, KeyError, RecursionError, TypeError, ValueError):
        complete = False
    if not complete:
        raise ValueError(f"The labels of column {field.name!r} are damaged, or do not fit its type.")
    return labels


def _read_codes(codes: list[Any], kind: pa.DataType) -> list[Any]:
    """Return codes that equal the values pyarrow gives for the column."""
    # An empty column has lost its number of decimal places and its time zone, so Python reads these three.
    if pa.types.is_decimal(kind):
        return [code if code is None else Decimal(code) for code in codes]
    if pa.types.is_date(kind):
        return [code if code is None else date.fromisoformat(code) for code in codes]
    if pa.types.is_timestamp(kind):
        return [code if code is None else _read_time(code) for code in codes]
    if pa.types.is_floating(kind):
        # .NET writes NaN, which means missing, and infinity as text.
        codes = [code if code is None else float(code) for code in codes]
    result: list[Any] = pa.array(codes, kind, from_pandas=True).to_pylist()
    return result


def _read_time(code: str | int) -> datetime | str:
    if isinstance(code, int):  # DateTime64 counts milliseconds.
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=code)
    time = datetime.fromisoformat(code)
    dropped = DROPPED.search(code)
    if dropped and len(dropped[1]) > 1:
        raise ValueError("A time in .NET has no more than seven decimal places.")
    return code if dropped and dropped[1] != "0" else time


def _nanoseconds(code: datetime | str) -> int:
    """Count the time since 1970, to compare times that Python cannot hold."""
    dropped = DROPPED.search(code) if isinstance(code, str) else None
    time = datetime.fromisoformat(code) if isinstance(code, str) else code
    since = time - datetime(1970, 1, 1, tzinfo=UTC if time.tzinfo else None)
    return since // timedelta(microseconds=1) * 1000 + (int(dropped[1]) * 100 if dropped else 0)
