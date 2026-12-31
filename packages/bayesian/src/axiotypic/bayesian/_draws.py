"""Read the format axiotypic.posterior, which holds draws, as a DataTree.

https://github.com/axiotypic/axiotypic-dotnet/blob/main/docs/saved-files.md describes the format. Nothing in a file can
name a type or run code.
"""

import math
import os
import warnings
from collections import Counter
from collections.abc import Collection, Hashable, Mapping, Sequence
from typing import Any, NamedTuple, cast

import numpy as np
import numpy.typing as npt
import xarray as xr
from axiotypic.bayesian._file import (
    MAX_FILE_BYTES,
    Array,
    Json,
    SavedDrawsError,
    check_fields,
    check_format,
    integer_of,
    is_integer,
    item_at,
    items_of,
    number_of,
    parse,
    read_layout,
    text_of,
)

READ_BYTES = 1 << 20
MAX_INT32 = (1 << 31) - 1

# The three types that axiotypic.posterior uses.
NUMPY_TYPES: dict[str, np.dtype[Any]] = {"F64": np.dtype("<f8"), "I32": np.dtype("<i4"), "U8": np.dtype("u1")}
INTEGER_KEYS = {f"{sign}int{bits}": np.dtype(f"{sign}int{bits}") for sign in ("", "u") for bits in (8, 16, 32, 64)}

COMMON_FIELDS = {
    "format", "version", "kind", "chains", "draws", "seed", "randomStreams", "moveCount", "parameters", "variables",
}  # fmt: skip
# For each kind, the parts that it must have and the parts that it can have.
PARTS: dict[str, tuple[set[str], set[str]]] = {
    "prior": (set(), set()),
    "posterior": ({"sampler"}, {"logLikelihoods"}),
    "resampled": ({"update", "weightCheck", "resampling", "sources"}, {"sampler", "moves", "rowIds", "separateChains"}),
}
SAMPLER_SETTINGS = {"method", "warmup", "adaptMass", "targetAcceptance", "maxDepth", "maxEnergyIncrease"}
SAMPLER_RECORDS = {
    "logDensity", "energy", "meanAcceptance", "maximumEnergyIncrease", "depth", "leapfrogSteps", "termination",
}  # fmt: skip
TERMINATIONS = {"turning", "divergence", "maximumDepth"}
# Names with a meaning in ArviZ or xarray. A variable or dimension with one of them would disappear or cause an error:
# az.extract joins chain and draw into sample, az.summary adds the other three dimensions while it works, and xarray
# reads __values__ from netCDF as a variable without a name.
RESERVED_NAMES = {"chain", "draw", "sample", "ci_bound", "label", "summary", "__values__"}

type Values = npt.NDArray[Any]
type Responses = Mapping[str, npt.ArrayLike]


def read_draws(
    path: str | os.PathLike[str],
    *,
    max_bytes: int = MAX_FILE_BYTES,
    include_log_likelihood: bool = True,
    posterior_predictive: Responses | None = None,
    observed_data: Responses | None = None,
) -> xr.DataTree:
    """Read a file of saved draws as a DataTree with the group `prior` or `posterior`.

    A fit also has `sample_stats` and any saved `log_likelihood`. Before you share the tree, consider
    `include_log_likelihood=False`, because a reader can often work out a response from its log likelihoods. Resampled
    draws have one sample dimension, `sample`.

    A file holds no predictions and no observed responses. For a fit, pass each as a mapping from the name of a response
    to an array: `posterior_predictive` with the axes chain, draw and row, and `observed_data` with one value per row.
    The tree takes a copy.

    Raises `SavedDrawsError` for a file that is damaged or that this package cannot read, and `ValueError` for arrays
    that do not fit the file.
    """
    with open(path, "rb") as file:
        # A pipe does not know its size, so count the bytes too.
        size = os.fstat(file.fileno()).st_size
        data = bytearray()
        while size <= max_bytes and (part := file.read(READ_BYTES)):
            data += part
            size = len(data)
        if size > max_bytes:
            raise SavedDrawsError("LimitExceeded", f"The file has more than {max_bytes} bytes.")
    arrays, manifest = read_layout(data)
    content, training_data = _read_format(manifest)
    draws = _Draws(data, arrays, content, training_data)
    return draws.tree(include_log_likelihood, posterior_predictive, observed_data)


def _read_format(data: bytearray) -> tuple[Json, str]:
    """Parse the manifest, and check the name and version of the format before any other field of the content."""
    manifest = parse(data, "manifest")
    check_fields(manifest, "the manifest", {"trainingData", "content"})
    content = manifest["content"]
    version = check_format(content, "axiotypic.posterior", newest=5)
    training_data = manifest["trainingData"]
    if training_data not in ("none", "derived", "rows"):
        raise SavedDrawsError("UnknownType", "The value of trainingData is unknown.")
    kind = content.get("kind")
    # Look for an import first. The advice for weighted draws would lead to another file that this package refuses.
    if kind == "imported" or "import" in content:
        raise SavedDrawsError(
            "UnsupportedContent", "axiotypic-bayesian does not read draws that began with an import from NetMC."
        )
    if kind == "updated":
        raise SavedDrawsError(
            "UnsupportedContent",
            "These draws have weights, and ArviZ would ignore them, so every summary would be wrong. "
            "In .NET, call Resample() on the draws, save the result and open that file.",
        )
    if not isinstance(kind, str) or kind not in PARTS:
        raise SavedDrawsError("UnknownType", "The kind of draws is unknown.")
    required, optional = PARTS[kind]
    # The likelihood of each response, which the tree leaves out. Draws from the prior do not depend on it.
    added = {"responses"} if version >= 3 and kind != "prior" else set()
    check_fields(content, "content", COMMON_FIELDS | required, {"schemas", "dimensions"} | optional | added)
    return content, training_data


class _Labels(NamedTuple):
    values: Values
    # The labels in the file, if two of them are equal and the values are therefore different.
    saved: list[str] | None
    # Equal for equal labels. The kind keeps the text "1" apart from the number 1.
    identity: tuple[Hashable, ...]


class _Dimension(NamedTuple):
    name: str
    length: int
    # None stands for the positions 0, 1 and so on. The length is not yet checked against an array, so do not make them.
    labels: Values | None
    saved_labels: list[str] | None
    # Variables whose dimensions have equal identities share one dimension in the tree.
    identity: tuple[Hashable, ...]
    # What a variable with this dimension needs as attributes, if it has the coefficients of a curve.
    curve: Json | None = None


class _Schema(NamedTuple):
    """The column names, or the group keys, of a design."""

    labels: _Labels
    keys: _Labels | None
    group: str | None


class _Range(NamedTuple):
    """The transform of a value, and its bounds if it has any. One of them can be infinite."""

    transform: str
    lower: float | None = None
    upper: float | None = None


IDENTITY = _Range("identity")


class _Parameter(NamedTuple):
    name: str
    # The number of values, not of coordinates. Only proportions have more of them.
    length: int
    dimension: _Dimension | None
    # One for each element, or one for all of them.
    ranges: list[_Range]
    # How many sets of proportions there are, each with a total of one. It is 0 for anything else.
    sets: int


class _Variable(NamedTuple):
    name: str
    dimension: _Dimension | None
    values: Values
    # The column that a group effect multiplies.
    column: str | None
    calculated: bool


class _Likelihood(NamedTuple):
    values: Values
    # The key of each total, if the values are totals by group.
    keys: Values | None
    attributes: dict[str, str]


class _Draws:
    """The content of an axiotypic.posterior file, after the check of its format and version."""

    def __init__(self, data: bytearray, arrays: dict[str, Array], content: Json, training_data: str) -> None:
        self._data = data
        self._arrays = arrays
        self._content = content
        self._version: int = content["version"]
        self._kind: str = content["kind"]
        self._chains = integer_of(content["chains"], "chains", 1, MAX_INT32)
        self._draws = integer_of(content["draws"], "draws", 1, MAX_INT32)
        if self._kind == "prior" and self._chains != 1:
            raise SavedDrawsError("InvalidValue", "Draws from the prior have one chain.")
        if self._kind == "resampled":
            # The draws of a chain are in no order, so ArviZ would give a wrong effective sample size. It gives an error
            # if there is no chain dimension. This also leaves out R-hat for a file with separateChains.
            if not isinstance(content.get("separateChains", False), bool):
                raise SavedDrawsError("InvalidValue", "separateChains is not true or false.")
            self._sample = {"sample": self._chains * self._draws}
        else:
            self._sample = {"chain": self._chains, "draw": self._draws}
        self._check_references()
        self._schemas = [self._schema(item, i) for i, item in enumerate(items_of(content, "schemas"))]
        self._dimensions = [self._dimension(item, i) for i, item in enumerate(items_of(content, "dimensions"))]
        self._attributes = {
            "inference_library": "Axiotypic.Statistics.Bayesian",
            "kind": self._kind,
            # As text, because a seed can be too large for a signed integer.
            "seed": str(integer_of(content["seed"], "seed")),
            "training_data": training_data,
        }

    # The warnings of _variables and _responses name the caller of read_draws, which is three calls above them.

    def tree(
        self, include_log_likelihood: bool, posterior_predictive: Responses | None, observed_data: Responses | None
    ) -> xr.DataTree:
        groups = {"prior" if self._kind == "prior" else "posterior": self._variables()}
        if self._kind == "posterior":
            groups["sample_stats"] = self._sample_stats()
            groups.update(self._responses(include_log_likelihood, posterior_predictive, observed_data))
        elif posterior_predictive is not None or observed_data is not None:
            raise ValueError("Predictions and observed values need a posterior fit.")
        return xr.DataTree.from_dict(groups)

    def _variables(self) -> xr.Dataset:
        parameters = [self._parameter(item, i) for i, item in enumerate(items_of(self._content, "parameters"))]
        variables = [self._variable(item, i, parameters) for i, item in enumerate(items_of(self._content, "variables"))]
        if not variables:
            raise SavedDrawsError("InvalidValue", "The file has no variables.")
        names = {variable.name for variable in variables}
        if len(names) != len(variables):
            raise SavedDrawsError("RepeatedKey", "Two variables have the same name.")
        # A parameter keeps its name even when the caller left its values out.
        parameter_names = {parameter.name for parameter in parameters}
        if len(parameter_names) != len(parameters):
            raise SavedDrawsError("RepeatedKey", "Two parameters have the same name.")
        if parameter_names & {variable.name for variable in variables if variable.calculated}:
            raise SavedDrawsError("RepeatedKey", "A parameter and a calculation have the same name.")
        self._check_training_data()

        # A dataset has one list of names for its variables and its dimensions. Name the variables first.
        taken = set(RESERVED_NAMES)
        suffixes: dict[str, int] = {}
        new_names = {name: _free_name(name, taken, names, suffixes) for name in (item.name for item in variables)}
        for name, new_name in new_names.items():
            if new_name != name:
                warnings.warn(f"The variable {name!r} has the name {new_name!r} in the tree.", stacklevel=4)

        reserved = {variable.dimension.name for variable in variables if variable.dimension}
        suffixes.clear()  # The reserved names have changed.
        dimensions: dict[tuple[Hashable, ...], str] = {}
        coordinates: dict[str, Any] = dict(self._sample_coordinates())
        data = {}
        for variable in variables:
            axes = tuple(self._sample)
            shape = tuple(self._sample.values())
            attributes: Json = {}
            if dimension := variable.dimension:
                if dimension.identity not in dimensions:
                    axis = _free_name(dimension.name, taken, reserved, suffixes)
                    dimensions[dimension.identity] = axis
                    labels = np.arange(dimension.length) if dimension.labels is None else dimension.labels
                    saved = {} if dimension.saved_labels is None else {"saved_labels": dimension.saved_labels}
                    coordinates[axis] = (axis, labels, saved)
                axes += (dimensions[dimension.identity],)
                shape += (dimension.length,)
                attributes.update(dimension.curve or {})
            if new_names[variable.name] != variable.name:
                attributes["saved_name"] = variable.name
            if variable.column is not None:
                attributes["design_column"] = variable.column
            data[new_names[variable.name]] = (axes, variable.values.reshape(shape), attributes)
        return xr.Dataset(data, coordinates, self._attributes)

    def _responses(
        self, include_log_likelihood: bool, posterior_predictive: Responses | None, observed_data: Responses | None
    ) -> dict[str, xr.Dataset]:
        predictions = _response_arrays(posterior_predictive, "posterior_predictive", (self._chains, self._draws))
        observed = _response_arrays(observed_data, "observed_data", ())
        if posterior_predictive is not None and observed_data is not None and predictions.keys() != observed.keys():
            raise ValueError("Predictions and observed values must have the same response names.")
        row_counts = {name: values.shape[-1] for name, values in (predictions or observed).items()}
        likelihoods = self._log_likelihoods(include_log_likelihood, row_counts)

        # ArviZ matches responses by name across groups. Reserve all names before choosing any dimension names.
        names = dict.fromkeys([*likelihoods, *predictions, *observed])
        taken = set(RESERVED_NAMES)
        suffixes: dict[str, int] = {}
        new_names = {name: _free_name(name, taken, names, suffixes) for name in names}
        data: dict[str, dict[str, Any]] = {"log_likelihood": {}, "posterior_predictive": {}, "observed_data": {}}
        coordinates = self._sample_coordinates()
        for name, new_name in new_names.items():
            attributes = {}
            if name != new_name:
                attributes["saved_name"] = name
                warnings.warn(f"The response {name!r} has the name {new_name!r} in the tree.", stacklevel=4)

            row = _free_name(f"{new_name}_row", taken, (), suffixes)
            # Group totals and observations for the same response have different units.
            if name in likelihoods:
                values, keys, details = likelihoods[name]
                unit = row
                if keys is not None:
                    unit = _free_name(f"{new_name}_group", taken, (), suffixes)
                    coordinates[unit] = keys
                else:
                    coordinates[row] = np.arange(values.shape[-1])
                data["log_likelihood"][new_name] = (("chain", "draw", unit), values, attributes | details)
            for group, arrays in (("posterior_predictive", predictions), ("observed_data", observed)):
                if name in arrays:
                    values = arrays[name]
                    if row not in coordinates:
                        coordinates[row] = np.arange(values.shape[-1])
                    elif len(coordinates[row]) != values.shape[-1]:
                        raise ValueError(f"The numbers of rows for response {name!r} do not match.")
                    axes = ("chain", "draw", row) if group == "posterior_predictive" else (row,)
                    data[group][new_name] = (axes, values, attributes)

        groups = {}
        for group, variables in data.items():
            if variables:
                used = {axis: coordinates[axis] for axes, _, _ in variables.values() for axis in axes}
                groups[group] = xr.Dataset(variables, used, self._attributes)
        return groups

    def _log_likelihoods(self, include: bool, row_counts: Mapping[str, int]) -> dict[str, _Likelihood]:
        likelihoods = {}
        seen = set()
        kinds = ("probability", "density", "censored") if self._version >= 5 else ("probability", "density")
        for index, item in enumerate(items_of(self._content, "logLikelihoods")):
            where = f"logLikelihoods[{index}]"
            check_fields(item, where, {"name", "distribution", "kind", "length", "values"}, {"groups"})
            name = text_of(item["name"], where)
            if name in seen:
                raise SavedDrawsError("RepeatedKey", "Two log likelihoods have the same name.")
            seen.add(name)
            distribution = text_of(item["distribution"], where)
            if item["kind"] not in kinds:
                raise SavedDrawsError("UnknownType", f"The kind of likelihood in {where} is unknown.")
            length = integer_of(item["length"], where, 1, MAX_INT32)
            # Omitting a likelihood should not let incompatible observations through. Group totals have their
            # own units, so their length says nothing about the number of rows.
            if "groups" not in item and name in row_counts and row_counts[name] != length:
                raise ValueError(f"The numbers of rows for response {name!r} do not match.")
            if not include:
                continue
            values = self._finite(item["values"], (self._chains, self._draws, length), where)
            keys = None
            if "groups" in item:
                keys = self._array(item["groups"], "I32", (length,), f"{where}.groups")
                if np.unique(keys).size != length:
                    raise SavedDrawsError("RepeatedKey", f"{where} repeats a group key.")
            likelihoods[name] = _Likelihood(values, keys, {"distribution": distribution, "kind": item["kind"]})
        return likelihoods

    def _check_training_data(self) -> None:
        """Check the mark of the file after its references. Only the values that it kept count."""

        def has_training_rows(variable: Json) -> bool:
            if "parameter" in variable:
                variable = self._content["parameters"][variable["parameter"]]
            return "dimension" in variable and "trainingRows" in self._content["dimensions"][variable["dimension"]]

        derived = items_of(self._content, "logLikelihoods") or any(map(has_training_rows, self._content["variables"]))
        if self._attributes["training_data"] != ("derived" if derived else "none"):
            raise SavedDrawsError("InvalidValue", "The trainingData field does not match the saved draws.")

    def _parameter(self, item: Json, index: int) -> _Parameter:
        where = f"parameters[{index}]"
        # Version 1 has no bounds, and one transform for each parameter.
        added = {"lower", "upper"} if self._version >= 2 else set()
        if self._version >= 4:
            added.add("proportionGroups")
        check_fields(item, where, {"name", "length", "transform"}, {"dimension", "schema"} | added)
        ranges = self._ranges(item, where)
        sets = self._sets(item, ranges, where)
        dimension = self._dimension_of(item, where, sets)
        # A model calculates the coefficients of a curve, and never samples them.
        if dimension and dimension.curve:
            raise SavedDrawsError("InvalidValue", f"The dimension of {where} holds the coefficients of a curve.")
        if "schema" in item:
            labels = item_at(self._schemas, item["schema"], where).labels
            if len(labels.values) != item["length"]:
                raise SavedDrawsError("DimensionMismatch", f"{where} and its schema have different lengths.")
            dimension = _labeled(dimension.name if dimension else "coefficient", labels)
        return _Parameter(text_of(item["name"], where), item["length"] + sets, dimension, ranges, sets)

    def _sets(self, item: Json, ranges: list[_Range], where: str) -> int:
        """Return the number of sets of proportions. A set with K of them has K - 1 coordinates."""
        is_proportions = ranges[0].transform == "stickBreaking"
        if "proportionGroups" in item:
            keys = item_at(self._schemas, item["proportionGroups"], where).keys
            if not is_proportions or keys is None or len(keys.values) == 0:
                raise SavedDrawsError("InvalidReference", f"{where} needs proportions, and a schema with their groups.")
            sets = len(keys.values)
        else:
            sets = 1 if is_proportions else 0
        if is_proportions:
            if "dimension" not in item or "schema" in item:
                raise SavedDrawsError("InvalidValue", f"The proportions of {where} need a dimension and no design.")
            if integer_of(item["length"], where, 1) % sets != 0:
                raise SavedDrawsError("DimensionMismatch", f"The groups of {where} have different numbers of shares.")
        return sets

    def _ranges(self, item: Json, where: str) -> list[_Range]:
        """Return the range of each element, or one range for all of them."""
        transform = item["transform"]
        bounds: Json = {key: item[key] for key in ("lower", "upper") if key in item}
        if self._version < 2 or not isinstance(transform, list):
            return [_range(transform, bounds, self._version, where)]
        # Before version 5, only the columns of a design could have different transforms.
        if (self._version < 5 and "schema" not in item) or not transform or len(transform) != item["length"]:
            raise SavedDrawsError("InvalidValue", f"{where} needs one transform for each element.")
        if bounds:
            raise SavedDrawsError("InvalidValue", f"The bounds of {where} belong to its elements.")
        ranges = []
        for element in transform:
            if isinstance(element, dict):
                check_fields(element, where, {"transform"}, {"lower", "upper"})
                bounds = {key: element[key] for key in ("lower", "upper") if key in element}
                ranges.append(_range(element["transform"], bounds, self._version, where))
                if not bounds:
                    raise SavedDrawsError("InvalidValue", f"{where} needs only the name of a transform without bounds.")
            else:
                ranges.append(_range(element, {}, self._version, where))
        if any(item.transform == "stickBreaking" for item in ranges):
            raise SavedDrawsError("UnknownType", f"The proportions of {where} have one transform together.")
        if all(item == ranges[0] for item in ranges):
            raise SavedDrawsError("InvalidValue", f"The elements of {where} have one transform, so it is not a list.")
        return ranges

    def _variable(self, item: Json, index: int, parameters: list[_Parameter]) -> _Variable:
        where = f"variables[{index}]"
        column = None
        sets = 0
        if isinstance(item, dict) and "parameter" in item:
            check_fields(item, where, {"parameter", "values"}, {"coordinates"})
            name, length, dimension, ranges, sets = item_at(parameters, item["parameter"], where)
            if ("coordinates" in item) != (ranges != [IDENTITY]):
                raise SavedDrawsError("InvalidValue", f"{where} and its transform disagree on coordinates.")
        else:
            check_fields(item, where, {"name", "length", "values"}, {"dimension", "schema", "column"})
            name, length, ranges = text_of(item["name"], where), item["length"], [IDENTITY]
            dimension = self._dimension_of(item, where)
            if ("schema" in item) != ("column" in item):
                raise SavedDrawsError("MissingField", f"{where} needs both a schema and a column, or neither.")
            if "schema" in item:
                columns = item_at(self._schemas, item["schema"], where).labels.values
                column = item_at(cast("Sequence[str]", columns), item["column"], where)
        values = self._finite(item["values"], (self._chains, self._draws, length), where)
        for position, (transform, lower, upper) in enumerate(ranges):
            part = values if len(ranges) == 1 else values[..., position]
            if transform == "log":
                _require(part > 0, where, "numbers above 0")
            elif transform != "identity":
                _require((part >= lower) & (part <= upper), where, f"numbers from {lower} to {upper}")
        if sets:
            totals = values.reshape(self._chains, self._draws, sets, -1).sum(axis=-1)
            _require(np.abs(totals - 1) <= 1e-12, where, "proportions with a total of 1 in each group")
        return _Variable(name, dimension, values, column, "parameter" not in item)

    def _dimension_of(self, item: Json, where: str, sets: int = 0) -> _Dimension | None:
        """Return the dimension of an item, or None for a single value. Each set of proportions adds one value."""
        length = integer_of(item["length"], where, 1) + sets
        if "dimension" in item:
            dimension = item_at(self._dimensions, item["dimension"], where)
            if dimension.length != length:
                raise SavedDrawsError("DimensionMismatch", f"{where} and its dimension have different lengths.")
            return dimension
        if length == 1:
            return None
        # The name that ArviZ gives to a dimension without one.
        return _Dimension(f"{text_of(item['name'], where)}_dim_0", length, None, None, (where,))

    def _dimension(self, item: Json, index: int) -> _Dimension:
        where = f"dimensions[{index}]"
        # Version 1 has no approximate curves.
        added = {"curve"} if self._version >= 2 else set()
        if self._version >= 5:
            added |= {"rowSchema", "columnSchema"}
        check_fields(item, where, {"name", "length"}, {"schema", "elementNames", "trainingRows"} | added)
        name = text_of(item["name"], where)
        length = integer_of(item["length"], where, 1)
        if item.get("trainingRows", True) is not True:
            raise SavedDrawsError("InvalidValue", f"trainingRows in {where} can only be true.")
        # The rows of a curve can have names, but the elements of groups already have their keys.
        if "schema" in item and {"elementNames", "trainingRows"} & item.keys():
            raise SavedDrawsError("InvalidValue", f"{where} has groups and something else that describes its elements.")
        if "curve" in item and {"schema", "trainingRows"} & item.keys():
            raise SavedDrawsError("InvalidValue", f"{where} has a curve, and groups or training rows.")
        sides = [item[side] for side in ("rowSchema", "columnSchema") if side in item]
        if sides and ("elementNames" not in item or {"curve", "trainingRows"} & item.keys()):
            raise SavedDrawsError(
                "InvalidValue", f"{where} has the groups of a table, and does not name its cells alone."
            )
        curve = _curve(item["curve"], where) if "curve" in item else None
        if "schema" in item:
            schema = item_at(self._schemas, item["schema"], where)
            if schema.keys is None:
                raise SavedDrawsError("InvalidReference", f"The schema of {where} has no groups.")
            if schema.group != name:
                raise SavedDrawsError("DimensionMismatch", f"{where} and its groups have different names.")
            labels = schema.keys
        elif "elementNames" in item:
            names = item["elementNames"]
            if not isinstance(names, list):
                raise SavedDrawsError("InvalidValue", f"The element names of {where} are not a list of text.")
            for text in names:
                text_of(text, where)
            if len(set(names)) != len(names):
                raise SavedDrawsError("RepeatedKey", f"{where} repeats an element name.")
            if sides:
                self._check_table(sides, length, where)
            labels = _text_labels(names)
        else:
            # Nothing shows that the elements of two unlabeled dimensions match, so keep them apart.
            return _Dimension(name, length, None, None, (where,), curve)
        if len(labels.values) != length:
            raise SavedDrawsError("DimensionMismatch", f"The number of labels of {where} is not its length.")
        return _labeled(name, labels)._replace(curve=curve)

    def _check_table(self, sides: list[object], length: int, where: str) -> None:
        """Check the groups of the rows and columns of a table. The names of the cells already have both keys."""
        cells = 1
        for side in sides:
            keys = item_at(self._schemas, side, where).keys
            if keys is None:
                raise SavedDrawsError("InvalidReference", f"A schema of {where} has no groups.")
            cells *= len(keys.values)
        # If only one side has groups, the file does not hold the size of the other.
        if cells == 0 or (length != cells if len(sides) == 2 else length % cells != 0):
            raise SavedDrawsError("DimensionMismatch", f"The groups of {where} do not match its cells.")

    def _schema(self, item: Json, index: int) -> _Schema:
        """Read the column names and the group keys of a design schema. Nothing else in it is used."""
        where = f"schemas[{index}]"
        check_format(item, "axiotypic.design-schema")
        required = {"format", "version", "intercept", "inputs", "terms", "columns"}
        check_fields(item, where, required, {"groups", "designs", "varying"})
        columns = item["columns"]
        if not isinstance(columns, list):
            raise SavedDrawsError("InvalidValue", f"The columns of {where} are not a list of text.")
        for column in columns:
            text_of(column, where)
        keys = group = None
        if "groups" in item:
            groups = items_of(item, "groups")
            if len(groups) != 1 or columns:
                raise SavedDrawsError("InvalidValue", f"{where} must hold either columns or one set of groups.")
            keys = _keys(groups[0], f"{where}.groups[0]")
            group = groups[0]["name"]
        # Many parameters can refer to one schema, so make its labels once.
        return _Schema(_column_labels(columns), keys, group)

    def _sample_stats(self) -> xr.Dataset:
        sampler = self._content["sampler"]
        check_fields(sampler, "sampler", SAMPLER_SETTINGS | SAMPLER_RECORDS | {"terminations"}, {"initialStepSize"})
        if sampler["method"] != "nuts":
            raise SavedDrawsError("UnknownType", "The sampling method is unknown.")
        _check_settings(sampler)
        words = sampler["terminations"]
        if not isinstance(words, list) or not all(isinstance(word, str) and word in TERMINATIONS for word in words):
            raise SavedDrawsError("UnknownType", "A reason to stop a transition is unknown.")
        if len(set(words)) != len(words):
            raise SavedDrawsError("RepeatedKey", "A reason to stop a transition is repeated.")

        shape = (self._chains, self._draws)
        codes = self._array(sampler["termination"], "U8", shape, "sampler.termination")
        _require(codes < len(words), "sampler.termination", "positions in the list of terminations")
        density = self._finite(sampler["logDensity"], shape, "sampler.logDensity")
        energy = self._finite(sampler["energy"], shape, "sampler.energy")
        acceptance = self._finite(sampler["meanAcceptance"], shape, "sampler.meanAcceptance")
        depth = self._array(sampler["depth"], "I32", shape, "sampler.depth")
        steps = self._array(sampler["leapfrogSteps"], "I32", shape, "sampler.leapfrogSteps")
        # This is infinite after a step that failed.
        increase = self._array(sampler["maximumEnergyIncrease"], "F64", shape, "sampler.maximumEnergyIncrease")
        diverging = np.array([word == "divergence" for word in words])[codes]
        _require((acceptance >= 0) & (acceptance <= 1), "sampler.meanAcceptance", "numbers from 0 to 1")
        _require((depth >= 0) & (depth <= sampler["maxDepth"]), "sampler.depth", "numbers from 0 to maxDepth")
        _require(steps >= 1, "sampler.leapfrogSteps", "numbers of 1 or more")
        _require(increase >= 0, "sampler.maximumEnergyIncrease", "numbers of 0 or more")
        _require(
            diverging == (increase > sampler["maxEnergyIncrease"]),
            "sampler.termination",
            "a divergence exactly where the energy increase is above maxEnergyIncrease",
        )
        _require(energy >= -density, "sampler.energy", "energies no lower than minus the log density")
        records = {
            "lp": density,
            "energy": energy,
            "acceptance_rate": acceptance,
            "tree_depth": depth,
            "n_steps": steps,
            "diverging": diverging,
        }
        axes = tuple(self._sample)
        data = {name: (axes, values) for name, values in records.items()}
        return xr.Dataset(data, self._sample_coordinates(), self._attributes)

    def _sample_coordinates(self) -> dict[str, Values]:
        # Call this only after some array has shown that the file has this many draws.
        return {name: np.arange(size) for name, size in self._sample.items()}

    def _check_references(self) -> None:
        """Check that the content uses each array exactly once."""
        used = []
        waiting: list[Any] = [self._content]
        while waiting:
            node = waiting.pop()
            if isinstance(node, dict):
                if "array" in node:
                    used.append(node["array"] if len(node) == 1 and isinstance(node["array"], str) else None)
                waiting.extend(node.values())
            elif isinstance(node, list):
                waiting.extend(node)
        if len(used) != len(self._arrays) or set(used) != self._arrays.keys():
            raise SavedDrawsError("InvalidReference", "The content must use each array exactly once.")

    def _array(self, reference: Json, dtype: str, shape: tuple[int, ...], where: str) -> Values:
        if not isinstance(reference, dict) or "array" not in reference:
            raise SavedDrawsError("InvalidReference", f"{where} does not refer to an array.")
        array = self._arrays[reference["array"]]
        if array.dtype != dtype:
            raise SavedDrawsError("InvalidValue", f"The array of {where} has the type {array.dtype}, not {dtype}.")
        if array.shape != shape:
            raise SavedDrawsError("DimensionMismatch", f"The array of {where} should have the shape {shape}.")
        saved = NUMPY_TYPES[dtype]
        values = np.frombuffer(self._data, saved, math.prod(shape), array.start).reshape(shape)
        # A copy in the byte order of this machine, so that the caller can change it.
        return values.astype(saved.newbyteorder("="))

    def _finite(self, reference: Json, shape: tuple[int, ...], where: str) -> Values:
        values = self._array(reference, "F64", shape, where)
        if not np.isfinite(values).all():
            raise SavedDrawsError("InvalidValue", f"The array of {where} holds NaN or infinity.")
        return values


def _range(transform: object, bounds: Json, version: int, where: str) -> _Range:
    if transform == "scaledLogit" and version >= 2:
        for key in ("lower", "upper"):
            if key not in bounds:
                raise SavedDrawsError("MissingField", f"{where} has no {key}.")
        lower, upper = (number_of(bounds[key], where) for key in ("lower", "upper"))
        if not lower < upper:
            raise SavedDrawsError("InvalidValue", f"The upper bound of {where} is not above the lower one.")
        return _Range("scaledLogit", lower, upper)
    if transform in ("lowerLog", "upperLog") and version >= 5:
        key = "lower" if transform == "lowerLog" else "upper"
        if key not in bounds:
            raise SavedDrawsError("MissingField", f"{where} has no {key}.")
        if len(bounds) > 1:
            raise SavedDrawsError("InvalidValue", f"The transform {transform} of {where} takes only {key}.")
        bound = number_of(bounds[key], where)
        return _Range("lowerLog", bound, math.inf) if key == "lower" else _Range("upperLog", -math.inf, bound)
    known = ("identity", "log", "logit") if version < 4 else ("identity", "log", "logit", "stickBreaking")
    if not isinstance(transform, str) or transform not in known:
        raise SavedDrawsError("UnknownType", f"The transform of {where} is unknown.")
    if bounds:
        raise SavedDrawsError("InvalidValue", f"The transform {transform} of {where} takes no bounds.")
    return _Range(transform, 0, 1) if transform in ("logit", "stickBreaking") else _Range(transform)


def _curve(item: Json, where: str) -> Json | None:
    """Return the settings of an approximate curve, or None if the values are not its coefficients."""
    where = f"The curve of {where}"
    check_fields(item, where, {"center", "halfWidth", "kernel", "holdsCoefficients"})
    center, half_width = (number_of(item[key], where) for key in ("center", "halfWidth"))
    if not -math.inf < center - half_width < center < center + half_width < math.inf:
        raise SavedDrawsError("InvalidValue", f"{where} has no interval on both sides of its center.")
    if item["kernel"] != "squaredExponential":
        raise SavedDrawsError("UnknownType", f"{where} has an unknown kernel.")
    if not isinstance(item["holdsCoefficients"], bool):
        raise SavedDrawsError("InvalidValue", f"{where} does not say with true or false whether it holds coefficients.")
    if not item["holdsCoefficients"]:
        return None
    return {"curve_center": center, "curve_half_width": half_width, "curve_kernel": item["kernel"]}


def _response_arrays(arrays: Responses | None, group: str, sample_shape: tuple[int, ...]) -> dict[str, Values]:
    if arrays is None:
        return {}
    if not isinstance(arrays, Mapping):
        raise ValueError(f"{group} needs a mapping from response names to arrays.")
    result = {}
    for name, array in arrays.items():
        text_of(name, group)
        values = np.asarray(array)
        if values.ndim != len(sample_shape) + 1 or values.shape[:-1] != sample_shape or not values.shape[-1]:
            raise ValueError(f"{group} for {name!r} needs the shape {(*sample_shape, 'rows')} with at least one row.")
        # asarray drops a mask and would expose the values underneath it.
        if np.ma.is_masked(array) or values.dtype.kind not in ("b", "i", "u", "f") or not np.isfinite(values).all():
            raise ValueError(f"{group} for {name!r} needs finite real numbers.")
        result[name] = values.copy()
    return result


def _check_settings(sampler: Json) -> None:
    """Check the settings of the sampler. The tree does not hold them, but the records must agree with them."""
    integer_of(sampler["warmup"], "sampler.warmup", 1, MAX_INT32)
    integer_of(sampler["maxDepth"], "sampler.maxDepth", 1, 30)
    if not isinstance(sampler["adaptMass"], bool):
        raise SavedDrawsError("InvalidValue", "sampler.adaptMass must be true or false.")
    for name in ("targetAcceptance", "initialStepSize", "maxEnergyIncrease"):
        if name in sampler:
            limit = 1 if name == "targetAcceptance" else math.inf
            if not 0 < number_of(sampler[name], f"sampler.{name}") < limit:
                raise SavedDrawsError("InvalidValue", f"sampler.{name} is not in its range.")


def _require(valid: Values, where: str, expected: str) -> None:
    if not valid.all():
        raise SavedDrawsError("InvalidValue", f"The array of {where} must hold {expected}.")


def _keys(group: Json, where: str) -> _Labels:
    check_fields(group, where, {"name", "type", "comparer", "keys"})
    kind, keys = group["type"], group["keys"]
    if not isinstance(kind, str) or not isinstance(keys, list):
        raise SavedDrawsError("InvalidValue", f"{where} needs a type and a list of keys.")
    base = kind.removeprefix("na_")
    comparers: tuple[str, ...] = ("default",)
    if base == "string":
        comparers = ("ordinal",) if kind == "na_string" else ("ordinal", "ordinalIgnoreCase")
        valid = all(isinstance(key, str) for key in keys)
    elif base == "bool":
        valid = all(isinstance(key, bool) for key in keys)
    elif base in INTEGER_KEYS:
        limits = np.iinfo(INTEGER_KEYS[base])
        valid = all(is_integer(key, int(limits.min)) and key <= limits.max for key in keys)
    else:
        raise SavedDrawsError("UnknownType", f"The type of the keys of {where} is unknown.")
    if group["comparer"] not in comparers:
        raise SavedDrawsError("UnsupportedComparer", f"The comparer of {where} does not fit the type of its keys.")
    if not valid:
        raise SavedDrawsError("InvalidValue", f"A key of {where} does not have the type of the group.")
    if base == "string":
        repeated = len(set(keys)) != len(keys)
        labels = _text_labels(keys)
    else:
        # Python does not randomize the hash of a number, so chosen keys can make a set very slow. Sort them instead.
        values = np.array(keys, dtype=np.dtype(bool) if base == "bool" else INTEGER_KEYS[base])
        ordered = np.sort(values)
        repeated = bool((ordered[1:] == ordered[:-1]).any())
        labels = _labels(values)
    if repeated:
        raise SavedDrawsError("RepeatedKey", f"{where} repeats a key.")
    return labels


def _text_labels(texts: list[str]) -> _Labels:
    # An array of fixed-width text would drop null characters at the end, and one long label would widen them all.
    labels = np.empty(len(texts), dtype=object)
    labels[:] = texts
    return _labels(labels)


def _column_labels(columns: list[str]) -> _Labels:
    """Return the column names as labels. Names that are repeated get their positions, such as Intercept (0)."""
    counts = Counter(columns)
    if len(counts) == len(columns):
        return _text_labels(columns)
    taken = set(columns)
    labels = []
    for position, column in enumerate(columns):
        label = column
        while counts[column] > 1 and label in taken:
            label += f" ({position})"
        taken.add(label)
        labels.append(label)
    # The names in the file decide which dimensions are one.
    return _Labels(_text_labels(labels).values, columns, ("repeated", tuple(columns)))


def _labels(values: Values) -> _Labels:
    # The identity is a key of a dictionary. As in _keys, chosen numbers could make that slow, so hold them as text.
    return _Labels(values, None, (values.dtype.kind, tuple(map(str, values.tolist()))))


def _labeled(name: str, labels: _Labels) -> _Dimension:
    # Dimensions with the same name and labels are one dimension.
    return _Dimension(name, len(labels.values), labels.values, labels.saved, (name, labels.identity))


def _free_name(name: str, taken: set[str], reserved: Collection[str], suffixes: dict[str, int]) -> str:
    """Return the name, or the first of name_2, name_3 and so on that is free, and mark it as taken.

    A tree cannot hold a slash or a null character in a name, netCDF cannot hold the name ".", and ".." means the
    parent of a group. h5netcdf removes the text _nc4_non_coord_ from any part of a name. A reserved name is free only
    for the item that has it in the file.
    """
    clean = "_" if name in (".", "..") else name.replace("/", "_").replace("\0", "_")
    # The hyphen also keeps the letters around this text from making it again.
    clean = clean.replace("_nc4_non_coord_", "_nc4-non_coord_")
    candidate = clean
    if candidate in taken or (candidate != name and candidate in reserved):
        # Many names can give the same text. Each earlier suffix is still taken or reserved.
        number = suffixes.get(clean, 1)
        while True:
            number += 1
            candidate = f"{clean}_{number}"
            if candidate not in taken and candidate not in reserved:
                break
        suffixes[clean] = number
    taken.add(candidate)
    return candidate
