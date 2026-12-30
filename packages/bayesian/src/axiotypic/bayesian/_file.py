"""Read the layout and the strict JSON that every file saved by Axiotypic shares.

https://github.com/axiotypic/axiotypic-dotnet/blob/main/docs/saved-files.md describes them. A file is untrusted, so
every size, position and name is checked before use.
"""

import hashlib
import itertools
import json
import math
import re
import sys
from collections.abc import Sequence, Set
from typing import Any, NamedTuple, NoReturn, TypeGuard

# The default limits of .NET.
MAX_FILE_BYTES = 1 << 30
MAX_HEADER_BYTES = 2 << 20
MAX_MANIFEST_BYTES = 16 << 20
MAX_ARRAYS = 4096
MAX_NESTING = 16

# The largest finite float64 has 309 digits. Python has a limit too, but an environment variable can change it.
MAX_DIGITS = 400

HASH_BYTES = 32
ELEMENT_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "F16": 2,
    "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8,
}  # fmt: skip

type Json = dict[str, Any]


class SavedDrawsError(ValueError):
    """The file is damaged, unknown or not suitable for ArviZ.

    `word` names the kind of problem. It is a word from the
    [list](https://github.com/axiotypic/axiotypic-dotnet/blob/main/docs/saved-files.md#errors) that .NET also uses, and
    the message starts with it.
    """

    def __init__(self, word: str, message: str) -> None:
        # Both arguments, so that the error can go from one process to another.
        super().__init__(word, message)
        self.word = word

    def __str__(self) -> str:
        return f"{self.word}. {self.args[1]}"


class Array(NamedTuple):
    """The type and shape of an array, and the position of its first byte in the file."""

    dtype: str
    shape: tuple[int, ...]
    start: int


def read_layout(data: bytearray) -> tuple[dict[str, Array], bytearray]:
    """Check the checksum and the layout, and return the arrays and the bytes of the manifest."""
    # The hash is always the last 32 bytes, so this check trusts nothing in the file.
    end = len(data) - HASH_BYTES
    if end < 8 or hashlib.sha256(memoryview(data)[:end]).digest() != data[end:]:
        raise SavedDrawsError(
            "Damaged",
            "The checksum does not match. The file has changed since it was saved, or Axiotypic did not save it.",
        )

    length = int.from_bytes(data[:8], "little")
    if length > MAX_HEADER_BYTES:
        raise SavedDrawsError("LimitExceeded", f"The header has more than {MAX_HEADER_BYTES} bytes.")
    start = 8 + length
    if start > end or length % 8 != 0:
        raise SavedDrawsError("InvalidLayout", "The length of the header is wrong.")
    header = parse(data[8:start], "header")
    layout = header.pop("__metadata__", None)
    if not isinstance(layout, dict) or "axiotypic" not in layout:
        raise SavedDrawsError("UnknownFormat", "The header does not say that Axiotypic saved this file.")
    if layout != {"axiotypic": "1"}:
        raise SavedDrawsError("UnknownVersion", "This version of axiotypic-bayesian reads version 1 of the layout.")
    if len(header) > MAX_ARRAYS:
        raise SavedDrawsError("LimitExceeded", f"The file has more than {MAX_ARRAYS} arrays.")

    arrays: dict[str, Array] = {}
    position = 0
    for name, entry in header.items():
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,200}", name):
            raise SavedDrawsError("InvalidLayout", f"The name of array {len(arrays)} is not allowed.")
        check_fields(entry, f"array {name}", {"dtype", "shape", "data_offsets"})
        dtype, shape, offsets = entry["dtype"], entry["shape"], entry["data_offsets"]
        if not isinstance(dtype, str) or dtype not in ELEMENT_BYTES:
            raise SavedDrawsError("UnknownType", f"The type of array {name} is unknown.")
        if not isinstance(shape, list) or not 1 <= len(shape) <= 8 or not all(is_integer(size, 1) for size in shape):
            raise SavedDrawsError("InvalidLayout", f"The shape of array {name} is wrong.")
        # Python integers do not overflow.
        stop = position + math.prod(shape) * ELEMENT_BYTES[dtype]
        if not isinstance(offsets, list) or not all(map(is_integer, offsets)) or offsets != [position, stop]:
            raise SavedDrawsError("InvalidLayout", f"The position of array {name} is wrong.")
        arrays[name] = Array(dtype, tuple(shape), start + position)
        position = stop
    if start + position != len(data):
        raise SavedDrawsError("InvalidLayout", "The arrays do not fill the file.")

    names = list(arrays)
    if len(names) < 2 or names[0] != "manifest" or names[-1] != "sha256":
        raise SavedDrawsError("InvalidLayout", "The first array must be the manifest and the last one the checksum.")
    # The order by size starts after the manifest.
    sizes = [ELEMENT_BYTES[arrays[name].dtype] for name in names[1:]]
    if any(size > previous for previous, size in itertools.pairwise(sizes)):
        raise SavedDrawsError("InvalidLayout", "Arrays with larger elements must come first.")
    manifest = arrays.pop("manifest")
    if (
        manifest.dtype != "U8"
        or len(manifest.shape) != 1
        or manifest.shape[0] % 8 != 0
        or arrays.pop("sha256")[:2] != ("U8", (HASH_BYTES,))
    ):
        raise SavedDrawsError("InvalidLayout", "The manifest or the checksum has a wrong type or size.")
    if manifest.shape[0] > MAX_MANIFEST_BYTES:
        raise SavedDrawsError("LimitExceeded", f"The manifest has more than {MAX_MANIFEST_BYTES} bytes.")
    return arrays, data[manifest.start : manifest.start + manifest.shape[0]]


def check_format(value: object, name: str, newest: int = 1) -> int:
    """Check the name and the version of a format, and return the version."""
    if not isinstance(value, dict) or value.get("format") != name:
        saved = value.get("format") if isinstance(value, dict) else None
        raise SavedDrawsError("UnknownFormat", f"Expected the format {name}, and the file has {shorten(saved)}.")
    version = value.get("version")
    if not is_integer(version) or not 1 <= version <= newest:
        known = "version 1" if newest == 1 else f"versions 1 to {newest}"
        raise SavedDrawsError(
            "UnknownVersion",
            f"This version of axiotypic-bayesian reads {known} of {name}, and the file has {shorten(version)}.",
        )
    return version


def parse(data: bytearray, part: str) -> Json:
    """Parse strict JSON whose top level is an object."""

    def unique(pairs: list[tuple[str, Any]]) -> Json:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise SavedDrawsError("RepeatedField", f"The {part} repeats a field.")
        return result

    def real(text: str) -> float:
        value = float(text)
        if not math.isfinite(value):
            raise SavedDrawsError("InvalidValue", f"The {part} has a number that is too large.")
        return value

    def integer(text: str) -> int:
        if len(text) > MAX_DIGITS:
            raise SavedDrawsError("InvalidValue", f"The {part} has a number that is too large.")
        return int(text)

    def constant(text: str) -> NoReturn:
        raise SavedDrawsError("InvalidJson", f"The {part} is not valid JSON.")

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SavedDrawsError("InvalidText", f"The {part} is not valid UTF-8.") from error
    if not text.startswith("{"):
        raise SavedDrawsError("InvalidJson", f"The {part} is not a JSON object.")
    # The parser calls itself for each level, and how deep it can go depends on the machine. So check the depth first.
    too_deep = SavedDrawsError("LimitExceeded", f"The {part} has more than {MAX_NESTING} levels.")
    if _is_nested_deeper(text, MAX_NESTING):
        raise too_deep
    try:
        # The text starts with a brace, so the value is an object.
        value: Json = json.loads(
            text, object_pairs_hook=unique, parse_float=real, parse_int=integer, parse_constant=constant
        )
    except SavedDrawsError:
        raise
    except ValueError as error:
        raise SavedDrawsError("InvalidJson", f"The {part} is not valid JSON.") from error
    except RecursionError as error:
        # The caller can have used almost all of the stack.
        raise too_deep from error

    waiting: list[Any] = [value]
    while waiting:
        node = waiting.pop()
        if isinstance(node, (dict, list)):
            waiting.extend(node)
            if isinstance(node, dict):
                waiting.extend(node.values())
        elif node is None:
            raise SavedDrawsError("MissingField", f"The {part} has a null value.")
        elif isinstance(node, str) and not _is_unicode(node):
            raise SavedDrawsError("InvalidText", f"The {part} has half of a Unicode character.")
    return value


def _is_nested_deeper(text: str, levels: int) -> bool:
    """Find whether JSON text has more levels of objects and arrays, without a call to itself.

    The count is right for valid JSON. After a syntax error it can be wrong. If it is too low, the parser stops at the
    error. If it is too high, the file is refused for its depth and not for the error.
    """
    depth = 0
    # The first choice takes a whole string, so that its brackets do not count. It also takes one with no end, because
    # another try from each quote inside it would take quadratic time.
    for token in re.finditer(r'"(?:[^"\\]++|\\.)*+"?|[\[{]|[\]}]', text, re.DOTALL):
        if token[0] in ("[", "{"):
            depth += 1
            if depth > levels:
                return True
        elif token[0] in ("]", "}"):
            depth -= 1
    return False


def _is_unicode(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def check_fields(value: object, where: str, required: Set[str], optional: Set[str] = frozenset()) -> None:
    """Check that a value is an object with every required field and no unknown one."""
    if not isinstance(value, dict):
        raise SavedDrawsError("InvalidValue", f"{where} is not a JSON object.")
    if missing := required - value.keys():
        raise SavedDrawsError("MissingField", f"{where} has no field {min(missing)}.")
    if unknown := value.keys() - required - optional:
        raise SavedDrawsError("UnknownField", f"{where} has the unknown field {shorten(min(unknown))}.")


def items_of(value: Json, name: str) -> list[Any]:
    """Return a field that holds a list, or an empty list if the field is missing."""
    items = value.get(name, [])
    if not isinstance(items, list):
        raise SavedDrawsError("InvalidValue", f"{name} is not a list.")
    return items


def item_at[T](items: Sequence[T], index: object, where: str) -> T:
    """Return the item that another part of the file refers to by its position."""
    if not is_integer(index) or index >= len(items):
        raise SavedDrawsError("InvalidReference", f"{where} refers to an item that does not exist.")
    return items[index]


def is_integer(value: object, minimum: int = 0) -> TypeGuard[int]:
    """Find whether a value is a whole number of at least the minimum."""
    # In Python, True is also an integer.
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def integer_of(value: object, where: str, minimum: int = 0, maximum: int = (1 << 64) - 1) -> int:
    """Return a whole number in the range."""
    if not is_integer(value, minimum) or value > maximum:
        raise SavedDrawsError("InvalidValue", f"{where} needs a whole number from {minimum} to {maximum}.")
    return value


def number_of(value: object, where: str) -> float:
    """Return a finite number."""
    # An integer in the file can be too large for a float64.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not abs(value) <= sys.float_info.max:
        raise SavedDrawsError("InvalidValue", f"{where} needs a finite number.")
    return float(value)


def text_of(value: object, where: str) -> str:
    """Return text that is more than space."""
    # Python counts four control characters as space, and .NET does not.
    if not isinstance(value, str) or all(letter.isspace() and not "\x1c" <= letter <= "\x1f" for letter in value):
        raise SavedDrawsError("InvalidText", f"{where} needs a name.")
    return value


def shorten(value: object) -> str:
    """Describe a value from the file in a message."""
    # repr escapes control characters, which could change a terminal.
    text = repr(value) if isinstance(value, (str, int, float)) else "no such value"
    return text if len(text) <= 80 else text[:77] + "..."
