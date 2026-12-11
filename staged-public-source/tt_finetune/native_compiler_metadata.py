"""HOST-only metadata extraction in an isolated runtime-loading process."""
from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import sys

from .runtime.native_input_tape import digest


def decode_metadata_report(raw):
    """Read SDK metadata without changing the immutable numerical Binary.

    FlatBuffers emits unquoted ``inf``/``nan`` attribute values. JSON has no
    representation for those IEEE values. Retain their exact spelling as a
    string in derived metadata; the runtime executes the original Binary,
    never these diagnostic strings. Quoted debug text is copied verbatim.
    """
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    pieces, replacements, index, previous = [], 0, 0, None
    boundaries = " \t\r\n,]}:"
    symbols = {"inf", "-inf", "nan", "-nan"}
    while index < len(text):
        char = text[index]
        if char == '"':
            end = index + 1
            while end < len(text):
                if text[end] == "\\":
                    end += 2
                elif text[end] == '"':
                    end += 1
                    break
                else:
                    end += 1
            pieces.append(text[index:end])
            previous, index = '"', end
            continue
        if char in "-in" and previous in (None, ":", "[", ","):
            end = index
            while end < len(text) and text[end] not in boundaries:
                end += 1
            token = text[index:end]
            following = end
            while following < len(text) and text[following].isspace():
                following += 1
            if token in symbols and (following == len(text) or text[following] != ":"):
                pieces.append(json.dumps(token))
                replacements += 1
                previous, index = '"', end
                continue
        pieces.append(char)
        if not char.isspace():
            previous = char
        index += 1

    def reject_constant(token):
        raise ValueError("Unexpected non-JSON metadata constant: " + token)

    def finite_float(token):
        value = float(token)
        if not math.isfinite(value):
            raise ValueError("Overflowing finite metadata literal: " + token)
        return value

    document = json.loads("".join(pieces), parse_constant=reject_constant, parse_float=finite_float)
    if not isinstance(document, dict):
        raise ValueError("Native module metadata must be an object")
    return document, replacements


def extract(request_path):
    request = json.loads(Path(request_path).read_text())
    helper = request["helper"]
    if digest(helper["path"]) != helper["sha256"]:
        raise ValueError("Native metadata compiler helper changed")
    library = ctypes.CDLL(helper["path"])
    library.tt_modular_program_metadata.argtypes = [ctypes.c_char_p]
    library.tt_modular_program_metadata.restype = ctypes.c_int
    library.tt_modular_program_metadata_report.restype = ctypes.c_char_p
    output = Path(request["output"])
    output.mkdir()
    result = {}
    nonfinite_reports = []
    for image in request["images"]:
        path = Path(image["path"])
        if digest(path) != image["sha256"]:
            raise ValueError("Captured numerical module changed")
        if image["sha256"] in result:
            continue
        if library.tt_modular_program_metadata(str(path).encode()):
            raise ValueError("Captured numerical module schema/metadata failure: " + str(path))
        raw = library.tt_modular_program_metadata_report()
        raw_path = output / (image["sha256"] + ".raw.txt")
        try:
            document, replacements = decode_metadata_report(raw)
        except (ValueError, UnicodeError):
            raw_path.write_bytes(raw)
            raise
        if replacements:
            raw_path.write_bytes(raw)
            nonfinite_reports.append(dict(
                encoding="QUOTED_IEEE754_SYMBOLS_METADATA_ONLY_V1",
                raw_report=dict(path=str(raw_path), sha256=digest(raw_path)),
                numerical_image=image,
                metadata_helper=helper,
                replaced_literal_count=replacements,
                numerical_binary_modified=False,
            ))
        target = output / (image["sha256"] + ".json")
        target.write_text(json.dumps(document, allow_nan=False) + "\n")
        result[image["sha256"]] = dict(path=str(target), sha256=digest(target))
    if nonfinite_reports:
        # Separate provenance cannot alter the structural operation signatures
        # or the exact {path, sha256} ABI used by existing compiler consumers.
        (output / "nonfinite-reports.json").write_text(
            json.dumps(nonfinite_reports, indent=2, allow_nan=False) + "\n")
    (output / "index.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    extract(sys.argv[1])
