"""Strict validation for native Nsight Compute source-page CSV exports."""

from __future__ import annotations

import csv
import gzip
import re
from pathlib import Path
from typing import Any


_ADDRESS_COLUMNS = {
    "address",
    "sassaddress",
    "instructionaddress",
    "pc",
    "programcounter",
    "offset",
}
_LINE_COLUMNS = {"line", "linenumber", "sourceline", "sourcelinenumber"}
_FILE_COLUMNS = {"file", "filename", "sourcefile", "sourcefilename"}
_TEXT_COLUMNS = {
    "source",
    "sourcecode",
    "cudasource",
    "cuda",
    "ptx",
    "ptxsource",
}
_MISSING_VALUES = {
    "",
    "-",
    "--",
    "n/a",
    "na",
    "not available",
    "unknown",
    "<unknown>",
    "file not found",
}


def _header_token(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lstrip("\ufeff").strip().lower())


def _value(record: dict[str, str], columns: set[str]) -> str:
    for column in sorted(columns):
        value = record.get(column, "").strip()
        if value.lower() not in _MISSING_VALUES:
            return value
    return ""


def _address(value: str) -> str | None:
    compact = value.strip().replace("`", "")
    if re.fullmatch(r"(?:0x)?[0-9a-fA-F]+", compact) is None:
        return None
    digits = compact[2:] if compact.lower().startswith("0x") else compact
    return f"0x{int(digits, 16):x}" if digits else None


def _line(value: str) -> int | None:
    match = re.search(r"(?:^|:)([1-9][0-9]*)$", value.strip())
    return int(match.group(1)) if match is not None else None


def parse_source_correlation_csv(path: str | Path) -> list[dict[str, Any]]:
    """Return rows proving SASS-PC to source-file, line, or source-text mapping.

    NCU has changed surrounding identity and metric columns across releases, so
    the parser keys only on semantic source-page columns. A SASS address alone
    is insufficient and source hashes are never considered correlation.
    """

    source_path = Path(path)
    if not source_path.is_file() or source_path.is_symlink():
        raise ValueError(f"native NCU source CSV must be a regular file: {source_path}")
    if source_path.stat().st_size <= 0:
        raise ValueError(f"native NCU source CSV is empty: {source_path}")
    opener = gzip.open if source_path.suffix == ".gz" else open
    try:
        with opener(
            source_path,
            "rt",
            encoding="utf-8-sig",
            errors="strict",
            newline="",
        ) as stream:
            rows = list(csv.reader(stream))
    except (OSError, UnicodeDecodeError, csv.Error) as error:
        raise ValueError(
            f"native NCU source CSV is not parseable: {source_path}: {error}"
        ) from error

    header_index: int | None = None
    header: list[str] = []
    for index, cells in enumerate(rows):
        tokens = [_header_token(cell) for cell in cells]
        token_set = set(tokens)
        if token_set & _ADDRESS_COLUMNS and token_set & (
            _LINE_COLUMNS | _FILE_COLUMNS | _TEXT_COLUMNS
        ):
            header_index = index
            header = tokens
            break
    if header_index is None:
        raise ValueError(f"native NCU source CSV has no source-page header: {source_path}")
    nonempty_header = [token for token in header if token]
    if len(nonempty_header) != len(set(nonempty_header)):
        raise ValueError(f"native NCU source CSV has duplicate columns: {source_path}")

    correlations: list[dict[str, Any]] = []
    for row_number, cells in enumerate(rows[header_index + 1 :], header_index + 2):
        if not cells or not any(cell.strip() for cell in cells):
            continue
        if [_header_token(cell) for cell in cells] == header:
            continue
        if len(cells) < len(header):
            cells = [*cells, *("" for _ in range(len(header) - len(cells)))]
        record = {
            key: value.strip()
            for key, value in zip(header, cells[: len(header)])
            if key
        }
        address_raw = _value(record, _ADDRESS_COLUMNS)
        address = _address(address_raw) if address_raw else None
        if address is None:
            continue
        line_raw = _value(record, _LINE_COLUMNS)
        line = _line(line_raw) if line_raw else None
        source_file = _value(record, _FILE_COLUMNS)
        source_text = _value(record, _TEXT_COLUMNS)
        if line is None and not source_file and not source_text:
            continue
        correlations.append(
            {
                "source_row": row_number,
                "sass_address": address,
                "source_line": line,
                "source_file": source_file or None,
                "source_text": source_text or None,
            }
        )
    return correlations
