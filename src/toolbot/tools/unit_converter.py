"""Whitelisted unit converter tool backed by a fresh Pint UnitRegistry."""

from __future__ import annotations

import math

import pint

from toolbot.schemas import ToolResult

_AMBIGUOUS_UNITS = {"deg", "degree", "degrees"}

# Map normalized lowercase aliases to canonical Pint unit names.
_UNIT_ALIASES: dict[str, str] = {
    # Length
    "m": "meter",
    "meter": "meter",
    "meters": "meter",
    "km": "kilometer",
    "kilometer": "kilometer",
    "kilometers": "kilometer",
    "cm": "centimeter",
    "centimeter": "centimeter",
    "centimeters": "centimeter",
    "mm": "millimeter",
    "millimeter": "millimeter",
    "millimeters": "millimeter",
    "mi": "mile",
    "mile": "mile",
    "miles": "mile",
    "ft": "foot",
    "foot": "foot",
    "feet": "foot",
    "in": "inch",
    "inch": "inch",
    "inches": "inch",
    "yd": "yard",
    "yard": "yard",
    "yards": "yard",
    # Mass
    "kg": "kilogram",
    "kilogram": "kilogram",
    "kilograms": "kilogram",
    "g": "gram",
    "gram": "gram",
    "grams": "gram",
    "mg": "milligram",
    "milligram": "milligram",
    "milligrams": "milligram",
    "lb": "pound",
    "lbs": "pound",
    "pound": "pound",
    "pounds": "pound",
    "oz": "ounce",
    "ounce": "ounce",
    "ounces": "ounce",
    # Temperature
    "degc": "degC",
    "deg_c": "degC",
    "c": "degC",
    "celsius": "degC",
    "degf": "degF",
    "deg_f": "degF",
    "f": "degF",
    "fahrenheit": "degF",
    "k": "kelvin",
    "kelvin": "kelvin",
    # Time
    "s": "second",
    "sec": "second",
    "second": "second",
    "seconds": "second",
    "min": "minute",
    "minute": "minute",
    "minutes": "minute",
    "h": "hour",
    "hr": "hour",
    "hour": "hour",
    "hours": "hour",
    "d": "day",
    "day": "day",
    "days": "day",
    # Data (SI 1000 vs Binary 1024)
    "b": "byte",
    "byte": "byte",
    "bytes": "byte",
    "kb": "kilobyte",
    "kilobyte": "kilobyte",
    "kilobytes": "kilobyte",
    "mb": "megabyte",
    "megabyte": "megabyte",
    "megabytes": "megabyte",
    "gb": "gigabyte",
    "gigabyte": "gigabyte",
    "gigabytes": "gigabyte",
    "kib": "kibibyte",
    "kibibyte": "kibibyte",
    "kibibytes": "kibibyte",
    "mib": "mebibyte",
    "mebibyte": "mebibyte",
    "mebibytes": "mebibyte",
    "gib": "gibibyte",
    "gibibyte": "gibibyte",
    "gibibytes": "gibibyte",
}


def _resolve_unit(raw: str) -> str:
    key = raw.strip().lower()
    if key in _AMBIGUOUS_UNITS:
        raise ValueError("AMBIGUOUS_UNIT")
    canonical = _UNIT_ALIASES.get(key)
    if canonical is None:
        raise ValueError("UNKNOWN_UNIT")
    return canonical


def run_unit_converter(value: float, from_unit: str, to_unit: str) -> ToolResult:
    """Convert value from from_unit to to_unit using whitelisted units only."""
    if not math.isfinite(value):
        return ToolResult(
            tool="unit_converter",
            status="error",
            error_code="INVALID_VALUE",
            content="Unit converter error (INVALID_VALUE): value must be finite.",
        )

    try:
        src = _resolve_unit(from_unit)
    except ValueError as exc:
        code = str(exc)
        msg = (
            f"Unit '{from_unit}' is ambiguous (specify degC or degF)."
            if code == "AMBIGUOUS_UNIT"
            else f"Unsupported source unit '{from_unit}'."
        )
        return ToolResult(
            tool="unit_converter",
            status="error",
            error_code=code,
            content=f"Unit converter error ({code}): {msg}",
        )

    try:
        dst = _resolve_unit(to_unit)
    except ValueError as exc:
        code = str(exc)
        msg = (
            f"Unit '{to_unit}' is ambiguous (specify degC or degF)."
            if code == "AMBIGUOUS_UNIT"
            else f"Unsupported target unit '{to_unit}'."
        )
        return ToolResult(
            tool="unit_converter",
            status="error",
            error_code=code,
            content=f"Unit converter error ({code}): {msg}",
        )

    ureg = pint.UnitRegistry()
    try:
        quantity = ureg.Quantity(value, ureg.Unit(src))
        converted = quantity.to(ureg.Unit(dst))
    except pint.DimensionalityError:
        return ToolResult(
            tool="unit_converter",
            status="error",
            error_code="INCOMPATIBLE_UNITS",
            content=(
                f"Unit converter error (INCOMPATIBLE_UNITS): "
                f"cannot convert '{from_unit}' to '{to_unit}'."
            ),
        )

    magnitude = float(converted.magnitude)
    sig6 = f"{magnitude:.6g}"
    return ToolResult(
        tool="unit_converter",
        status="ok",
        content=f"{value} {from_unit} = {magnitude} {to_unit} (6 sig figs: {sig6} {to_unit})",
        metadata={"value": magnitude, "sig6": sig6, "from_unit": src, "to_unit": dst},
    )
