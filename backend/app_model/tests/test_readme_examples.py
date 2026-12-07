"""Fast checks that the JSON shown in the README and recorded in examples/responses matches service/schemas.py.

No network and no model: only the Pydantic models are used.

Tagging a README block: put the marker comment on the line right before the opening fence (blank lines between them
are allowed), naming a Pydantic model of ``service/schemas.py``::

    <!-- schema: HealthResponse -->
    ```json
    {"status": "ok", "model_loaded": true, "database": "ok"}
    ```

Untagged blocks are ignored. A tagged block must be strict JSON, validate against the model and use no key that the
model does not declare (a stale or misspelt field fails).

A marker may also name the recorded response the block was taken from, ``<!-- schema: PointResponse capture: point
-->``: the block must then equal the body of ``examples/responses/point.response.json`` wherever it is not cut (the
name ``request_example`` stands for ``examples/request_example.json``). Regenerate the recordings with
``examples/capture_responses.py`` (the fast-mode ones with ``examples/capture_fast_mode.py`` and the frost ones with
``examples/capture_frost.py``) and update the README when the model or the service changes.

Trim convention (the same that ``examples/capture_responses.py`` writes in ``*.trimmed.json``):

* A string element of an array that starts with ``…`` or ``...`` (e.g. ``"…"``, ``"… 9 en total"``,
  ``"… 17 filas"``) marks a cut array: the marker is removed and the array is checked with the elements shown.
* A key of an object that starts with ``…`` or ``...`` marks a cut object: the key is removed and the fields left
  out are not required.
* A string that ends with ``…`` (and is not a marker) is a cut string: the recorded value must start with it.
* Errors caused by the cut itself (too few elements, missing fields of a cut object) are ignored; any other error
  inside a cut array or object still fails.

Run from app_modelo/:  python -m pytest tests/test_readme_examples.py -q
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from service import schemas

APP_DIR = Path(__file__).resolve().parents[1]
README = APP_DIR / "README.md"
RESPONSES_DIR = APP_DIR / "examples" / "responses"
TRIM_MARKERS = ("…", "...")
REQUEST_EXAMPLE = APP_DIR / "examples" / "request_example.json"
BLOCK_PATTERN = re.compile(r"<!--\s*schema:\s*(?P<model>\w+)(?:\s+capture:\s*(?P<capture>\w+))?\s*-->\s*\n(?:[ \t]*\n)*"
                           r"```json[ \t]*\n(?P<body>.*?)\n```", re.DOTALL)
CAPTURE_MODELS: dict[str, type[BaseModel]] = {
    "health": schemas.HealthResponse,
    "model": schemas.ModelCardResponse,
    "activities": schemas.ActivitiesResponse,
    "forecast_create": schemas.ForecastResponse,
    "forecast_get": schemas.ForecastResponse,
    "forecast_get_cells": schemas.ForecastResponse,
    "forecast_create_fast": schemas.ForecastResponse,
    "forecast_get_fast_cells": schemas.ForecastResponse,
    "point": schemas.PointResponse,
    "alerts": schemas.AlertsResponse,
    "recommendations": schemas.RecommendationsResponse,
    "forecast_get_deleted": schemas.ErrorResponse,
    "frost": schemas.FrostResponse,
    "frost_risk_site": schemas.FrostResponse,
    "frost_error_lone_coordinate": schemas.ErrorResponse,
    "frost_error_threshold": schemas.ErrorResponse,
    "frost_error_cells": schemas.ErrorResponse,
    "frost_error_outside": schemas.ErrorResponse,
    "frost_error_valid_time": schemas.ErrorResponse,
}

Location = tuple[str | int, ...]


@dataclass(frozen=True)
class JsonBlock:
    """A README JSON block tagged with a schema marker.

    Attributes:
        model: Name of the Pydantic model in ``service.schemas``.
        body: Text of the block.
        line: Line of the README where the marker is.
        capture: Name of the recorded response the block must match, or None.
    """

    model: str
    body: str
    line: int
    capture: str | None = None


def is_marker(value: Any) -> bool:
    """Tell whether a value is a trim marker.

    Args:
        value: An array element or an object key.

    Returns:
        True for a string starting with ``…`` or ``...``.
    """
    return isinstance(value, str) and value.lstrip().startswith(TRIM_MARKERS)


def untrim(value: Any, location: Location = ()) -> tuple[Any, set[Location]]:
    """Remove the trim markers of a decoded JSON value.

    Args:
        value: The decoded JSON value.
        location: Location of ``value`` in the document, as Pydantic reports it.

    Returns:
        The value without markers and the locations of the cut arrays and objects.
    """
    cut: set[Location] = set()
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            if is_marker(key):
                cut.add(location)
                continue
            clean[key], inner = untrim(item, (*location, key))
            cut |= inner
        return clean, cut
    if isinstance(value, list):
        kept = [item for item in value if not is_marker(item)]
        if len(kept) < len(value):
            cut.add(location)
        items = []
        for index, item in enumerate(kept):
            clean_item, inner = untrim(item, (*location, index))
            items.append(clean_item)
            cut |= inner
        return items, cut
    return value, cut


def caused_by_cut(error: dict[str, Any], cut: set[Location]) -> bool:
    """Tell whether a validation error only reflects a trimmed array or object.

    Args:
        error: One error of ``ValidationError.errors()``.
        cut: Locations of the cut arrays and objects.

    Returns:
        True for a length error on a cut array or a missing field of a cut object.
    """
    location = tuple(error["loc"])
    if error["type"] in {"too_short", "too_long"}:
        return location in cut
    if error["type"] == "missing":
        return location[:-1] in cut
    return False


def resolve(schema: dict[str, Any], root: dict[str, Any]) -> dict[str, Any]:
    """Follow the ``$ref`` of a JSON schema node.

    Args:
        schema: A schema node.
        root: The whole schema, holding ``$defs``.

    Returns:
        The referenced node, or the node itself.
    """
    while "$ref" in schema:
        schema = root["$defs"][schema["$ref"].rsplit("/", 1)[-1]]
    return schema


def unknown_keys(value: Any, schema: dict[str, Any], root: dict[str, Any], location: Location = ()) -> list[str]:
    """List the object keys of a value that its JSON schema does not declare.

    Args:
        value: A decoded JSON value without trim markers.
        schema: Its JSON schema node.
        root: The whole schema, holding ``$defs``.
        location: Location of ``value``, for the messages.

    Returns:
        One ``location.key`` per undeclared key.
    """
    schema = resolve(schema, root)
    if "anyOf" in schema:
        kind = "object" if isinstance(value, dict) else "array" if isinstance(value, list) else None
        branches = [resolve(branch, root) for branch in schema["anyOf"]]
        matching = [branch for branch in branches if branch.get("type") == kind or
                    (kind == "object" and "properties" in branch)]
        return unknown_keys(value, matching[0], root, location) if matching else []
    if isinstance(value, dict):
        properties = schema.get("properties")
        if properties is None:
            extra = schema.get("additionalProperties")
            return [problem for key, item in value.items() if isinstance(extra, dict)
                    for problem in unknown_keys(item, extra, root, (*location, key))]
        problems = [".".join(map(str, (*location, key))) for key in value if key not in properties]
        return problems + [problem for key, item in value.items() if key in properties
                           for problem in unknown_keys(item, properties[key], root, (*location, key))]
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        return [problem for index, item in enumerate(value)
                for problem in unknown_keys(item, schema["items"], root, (*location, index))]
    return []


def check_example(model: type[BaseModel], document: Any) -> list[str]:
    """Validate a possibly trimmed JSON document against a model.

    Args:
        model: The Pydantic model.
        document: The decoded JSON value, with trim markers.

    Returns:
        The problems found; empty when the document matches the model.
    """
    clean, cut = untrim(document)
    problems: list[str] = []
    try:
        model.model_validate(clean)
    except ValidationError as error:
        problems += [f"{'.'.join(map(str, item['loc']))}: {item['msg']}" for item in error.errors()
                     if not caused_by_cut(item, cut)]
    schema = model.model_json_schema(mode="serialization")
    problems += [f"{key}: not a field of {model.__name__}" for key in unknown_keys(clean, schema, schema)]
    return problems


def readme_blocks() -> list[JsonBlock]:
    """Find the README JSON blocks tagged with a schema marker.

    Returns:
        The tagged blocks, in README order.
    """
    text = README.read_text(encoding="utf-8")
    return [JsonBlock(match["model"], match["body"], text.count("\n", 0, match.start()) + 1, match["capture"])
            for match in BLOCK_PATTERN.finditer(text)]


def recorded_body(capture: str) -> Any:
    """Load the recorded document a README block names.

    Args:
        capture: ``request_example`` or the name of a ``*.response.json`` file of ``examples/responses``.

    Returns:
        The request example or the recorded response body.
    """
    if capture == "request_example":
        return json.loads(REQUEST_EXAMPLE.read_text(encoding="utf-8"))
    return json.loads((RESPONSES_DIR / f"{capture}.response.json").read_text(encoding="utf-8"))["body"]


def differences(shown: Any, real: Any, location: str = "$") -> list[str]:
    """Compare a possibly trimmed README value with the recorded one.

    Args:
        shown: The decoded README value, with trim markers.
        real: The recorded value.
        location: Path of the value, for the messages.

    Returns:
        One message per difference; empty when every shown value equals the recorded one.
    """
    if isinstance(shown, dict):
        if not isinstance(real, dict):
            return [f"{location}: object in the README, {type(real).__name__} recorded"]
        keys = {key for key in shown if not is_marker(key)}
        problems = [f"{location}.{key}: not in the recorded response" for key in sorted(keys - real.keys())]
        if len(keys) == len(shown):
            problems += [f"{location}.{key}: missing in the README" for key in sorted(real.keys() - keys)]
        return problems + [problem for key in sorted(keys & real.keys())
                           for problem in differences(shown[key], real[key], f"{location}.{key}")]
    if isinstance(shown, list):
        if not isinstance(real, list):
            return [f"{location}: array in the README, {type(real).__name__} recorded"]
        kept = [item for item in shown if not is_marker(item)]
        if len(kept) == len(shown):
            if len(kept) != len(real):
                return [f"{location}: {len(kept)} elements in the README, {len(real)} recorded"]
            return [problem for index, (item, other) in enumerate(zip(kept, real))
                    for problem in differences(item, other, f"{location}[{index}]")]
        position = 0
        for item in kept:
            while position < len(real) and differences(item, real[position]):
                position += 1
            if position == len(real):
                return [f"{location}: {json.dumps(item, ensure_ascii=False)[:80]} is not in the recorded array, in order"]
            position += 1
        return []
    if isinstance(shown, str) and isinstance(real, str) and shown.endswith("…") and shown != real:
        return [] if real.startswith(shown[:-1].rstrip()) else [f"{location}: {shown!r} does not start {real!r}"]
    if shown != real or isinstance(shown, bool) != isinstance(real, bool):
        return [f"{location}: {json.dumps(shown, ensure_ascii=False)} in the README, "
                f"{json.dumps(real, ensure_ascii=False)} recorded"]
    return []


def capture_files() -> list[Path]:
    """List the recorded responses that have a body model.

    Returns:
        The ``*.response.json`` and ``*.trimmed.json`` files of ``examples/responses``.
    """
    return sorted(path for path in RESPONSES_DIR.glob("*.json") if capture_model(path) is not None)


def capture_model(path: Path) -> type[BaseModel] | None:
    """Pick the body model of a recorded response.

    Args:
        path: A file of ``examples/responses``.

    Returns:
        The model of its body, or None for requests, maps and the DELETE.
    """
    name, _, kind = path.name.partition(".")
    if kind not in {"response.json", "trimmed.json"}:
        return None
    for family in ("recommendations", "alerts"):
        if name.startswith(f"{family}_"):
            return CAPTURE_MODELS[family]
    return CAPTURE_MODELS.get(name)


BLOCKS = readme_blocks()


@pytest.mark.parametrize("block", BLOCKS or [pytest.param(None, marks=pytest.mark.skip(
    reason="README has no <!-- schema: Model --> markers yet"))], ids=lambda block: (
    f"line{block.line}-{block.model}" if block else "no-markers"))
def test_readme_block_matches_schema(block: JsonBlock) -> None:
    """Every tagged README block names a model of the service and matches it."""
    model = getattr(schemas, block.model, None)
    assert isinstance(model, type) and issubclass(model, BaseModel), (
        f"README line {block.line}: {block.model} is not a Pydantic model of service/schemas.py")
    try:
        document = json.loads(block.body)
    except json.JSONDecodeError as error:
        pytest.fail(f"README line {block.line}: invalid JSON ({error})")
    problems = check_example(model, document)
    assert not problems, f"README line {block.line} ({block.model}):\n" + "\n".join(problems)


CAPTURED_BLOCKS = [block for block in BLOCKS if block.capture]


@pytest.mark.parametrize("block", CAPTURED_BLOCKS, ids=lambda block: f"line{block.line}-{block.capture}")
def test_readme_block_equals_recording(block: JsonBlock) -> None:
    """Every README block that names a recording shows exactly the recorded values."""
    problems = differences(json.loads(block.body), recorded_body(block.capture))
    assert not problems, f"README line {block.line} ({block.capture}):\n" + "\n".join(problems)


def test_readme_shows_real_recordings() -> None:
    """The README examples of every JSON endpoint are tied to a recording."""
    assert {block.capture for block in CAPTURED_BLOCKS} >= {
        "health", "model", "activities", "request_example", "forecast_create", "forecast_get_cells",
        "forecast_get_deleted", "point", "alerts", "recommendations_frost_protection_frost_site",
        "forecast_create_fast", "frost", "frost_risk_site"}


def test_differences() -> None:
    """Cut arrays, objects and strings pass; a changed value, an extra key or a missing key fails."""
    real = {"a": [1, 2, 3, 4], "b": "long text", "c": {"x": 1, "y": 2}}
    assert differences({"a": [1, "…", 4], "b": "long…", "c": {"x": 1, "…": "…"}}, real) == []
    assert differences({"a": [1, 2, 3, 5], "b": "long text", "c": {"x": 1, "y": 2}}, real)
    assert differences({"a": [4, 1, "…"], "b": "long text", "c": {"x": 1, "y": 2}}, real)
    assert differences({"a": [1, 2, 3, 4], "b": "long text", "c": {"x": 1}}, real)
    assert differences({"a": [1, 2, 3, 4], "b": "long text", "c": {"x": 1, "y": 2}, "d": 0}, real)
    assert differences({"flag": 1}, {"flag": True})


@pytest.mark.parametrize("path", capture_files(), ids=lambda path: path.name)
def test_recorded_response_matches_schema(path: Path) -> None:
    """Every recorded body, full or trimmed, matches the model of its endpoint."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    response = payload["response"] if path.name.endswith(".trimmed.json") else payload
    problems = check_example(capture_model(path), response["body"])
    assert not problems, f"{path.name}:\n" + "\n".join(problems)


def test_trim_convention() -> None:
    """Markers are removed, cut lengths and fields are tolerated and wrong values inside a cut still fail."""
    frame = {"rh": [[50.0, "… 13 valores"], "… 17 filas"], "t": [[283.0, "…"], "…"],
             "u": [[1.0, "…"], "…"], "v": [[1.0, "..."], "..."]}
    request = {"gfs": {"start_time": "2024-07-09T12:00:00Z", "frames": [frame, "… 49 frames"]}}
    assert check_example(schemas.ForecastRequest, request) == []
    frame["rh"][0][0] = 500.0
    assert check_example(schemas.ForecastRequest, request), "an out-of-range value inside a cut array must fail"
    assert check_example(schemas.HealthResponse, {"status": "ok", "…": "…"}) == []
    assert check_example(schemas.HealthResponse, {"status": "ok", "model_loaded": True, "database": "ok",
                                                  "stale": 1}) == ["stale: not a field of HealthResponse"]
