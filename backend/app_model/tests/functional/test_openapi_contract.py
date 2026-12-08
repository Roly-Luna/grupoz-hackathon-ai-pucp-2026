"""Contract tests: every value that Swagger offers works against the running model API.

The tests read the live ``/openapi.json`` and create one forecast from ``examples/request_example.json`` (49 GFS frames
around 2024-07-10). Then:

* for every query or path parameter of the GET operations on a forecast, each value the document declares as default,
  minimum, maximum, enum member, schema example or named example must answer 2xx, and a value just beyond each
  declared minimum or maximum must answer 422;
* for every field of the POST body but ``gfs`` (the GFS payload, covered by the example file and the named body
  examples), each default, example, enum member and limit (minimum/maximum, minItems/maxItems, minLength/maxLength,
  also of the fields of array items) must answer 201, and a value just beyond each limit must answer 422;
* every named example of the POST body must answer 201.

Every forecast created is deleted, also when a test fails; the ids still alive at the end are reported.

Run from the repository root:
    API_URL=http://localhost:8000 python -m pytest backend/app_model/tests/functional/test_openapi_contract.py -q
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
REQUEST_FILE = Path(__file__).resolve().parents[2] / "examples" / "request_example.json"
FORECASTS_PATH = "/v1/forecasts"
FORECAST_PARAMETER = "forecast_id"
PAYLOAD_FIELD = "gfs"
FLOAT_STEP = 1e-4
INTEGER_STEP = 1
HTTP_OK_RANGE = range(200, 300)
HTTP_CREATED = 201
HTTP_NO_CONTENT = 204
HTTP_NOT_FOUND = 404
HTTP_UNPROCESSABLE = 422
TIMEOUT_S = 300.0
RESTART_WAIT_S = 300.0
RESTART_POLL_S = 5.0
BODY_PREVIEW = 200
NUMERIC_LIMITS = ("minimum", "maximum")
SIZE_LIMITS = {"array": ("minItems", "maxItems"), "string": ("minLength", "maxLength")}
FILL_CHARACTER = "x"


@dataclass(frozen=True)
class Operation:
    """A GET operation on a stored forecast, as declared by the OpenAPI document.

    Attributes:
        path: Path template, e.g. ``/v1/forecasts/{forecast_id}/point``.
        parameters: Its query and path parameters, ``forecast_id`` excluded, with their schemas resolved.
    """

    path: str
    parameters: list[dict[str, Any]]


@dataclass(frozen=True)
class Probe:
    """One GET call made by a contract test.

    Attributes:
        label: What is being checked, e.g. ``GET /v1/forecasts/{forecast_id}/point lat minimum = -10.2776``.
        url: Path with its path parameters filled in.
        params: Query parameters.
    """

    label: str
    url: str
    params: dict[str, Any]


@dataclass
class Api:
    """HTTP access to the API under test that survives a container restart and remembers what it created.

    Attributes:
        http: The underlying client.
        created: Ids of the forecasts created and not yet deleted.
    """

    http: httpx.Client
    created: set[str] = field(default_factory=set)

    def call(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """Send a request, waiting for the API to come back when the connection drops (e.g. during a rebuild).

        Args:
            method: HTTP method.
            url: Path of the request.
            **kwargs: Extra arguments for ``httpx.Client.request`` (``params``, ``json``).

        Returns:
            The response.

        Raises:
            httpx.TransportError: When the API stays unreachable for ``RESTART_WAIT_S`` seconds.
        """
        deadline = time.monotonic() + RESTART_WAIT_S
        while True:
            try:
                return self.http.request(method, url, **kwargs)
            except httpx.TransportError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(RESTART_POLL_S)

    def create(self, body: dict[str, Any]) -> httpx.Response:
        """POST a forecast request and remember the id of the forecast it creates.

        Args:
            body: The request body.

        Returns:
            The response.
        """
        response = self.call("POST", FORECASTS_PATH, json=body)
        if response.status_code in HTTP_OK_RANGE:
            self.created.add(str(response.json()[FORECAST_PARAMETER]))
        return response

    def delete(self, identifier: str) -> bool:
        """Delete a forecast and check that it is gone.

        Args:
            identifier: Id of the forecast.

        Returns:
            True when the delete answered 204 and a later GET answers 404.
        """
        deleted = self.call("DELETE", f"{FORECASTS_PATH}/{identifier}").status_code == HTTP_NO_CONTENT
        gone = self.call("GET", f"{FORECASTS_PATH}/{identifier}").status_code == HTTP_NOT_FOUND
        if gone:
            self.created.discard(identifier)
        return deleted and gone

    def create_and_delete(self, body: dict[str, Any]) -> httpx.Response:
        """POST a forecast request and delete whatever it creates right away.

        Args:
            body: The request body.

        Returns:
            The response of the POST.
        """
        response = self.create(body)
        if response.status_code in HTTP_OK_RANGE:
            self.delete(str(response.json()[FORECAST_PARAMETER]))
        return response


@pytest.fixture(scope="module")
def api() -> Iterator[Api]:
    """Provide the API under test, skipping the module when it is not reachable or not ready.

    Every forecast still remembered at the end is deleted; any that cannot be deleted fails the teardown with its id.

    Yields:
        The API access.
    """
    with httpx.Client(base_url=API_URL, timeout=TIMEOUT_S) as http:
        try:
            health = http.get("/health").json()
        except httpx.HTTPError as error:
            pytest.skip(f"API not reachable at {API_URL}: {error}")
        if not (health["model_loaded"] and health["database"] == "ok"):
            pytest.skip(f"API at {API_URL} is not ready: {health}")
        access = Api(http=http)
        yield access
        for identifier in sorted(access.created):
            access.delete(identifier)
        assert access.created == set(), f"forecasts left in the database: {sorted(access.created)}"


@pytest.fixture(scope="module")
def openapi(api: Api) -> dict[str, Any]:
    """Read the OpenAPI document served by the API.

    Args:
        api: The API access.

    Returns:
        The document.
    """
    return api.call("GET", "/openapi.json").json()


@pytest.fixture(scope="module")
def example_body() -> dict[str, Any]:
    """Read ``examples/request_example.json``.

    Returns:
        The request body.
    """
    return json.loads(REQUEST_FILE.read_text())


@pytest.fixture(scope="module")
def forecast_id(api: Api, example_body: dict[str, Any]) -> Iterator[str]:
    """Create the forecast of ``examples/request_example.json`` and delete it at the end.

    Args:
        api: The API access.
        example_body: The request body.

    Yields:
        The id of the forecast.
    """
    created = api.create(example_body)
    assert created.status_code == HTTP_CREATED, created.text[:BODY_PREVIEW]
    identifier = str(created.json()[FORECAST_PARAMETER])
    yield identifier
    assert api.delete(identifier), f"forecast {identifier} was not deleted"


def resolve(schema: dict[str, Any], document: dict[str, Any]) -> dict[str, Any]:
    """Follow ``$ref`` links and drop the ``null`` branch of an optional value.

    Args:
        schema: A schema.
        document: The OpenAPI document (for ``#/components/...`` references).

    Returns:
        The schema of the non-null value, its own keys (description, default, examples) kept.
    """
    branches = [branch for branch in schema.get("anyOf", [schema]) if branch.get("type") != "null"]
    resolved = {key: value for key, value in schema.items() if key != "anyOf"} | branches[0]
    if "$ref" in resolved:
        target: Any = document
        for part in resolved.pop("$ref").removeprefix("#/").split("/"):
            target = target[part]
        resolved = resolve(target, document) | resolved
    return resolved


def forecast_operations(document: dict[str, Any]) -> list[Operation]:
    """List the GET operations whose path holds a forecast id.

    Args:
        document: The OpenAPI document.

    Returns:
        One entry per operation, with its parameters resolved.
    """
    operations = []
    for path, item in document["paths"].items():
        if "{" + FORECAST_PARAMETER + "}" not in path or "get" not in item:
            continue
        parameters = [parameter | {"schema": resolve(parameter["schema"], document)}
                      for parameter in item["get"].get("parameters", []) if parameter["name"] != FORECAST_PARAMETER]
        operations.append(Operation(path=path, parameters=parameters))
    return operations


def step_of(schema: dict[str, Any]) -> float:
    """The smallest move beyond a numeric limit of a schema.

    Args:
        schema: A numeric schema.

    Returns:
        1 for integers, ``FLOAT_STEP`` otherwise.
    """
    return INTEGER_STEP if schema.get("type") == "integer" else FLOAT_STEP


def limit(schema: dict[str, Any], key: str, offset: float = 0) -> float:
    """A numeric limit of a schema, moved by an offset and typed like the values of the schema.

    Args:
        schema: A numeric schema.
        key: The limit, e.g. ``minimum``.
        offset: Amount added to the limit.

    Returns:
        The value, an ``int`` for integer schemas (the document writes their limits as floats, e.g. ``69.0``).
    """
    value = schema[key] + offset
    return int(value) if schema.get("type") == "integer" else value


def unique(values: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Drop repeated values, keeping the first label of each.

    Args:
        values: ``(label, value)`` pairs.

    Returns:
        The pairs whose value was not seen before.
    """
    seen: dict[str, tuple[str, Any]] = {}
    for label, value in values:
        seen.setdefault(json.dumps(value, sort_keys=True), (label, value))
    return list(seen.values())


def declared_values(schema: dict[str, Any], named: dict[str, Any] | None = None) -> list[tuple[str, Any]]:
    """Every value a schema offers: default, numeric limits, enum members, schema examples and named examples.

    Args:
        schema: A resolved schema.
        named: Named OpenAPI examples of the parameter, if any.

    Returns:
        ``(label, value)`` pairs, duplicates removed.
    """
    values = [(key, schema[key]) for key in ("default",) if key in schema]
    values += [(key, limit(schema, key)) for key in NUMERIC_LIMITS if key in schema]
    values += [("enum", value) for value in schema.get("enum", [])]
    values += [("schema example", value) for value in schema.get("examples", [])]
    values += [(f"example {name}", example["value"]) for name, example in (named or {}).items()]
    return unique(values)


def outside_values(schema: dict[str, Any]) -> list[tuple[str, Any]]:
    """Values just beyond each numeric limit of a schema.

    Args:
        schema: A resolved schema.

    Returns:
        ``(label, value)`` pairs; empty for schemas without numeric limits.
    """
    values = []
    if "minimum" in schema:
        values.append(("below minimum", limit(schema, "minimum", -step_of(schema))))
    if "maximum" in schema:
        values.append(("above maximum", limit(schema, "maximum", step_of(schema))))
    values += [(f"at {key}", limit(schema, key)) for key in ("exclusiveMinimum", "exclusiveMaximum") if key in schema]
    return values


def baseline(parameter: dict[str, Any]) -> Any:
    """The value Swagger's "Try it out" starts from: first named example, schema example, default or enum member.

    Args:
        parameter: A resolved parameter.

    Returns:
        The value, or None when the parameter has none (it is then left out).
    """
    schema = parameter["schema"]
    if parameter.get("examples"):
        return next(iter(parameter["examples"].values()))["value"]
    if schema.get("examples"):
        return schema["examples"][0]
    if "default" in schema:
        return schema["default"]
    return schema["enum"][0] if schema.get("enum") else None


def probe(operation: Operation, forecast: str, name: str, label: str, value: Any) -> Probe:
    """Build the call that sets one parameter and leaves the others at their baseline.

    Args:
        operation: The operation.
        forecast: Id of the stored forecast.
        name: The parameter under test.
        label: Origin of the value.
        value: The value under test.

    Returns:
        The call to make.
    """
    values = {parameter["name"]: baseline(parameter) for parameter in operation.parameters} | {name: value}
    url = operation.path.replace("{" + FORECAST_PARAMETER + "}", forecast)
    params = {}
    for parameter in operation.parameters:
        key = parameter["name"]
        if parameter["in"] == "path":
            url = url.replace("{" + key + "}", str(values[key]))
        elif values[key] is not None:
            params[key] = values[key]
    return Probe(label=f"GET {operation.path} {name} {label} = {value!r}", url=url, params=params)


def parameter_probes(document: dict[str, Any], forecast: str, accepted: bool) -> list[Probe]:
    """Build the calls for every parameter of every GET operation on a forecast.

    Args:
        document: The OpenAPI document.
        forecast: Id of the stored forecast.
        accepted: True for the declared values, False for the values beyond the limits.

    Returns:
        The calls.
    """
    return [probe(operation, forecast, parameter["name"], label, value)
            for operation in forecast_operations(document) for parameter in operation.parameters
            for label, value in (declared_values(parameter["schema"], parameter.get("examples")) if accepted
                                 else outside_values(parameter["schema"]))]


def parameter_failures(api: Api, probes: list[Probe], accepted: bool) -> list[str]:
    """Run GET calls and describe those whose status does not match the expectation.

    Args:
        api: The API access.
        probes: The calls.
        accepted: True to expect 2xx, False to expect 422.

    Returns:
        One line per unexpected status, with the start of the body.
    """
    lines = []
    for item in probes:
        response = api.call("GET", item.url, params=item.params)
        ok = response.status_code in HTTP_OK_RANGE if accepted else response.status_code == HTTP_UNPROCESSABLE
        if not ok:
            lines.append(f"{item.label}: {response.status_code} {response.text[:BODY_PREVIEW]}")
    return lines


def sized(schema: dict[str, Any], size: int, seed: Any) -> Any:
    """A value of a given length for an array or string schema.

    Args:
        schema: A resolved array or string schema.
        size: Number of items or characters.
        seed: The first example of the field (its first item is repeated to build arrays).

    Returns:
        A list of ``size`` copies of the seed's first item, or a string of ``size`` characters.
    """
    if schema["type"] == "array":
        return [seed[0]] * size
    return FILL_CHARACTER * size


def body_field_values(schema: dict[str, Any], document: dict[str, Any], accepted: bool) -> list[tuple[str, Any]]:
    """Values of one POST body field: the declared ones, or those just beyond its limits.

    Covers the field's own default, examples, enum members and limits (numeric, item count, length), and the numeric
    limits of the fields of its array items, each set on the field's first example item.

    Args:
        schema: The resolved schema of the field.
        document: The OpenAPI document.
        accepted: True for the declared values, False for the values beyond the limits.

    Returns:
        ``(label, value)`` pairs, duplicates removed.
    """
    seed = schema.get("examples", [None])[0]
    values = declared_values(schema) if accepted else outside_values(schema)
    low, high = SIZE_LIMITS.get(schema.get("type"), (None, None))
    if seed is not None and low in schema:
        size = schema[low] if accepted else schema[low] - 1
        values += [(f"{low}" if accepted else f"below {low}", sized(schema, size, seed))] if size >= 0 else []
    if seed is not None and high in schema:
        size = schema[high] if accepted else schema[high] + 1
        values.append((f"{high}" if accepted else f"above {high}", sized(schema, size, seed)))
    items = resolve(schema.get("items", {}), document)
    if seed is not None and schema.get("type") == "array" and isinstance(seed[0], dict):
        for name, item_schema in items.get("properties", {}).items():
            item_values = ([(key, limit(item_schema, key)) for key in NUMERIC_LIMITS if key in item_schema] if accepted
                           else outside_values(item_schema))
            values += [(f"items.{name} {label}", [seed[0] | {name: value}]) for label, value in item_values]
    return unique(values)


def body_probes(document: dict[str, Any], accepted: bool) -> list[tuple[str, str, Any]]:
    """Build the POST variations for every field of the request body except the GFS payload.

    Args:
        document: The OpenAPI document.
        accepted: True for the declared values, False for the values beyond the limits.

    Returns:
        ``(field, label, value)`` triples, each meant to replace one field of ``examples/request_example.json``.
    """
    content = document["paths"][FORECASTS_PATH]["post"]["requestBody"]["content"]["application/json"]
    body = resolve(content["schema"], document)
    return [(name, label, value) for name, field_schema in body["properties"].items() if name != PAYLOAD_FIELD
            for label, value in body_field_values(resolve(field_schema, document), document, accepted)]


def test_every_parameter_has_a_usable_starting_value(openapi: dict[str, Any]) -> None:
    """Every required parameter but the forecast id offers Swagger a value to start from.

    Args:
        openapi: The OpenAPI document.
    """
    missing = [f"{operation.path} {parameter['name']}" for operation in forecast_operations(openapi)
               for parameter in operation.parameters if parameter.get("required") and baseline(parameter) is None]
    assert missing == []


def test_forecast_id_is_documented(openapi: dict[str, Any]) -> None:
    """Every forecast id parameter says where the id comes from and that it is a UUID.

    Args:
        openapi: The OpenAPI document.
    """
    ids = [parameter for item in openapi["paths"].values() for operation in item.values()
           for parameter in operation.get("parameters", []) if parameter["name"] == FORECAST_PARAMETER]
    assert ids and all(parameter["schema"]["format"] == "uuid" for parameter in ids)
    assert all(f"POST {FORECASTS_PATH}" in parameter["description"] for parameter in ids)


def test_declared_parameter_values_are_accepted(api: Api, openapi: dict[str, Any], forecast_id: str) -> None:
    """Each default, minimum, maximum, enum member and example of every GET parameter answers 2xx.

    Args:
        api: The API access.
        openapi: The OpenAPI document.
        forecast_id: Id of the forecast of the example request.
    """
    probes = parameter_probes(openapi, forecast_id, accepted=True)
    assert probes
    assert parameter_failures(api, probes, accepted=True) == []


def test_parameter_values_beyond_limits_are_rejected(api: Api, openapi: dict[str, Any], forecast_id: str) -> None:
    """A value just below each declared minimum or above each declared maximum of a GET parameter answers 422.

    Args:
        api: The API access.
        openapi: The OpenAPI document.
        forecast_id: Id of the forecast of the example request.
    """
    probes = parameter_probes(openapi, forecast_id, accepted=False)
    assert probes
    assert parameter_failures(api, probes, accepted=False) == []


def test_declared_body_values_are_accepted(api: Api, openapi: dict[str, Any], example_body: dict[str, Any]) -> None:
    """Each default, example and limit of every POST body field (the GFS payload aside) creates a forecast.

    Args:
        api: The API access.
        openapi: The OpenAPI document.
        example_body: The body of ``examples/request_example.json``.
    """
    probes = body_probes(openapi, accepted=True)
    assert probes
    lines = []
    for name, label, value in probes:
        response = api.create_and_delete(example_body | {name: value})
        if response.status_code != HTTP_CREATED:
            lines.append(f"POST {name} {label}: {response.status_code} {response.text[:BODY_PREVIEW]}")
    assert lines == []


def test_body_values_beyond_limits_are_rejected(api: Api, openapi: dict[str, Any],
                                                example_body: dict[str, Any]) -> None:
    """A value just beyond each limit of every POST body field (the GFS payload aside) answers 422.

    Args:
        api: The API access.
        openapi: The OpenAPI document.
        example_body: The body of ``examples/request_example.json``.
    """
    probes = body_probes(openapi, accepted=False)
    assert probes
    lines = []
    for name, label, value in probes:
        response = api.create_and_delete(example_body | {name: value})
        if response.status_code != HTTP_UNPROCESSABLE:
            lines.append(f"POST {name} {label}: {response.status_code} {response.text[:BODY_PREVIEW]}")
    assert lines == []


def test_request_body_examples_are_accepted(api: Api, openapi: dict[str, Any]) -> None:
    """Every named example of the POST body creates a forecast (201), which is then deleted.

    Args:
        api: The API access.
        openapi: The OpenAPI document.
    """
    examples = openapi["paths"][FORECASTS_PATH]["post"]["requestBody"]["content"]["application/json"]["examples"]
    assert examples
    lines = []
    for name, example in examples.items():
        response = api.create_and_delete(example["value"])
        if response.status_code != HTTP_CREATED:
            lines.append(f"{name}: {response.status_code} {response.text[:BODY_PREVIEW]}")
    assert lines == []
