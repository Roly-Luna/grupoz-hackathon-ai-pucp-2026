"""Record real requests and responses of every endpoint of a running model API.

The script creates one forecast from ``examples/request_example.json`` (49 GFS frames around 2024-07-10), calls
every endpoint with working parameters, saves what it sent and what it received under ``examples/responses/`` and
deletes the forecast at the end (also when a call fails), so nothing is left in the database.

For every call ``<name>`` it writes:

* ``<name>.request.json``: method, URL, query parameters and body (the POST body points to the request file instead
  of copying its 356 KB).
* ``<name>.response.json``: status code, the relevant headers and the body exactly as returned (PNG maps are saved as
  ``<name>.png`` and the body field names that file). Files above 200 KB (the full 70 x 35 grid of the POST and of
  the plain GET) are written as compact JSON.
* ``<name>.trimmed.json``: the same request and response with every array longer than ``--keep`` elements cut to its
  first ``--keep`` elements followed by a marker string ``"… N en total"``, the trim convention of the README
  (see ``tests/test_readme_examples.py``).

Usage (from app_modelo/, with the container up):
    API_URL=http://localhost:8000 python examples/capture_responses.py
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

EXAMPLES_DIR = Path(__file__).resolve().parent
REQUEST_FILE = EXAMPLES_DIR / "request_example.json"
OUTPUT_DIR = EXAMPLES_DIR / "responses"
DEFAULT_API_URL = "http://localhost:8000"
TIMEOUT_S = 300.0
DEFAULT_KEEP = 2
TRIM_MARKER = "…"
MAP_VALID_TIME = "2024-07-10T12:00:00Z"
MAP_VARIABLES = ("rh", "t", "wind")
CELLS = "35:17,10:5"
SITE = {"lat": -9.53, "lon": -77.53}
FROST_SITE = {"lat": -9.86, "lon": -77.514}
LOWLAND_ALERTS = {"max_elevation_m": 4000.0}
KEPT_HEADERS = ("content-type", "content-length", "location", "cache-control", "etag")
COMPACT_ABOVE = 200_000


@dataclass(frozen=True)
class Call:
    """One HTTP call to record.

    Attributes:
        name: Base name of the files written for the call.
        method: HTTP method.
        path: Path relative to the API URL.
        params: Query parameters.
        body: JSON body, or None.
        body_file: Path of the body file relative to ``examples/``, recorded instead of a large body.
    """

    name: str
    method: str
    path: str
    params: dict[str, Any] = field(default_factory=dict)
    body: Any = None
    body_file: str | None = None


def parse_args() -> argparse.Namespace:
    """Read the command line.

    Returns:
        The parsed arguments (api_url, out, keep).
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--api-url", default=os.environ.get("API_URL", DEFAULT_API_URL),
                        help=f"Base URL of the API (default: $API_URL or {DEFAULT_API_URL})")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="Output directory (default: examples/responses)")
    parser.add_argument("--keep", type=int, default=DEFAULT_KEEP,
                        help=f"Elements kept per array in the trimmed files (default: {DEFAULT_KEEP})")
    return parser.parse_args()


def trim(value: Any, keep: int) -> Any:
    """Cut every array longer than ``keep`` elements, recursively, marking the cut.

    Args:
        value: A decoded JSON value.
        keep: Elements kept per array.

    Returns:
        A copy where each long array holds its first ``keep`` elements and the marker ``"… N en total"``.
    """
    if isinstance(value, dict):
        return {key: trim(item, keep) for key, item in value.items()}
    if isinstance(value, list):
        head = [trim(item, keep) for item in value[:keep]]
        return head + [f"{TRIM_MARKER} {len(value)} en total"] if len(value) > keep else head
    return value


def write_json(path: Path, payload: Any) -> None:
    """Write a JSON file with UTF-8 text: two-space indentation, or compact when it would exceed ``COMPACT_ABOVE``.

    Args:
        path: Destination file.
        payload: The value to write.
    """
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(text) > COMPACT_ABOVE:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text + "\n", encoding="utf-8")


class Recorder:
    """Send calls to the API and save each request and response."""

    def __init__(self, http: httpx.Client, out: Path, keep: int) -> None:
        """Prepare the recorder.

        Args:
            http: Client bound to the API URL.
            out: Output directory.
            keep: Elements kept per array in the trimmed files.
        """
        self.http = http
        self.out = out
        self.keep = keep

    def record(self, call: Call, expected_status: int) -> httpx.Response:
        """Send a call, save its files and check the status code.

        Args:
            call: The call to send.
            expected_status: Status code the call must answer.

        Returns:
            The HTTP response.

        Raises:
            RuntimeError: If the status code is not the expected one.
        """
        response = self.http.request(call.method, call.path, params=call.params or None, json=call.body)
        request = {"method": call.method, "url": str(response.request.url), "path": call.path,
                   "query": call.params}
        if call.body_file is not None:
            request["body_file"] = call.body_file
        elif call.body is not None:
            request["body"] = call.body
        content_type = response.headers.get("content-type", "")
        if content_type.startswith("image/png"):
            image = f"{call.name}.png"
            (self.out / image).write_bytes(response.content)
            body: Any = {"png_file": image, "bytes": len(response.content)}
        elif response.content:
            body = response.json()
        else:
            body = None
        headers = {name: response.headers[name] for name in KEPT_HEADERS if name in response.headers}
        result = {"status": response.status_code, "headers": headers, "body": body}
        write_json(self.out / f"{call.name}.request.json", request)
        write_json(self.out / f"{call.name}.response.json", result)
        trimmed_request = dict(request)
        if call.body_file is not None:
            trimmed_request["body"] = trim(json.loads((EXAMPLES_DIR / call.body_file).read_text()), self.keep)
        write_json(self.out / f"{call.name}.trimmed.json",
                   {"request": trim(trimmed_request, self.keep), "response": trim(result, self.keep)})
        print(f"{response.status_code} {call.method} {response.request.url} -> {call.name}")
        if response.status_code != expected_status:
            raise RuntimeError(f"{call.name}: expected {expected_status}, got {response.status_code}: "
                               f"{response.text[:500]}")
        return response


def product_calls(forecast_id: str, activities: list[str]) -> list[Call]:
    """List the GET calls on a stored forecast.

    Args:
        forecast_id: The forecast to read.
        activities: Every activity of ``GET /v1/activities``.

    Returns:
        The calls, all answering 200.
    """
    base = f"/v1/forecasts/{forecast_id}"
    calls = [Call("forecast_get", "GET", base),
             Call("forecast_get_cells", "GET", base, {"cells": CELLS})]
    calls += [Call(f"map_{variable}", "GET", f"{base}/maps/{variable}.png", {"valid_time": MAP_VALID_TIME})
              for variable in MAP_VARIABLES]
    calls += [Call("point", "GET", f"{base}/point", dict(SITE)),
              Call("alerts", "GET", f"{base}/alerts"),
              Call("alerts_below_4000m", "GET", f"{base}/alerts", dict(LOWLAND_ALERTS))]
    calls += [Call(f"recommendations_{activity}", "GET", f"{base}/recommendations", {"activity": activity, **SITE})
              for activity in activities]
    calls.append(Call("recommendations_frost_protection_frost_site", "GET", f"{base}/recommendations",
                      {"activity": "frost_protection", **FROST_SITE}))
    return calls


def main() -> None:
    """Record every endpoint, then delete the forecast."""
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    body = json.loads(REQUEST_FILE.read_text())
    with httpx.Client(base_url=args.api_url.rstrip("/"), timeout=TIMEOUT_S) as http:
        recorder = Recorder(http, args.out, args.keep)
        recorder.record(Call("health", "GET", "/health"), 200)
        recorder.record(Call("model", "GET", "/v1/model"), 200)
        catalogue = recorder.record(Call("activities", "GET", "/v1/activities"), 200).json()
        created = recorder.record(Call("forecast_create", "POST", "/v1/forecasts", body=body,
                                       body_file=REQUEST_FILE.name), 201).json()
        forecast_id = created["forecast_id"]
        try:
            for call in product_calls(forecast_id, [item["id"] for item in catalogue["activities"]]):
                recorder.record(call, 200)
        finally:
            recorder.record(Call("forecast_delete", "DELETE", f"/v1/forecasts/{forecast_id}"), 204)
        recorder.record(Call("forecast_get_deleted", "GET", f"/v1/forecasts/{forecast_id}"), 404)


if __name__ == "__main__":
    main()
