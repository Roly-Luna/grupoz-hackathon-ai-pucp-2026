"""Named places of the model domain (Cordillera Blanca and Callejón de Huaylas), from places.json."""

import json
import math
import unicodedata
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from typing import Any

PLACES_PATH = Path(__file__).resolve().parent / "places.json"
MIN_SCORE = 0.6
# Where a coordinate lies seen from a place, by 45° sectors starting at north.
DIRECTIONS = ("al norte", "al noreste", "al este", "al sureste", "al sur", "al suroeste", "al oeste", "al noroeste")


@lru_cache
def load_places() -> list[dict[str, Any]]:
    """Loads the bundled places list.

    Returns:
        One dict per place: name, aliases, lat, lon, pixel and elevation_m.
    """
    return json.loads(PLACES_PATH.read_text(encoding="utf-8"))["places"]


def _normalise(text: str) -> str:
    """Lower-cases, strips accents and punctuation."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join("".join(char if char.isalnum() else " " for char in plain).split())


def _score(query: str, candidate: str) -> float:
    """Similarity in [0, 1] between a normalised query and a place name or alias."""
    candidate = _normalise(candidate)
    if query == candidate:
        return 1.0
    if query in candidate.split() or candidate.startswith(query) or query.startswith(candidate):
        return 0.95
    if query in candidate or candidate in query:
        return 0.9
    words = [SequenceMatcher(None, query, word).ratio() for word in candidate.split()]
    return max([SequenceMatcher(None, query, candidate).ratio(), *words])


def _public(place: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": place["name"],
        "lat": place["lat"],
        "lon": place["lon"],
        "pixel_elevation_m": place["elevation_m"],
    }


def find_place(name: str) -> dict[str, Any]:
    """Finds the coordinates of a named place inside the model domain (Cordillera Blanca, Peru).

    Use it to turn a place the user mentions (e.g. "Huaraz", "Carhuaz", "Laguna 69", "Pastoruri")
    into lat/lon before calling a point tool. Matching ignores case and accents and tolerates typos.

    Args:
        name: Place name as the user wrote it.

    Returns:
        The best match with lat, lon and the mean elevation of its 3 km pixel, plus other close
        matches; or an error listing the known places.
    """
    query = _normalise(name or "")
    places = load_places()
    if not query:
        return {"error": "Falta el nombre del lugar.", "known_places": [place["name"] for place in places]}
    scored = sorted(
        ((max(_score(query, alias) for alias in [place["name"], *place["aliases"]]), place) for place in places),
        key=lambda item: item[0],
        reverse=True,
    )
    best_score, best = scored[0]
    if best_score < MIN_SCORE:
        return {
            "error": (
                f"No conozco el lugar '{name}'. Pide al usuario uno de los lugares conocidos o sus coordenadas "
                "(lat entre -10.2776 y -8.3897, lon entre -78.0466 y -77.09)."
            ),
            "known_places": [place["name"] for place in places],
        }
    result = {"match": _public(best), "note": "Coordenadas aproximadas; la altura es el promedio del píxel de 3 km."}
    others = [place["name"] for score, place in scored[1:4] if score >= MIN_SCORE and score > best_score - 0.1]
    if others:
        result["other_matches"] = others
    return result


def nearest_place(lat: float, lon: float) -> dict[str, Any]:
    """Names the closest known place to a coordinate.

    Args:
        lat: Latitude in degrees.
        lon: Longitude in degrees.

    Returns:
        ``{"name", "distance_km", "direction"}`` of the closest place in places.json; ``direction`` is where the
        coordinate lies seen from the place, in Spanish ("al suroeste").
    """

    def offsets_km(place: dict[str, Any]) -> tuple[float, float]:
        north = 6371.0 * math.radians(lat - place["lat"])
        east = 6371.0 * math.radians(lon - place["lon"]) * math.cos(math.radians(lat))
        return north, east

    place = min(load_places(), key=lambda candidate: math.hypot(*offsets_km(candidate)))
    north, east = offsets_km(place)
    bearing = math.degrees(math.atan2(east, north)) % 360
    return {
        "name": place["name"],
        "distance_km": round(math.hypot(north, east), 1),
        "direction": DIRECTIONS[round(bearing / 45) % 8],
    }
