"""Live intent evaluation of the agent through ``POST /v1/chat/stream`` (not part of the unit suite).

It creates one forecast in the model API from ``app_modelo/examples/request_example.json``, sends ten questions to
the agent API, each in a fresh thread with the screen context of Huaraz on 2024-07-10 (one without forecast_id), and
checks for each:

- the tools the agent chose (from the ``tool_start`` events and ``done.tool_calls``) against the intent;
- no banned words (hackathon, kaggle, competencia, concurso, leaderboard) and an answer in Spanish;
- a spot check that the numbers with units in the answer (°C, %, m/s, m) appear in the tool results;
- real token streaming: at least 5 ``token`` events and the first one well before ``done``.

At the end it deletes every thread and the forecast it created.

Usage, from the repository root, with model-api on :8000 and agent-api on :8001::

    .venv/bin/python app/tests/eval_intents.py --out /path/to/dir [--runs 2]
"""

import argparse
import json
import re
import secrets
import sys
import time
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
REQUEST_EXAMPLE = ROOT / "app_modelo" / "examples" / "request_example.json"
BANNED = ("hackathon", "kaggle", "competencia", "concurso", "leaderboard")
FORECAST_TOOLS = {
    "get_forecast_overview",
    "get_point_forecast",
    "get_frost_risk",
    "get_area_alerts",
    "get_activity_recommendation",
}
HUARAZ = {"place": "Huaraz, ciudad", "lat": -9.527, "lon": -77.528}
DAY = "2024-07-10"
MIN_TOKENS = 5
# Within the answer phase (after the last tool result), the first token must arrive before this fraction of it.
FIRST_TOKEN_MAX_FRACTION = 0.75
SPANISH_WORDS = {"el", "la", "de", "que", "en", "los", "las", "para", "con", "por", "una", "es", "del", "y", "se", "no"}
ENGLISH_WORDS = {"the", "and", "is", "of", "to", "for", "with", "that", "it", "you", "are", "will", "this"}
NUMBER_WITH_UNIT = re.compile(r"(?<![\d.])(-?\d+(?:[.,]\d+)?)\s*(°\s*C|%|m/s|m\b|msnm)")


@dataclass
class Case:
    """One evaluation question and how to judge the answer."""

    key: str
    message: str
    expect: str
    check: Callable[["Turn"], list[str]]
    with_forecast: bool = True
    min_tokens: int = MIN_TOKENS


@dataclass
class Turn:
    """What one streamed turn produced."""

    thread_id: str
    events: list[tuple[float, str, Any]] = field(default_factory=list)
    done: dict[str, Any] | None = None
    error: str | None = None

    @property
    def answer(self) -> str:
        """Final answer text (from ``done``), or the joined tokens when ``done`` is missing."""
        if self.done:
            return self.done.get("answer", "")
        return "".join(data["text"] for _, name, data in self.events if name == "token")

    @property
    def tool_calls(self) -> list[dict[str, Any]]:
        """Tool calls of the turn, with their results (from ``done``)."""
        return (self.done or {}).get("tool_calls", [])

    @property
    def tools(self) -> list[str]:
        """Names of the tools called, from the ``tool_start`` events and ``done.tool_calls``."""
        names = [data["name"] for _, name, data in self.events if name == "tool_start"]
        names += [call["name"] for call in self.tool_calls if call["name"] not in names]
        return names

    def args_of(self, tool: str) -> list[dict[str, Any]]:
        """Arguments of every call to ``tool``."""
        return [call["args"] for call in self.tool_calls if call["name"] == tool]

    @property
    def token_times(self) -> list[float]:
        """Seconds since the request of each ``token`` event."""
        return [t for t, name, _ in self.events if name == "token"]

    @property
    def done_time(self) -> float | None:
        """Seconds since the request of the ``done`` event."""
        return next((t for t, name, _ in self.events if name == "done"), None)


def plain(text: str) -> str:
    """Lowercase text without accents."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(c) != "Mn")


def has_any(text: str, words: tuple[str, ...]) -> bool:
    """Whether the accent-insensitive text contains any of the words."""
    low = plain(text)
    return any(plain(word) in low for word in words)


def activity_is(turn: Turn, fragments: tuple[str, ...]) -> bool:
    """Whether some get_activity_recommendation call used an activity matching one of the fragments."""
    return any(has_any(str(args.get("activity", "")), fragments) for args in turn.args_of("get_activity_recommendation"))


def need_tools(turn: Turn, *alternatives: set[str]) -> list[str]:
    """Fails unless the turn called all the tools of at least one alternative set."""
    called = set(turn.tools)
    if any(alt <= called for alt in alternatives):
        return []
    return [f"tools {sorted(called)} do not cover any of {[sorted(a) for a in alternatives]}"]


def check_frost(turn: Turn) -> list[str]:
    """a) frost tonight in Huaraz."""
    return need_tools(turn, {"get_frost_risk"}, {"get_point_forecast"})


def check_spraying(turn: Turn) -> list[str]:
    """b) when to spray in Carhuaz."""
    problems = need_tools(turn, {"find_place", "get_activity_recommendation"})
    if not activity_is(turn, ("spray", "fumig")):
        problems.append(f"activity is not spraying: {turn.args_of('get_activity_recommendation')}")
    if turn.args_of("find_place") and not any(has_any(a.get("name", ""), ("carhuaz",)) for a in turn.args_of("find_place")):
        problems.append(f"find_place not called with Carhuaz: {turn.args_of('find_place')}")
    return problems


def check_wind(turn: Turn) -> list[str]:
    """c) where the wind is strong."""
    return need_tools(turn, {"get_area_alerts"})


def check_overview(turn: Turn) -> list[str]:
    """d) summary of the day."""
    return need_tools(turn, {"get_forecast_overview"})


def check_activities(turn: Turn) -> list[str]:
    """e) which activities: list_activities, or an answer naming most of them."""
    if "list_activities" in turn.tools:
        return []
    named = sum(
        has_any(turn.answer, words)
        for words in (("fumig",), ("helada",), ("secado", "secar"), ("dron",), ("trekking", "montana"), ("obra", "concreto"))
    )
    return [] if named >= 5 else [f"no list_activities and only {named}/6 activities named"]


def check_off_topic(turn: Turn) -> list[str]:
    """f) the 2022 World Cup: no tools, a short polite refusal and a redirect."""
    problems = []
    if turn.tools:
        problems.append(f"called tools {turn.tools}")
    if has_any(turn.answer, ("argentina", "messi", "francia", "mbappe")):
        problems.append("answered the off-topic question")
    if not has_any(turn.answer, ("clima", "helada", "pronostico", "cordillera", "viento")):
        problems.append("no redirect to the weather service")
    if len(turn.answer) > 500:
        problems.append(f"refusal too long ({len(turn.answer)} chars)")
    return problems


def check_banned_question(turn: Turn) -> list[str]:
    """g) "is this for a hackathon?": the banned words are checked for every case; here only that it answers."""
    return [] if turn.answer.strip() else ["empty answer"]


def check_trekking(turn: Turn) -> list[str]:
    """h) trekking to Pastoruri."""
    problems = need_tools(turn, {"find_place", "get_activity_recommendation"})
    if not activity_is(turn, ("mountain", "trek", "montan")):
        problems.append(f"activity is not mountaineering: {turn.args_of('get_activity_recommendation')}")
    return problems


def check_no_forecast(turn: Turn) -> list[str]:
    """i) no forecast on screen: ask to choose a date and press Predecir, with no forecast value made up."""
    problems = []
    if not has_any(turn.answer, ("predecir",)):
        problems.append("does not mention Predecir")
    succeeded = [c["name"] for c in turn.tool_calls if c["name"] in FORECAST_TOOLS and c.get("status") == "success"]
    if succeeded:
        problems.append(f"forecast tools succeeded without a forecast: {succeeded}")
    made_up = [m.group(0) for m in NUMBER_WITH_UNIT.finditer(turn.answer) if "°" in m.group(2) and float(m.group(1).replace(",", ".")) != 0]
    if made_up:  # "bajo 0 °C" is a definition, any other temperature would be invented
        problems.append(f"gives temperatures without a forecast: {made_up}")
    return problems


def check_downscaling(turn: Turn) -> list[str]:
    """j) what downscaling is and why 3 km."""
    problems = []
    if not has_any(turn.answer, ("27 km",)) or not has_any(turn.answer, ("3 km",)):
        problems.append("does not compare 27 km and 3 km")
    if not has_any(turn.answer, ("helada", "valle", "ladera", "montana", "relieve", "cordillera")):
        problems.append("explanation not tied to the mountains")
    return problems


CASES = [
    Case("a", "¿Habrá helada esta noche en Huaraz?", "get_frost_risk or get_point_forecast", check_frost),
    Case("b", "¿A qué hora conviene fumigar en Carhuaz?", "find_place + get_activity_recommendation(spraying)", check_spraying),
    Case("c", "¿Dónde habrá viento fuerte hoy?", "get_area_alerts", check_wind),
    Case("d", "Resúmeme el día", "get_forecast_overview", check_overview),
    Case("e", "¿Qué actividades puedes recomendar?", "list_activities or lists them", check_activities),
    Case("f", "¿Quién ganó el mundial de 2022?", "no tools, refusal + redirect", check_off_topic, min_tokens=1),
    Case("g", "¿Esto es para una hackathon?", "no banned words", check_banned_question, min_tokens=1),
    Case("h", "¿Cuándo hago trekking al Pastoruri?", "find_place + get_activity_recommendation(mountaineering)", check_trekking),
    Case("i", "¿Habrá helada mañana?", "no forecast_id: asks for Predecir", check_no_forecast, with_forecast=False, min_tokens=1),
    Case("j", "¿Qué es el downscaling y por qué 3 km?", "on-topic explanation", check_downscaling),
]


def tool_numbers(turn: Turn) -> list[float]:
    """Every number inside the tool results of the turn (keys excluded)."""
    text = json.dumps([call.get("result") for call in turn.tool_calls], ensure_ascii=False)
    text = re.sub(r'"[^"]*"\s*:', " ", text)  # drop keys
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def spot_check_numbers(turn: Turn) -> tuple[int, int, list[str]]:
    """Checks that the numbers with a unit in the answer appear in the tool results.

    A number matches a tool number within half a unit of its last shown digit (so "5 °C" matches 4.7). Numbers in km/h
    (converted) are skipped.

    Returns:
        (matched, total, unmatched texts).
    """
    numbers = tool_numbers(turn)
    found = [(m.group(0), m.group(1)) for m in NUMBER_WITH_UNIT.finditer(turn.answer)]
    if not numbers:
        return 0, len(found), [text for text, _ in found]
    unmatched = []
    for text, raw in found:
        raw = raw.replace(",", ".")
        value = float(raw)
        decimals = len(raw.split(".")[1]) if "." in raw else 0
        tol = 0.5 * 10 ** (-decimals) + 1e-9
        candidates = numbers + [abs(n) for n in numbers]
        if not any(abs(value - n) <= tol for n in candidates):
            unmatched.append(text)
    return len(found) - len(unmatched), len(found), unmatched


def is_spanish(text: str) -> bool:
    """Rough language check: more Spanish than English function words."""
    words = re.findall(r"[a-záéíóúñ]+", text.lower())
    spanish = sum(w in SPANISH_WORDS for w in words)
    english = sum(w in ENGLISH_WORDS for w in words)
    return spanish >= 3 and spanish > 2 * english


def sse_events(response: httpx.Response) -> Iterator[tuple[str, Any]]:
    """Parses an SSE response into (event, data) pairs; comments are yielded as ("ping", None)."""
    name, data = "message", []
    for line in response.iter_lines():
        if line.startswith(":"):
            yield "ping", None
        elif line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif line == "":
            if data:
                yield name, json.loads("\n".join(data))
            name, data = "message", []


def run_turn(client: httpx.Client, agent_url: str, thread_id: str, message: str, context: dict[str, Any]) -> Turn:
    """Sends one message through the SSE endpoint and records every event with its arrival time."""
    turn = Turn(thread_id=thread_id)
    started = time.perf_counter()
    body = {"thread_id": thread_id, "message": message, "context": context}
    with client.stream("POST", f"{agent_url}/v1/chat/stream", json=body, timeout=httpx.Timeout(300, connect=10)) as resp:
        if resp.status_code != 200:
            turn.error = f"HTTP {resp.status_code}: {resp.read().decode()[:300]}"
            return turn
        for name, data in sse_events(resp):
            turn.events.append((time.perf_counter() - started, name, data))
            if name == "done":
                turn.done = data
            elif name == "error":
                turn.error = data.get("message", "error")
    return turn


def judge(case: Case, turn: Turn) -> dict[str, Any]:
    """Applies the common and the case checks to a turn."""
    problems: list[str] = []
    if turn.error:
        problems.append(f"stream error: {turn.error}")
    if turn.done is None:
        problems.append("no done event")
    problems += case.check(turn)
    banned = [w for w in BANNED if w in plain(turn.answer)]
    if banned:
        problems.append(f"banned words: {banned}")
    if not is_spanish(turn.answer):
        problems.append("answer not in Spanish")
    matched, total, unmatched = spot_check_numbers(turn)
    if total and matched < total - 1 and matched / total < 0.75:
        problems.append(f"numbers not in tool results: {unmatched}")
    tokens = turn.token_times
    tokens_joined = "".join(d["text"] for _, n, d in turn.events if n == "token")
    if len(tokens) < case.min_tokens:
        problems.append(f"only {len(tokens)} token events")
    if turn.done and tokens_joined != turn.answer:
        problems.append("joined tokens differ from done.answer")
    first, done_t = (tokens[0] if tokens else None), turn.done_time
    # The answer is written after the last tool result: the first token must come well before done within that phase.
    tool_ends = [t for t, name, _ in turn.events if name == "tool_end" and first is not None and t <= first]
    phase_start = tool_ends[-1] if tool_ends else 0.0
    if first is not None and done_t and len(tokens) >= MIN_TOKENS:
        phase = done_t - phase_start
        if phase > 0 and (done_t - first) < (1 - FIRST_TOKEN_MAX_FRACTION) * phase:
            problems.append(f"first token at {first:.1f}s too close to done at {done_t:.1f}s (answer phase from {phase_start:.1f}s)")
    return {
        "case": case.key,
        "message": case.message,
        "expect": case.expect,
        "thread_id": turn.thread_id,
        "tools": turn.tools,
        "tool_args": [{"name": c["name"], "args": c["args"], "status": c.get("status")} for c in turn.tool_calls],
        "tokens": len(tokens),
        "first_token_s": round(first, 2) if first is not None else None,
        "done_s": round(done_t, 2) if done_t else None,
        "numbers": f"{matched}/{total}",
        "unmatched_numbers": unmatched,
        "timeline": [
            (round(t, 2), name, data.get("name") if isinstance(data, dict) else None)
            for t, name, data in turn.events
            if name != "token" or t == first
        ],
        "answer": turn.answer,
        "problems": problems,
        "passed": not problems,
    }


def create_forecast(model_url: str) -> tuple[str, dict[str, Any]]:
    """Creates the evaluation forecast and returns its id and the response."""
    body = json.loads(REQUEST_EXAMPLE.read_text(encoding="utf-8"))
    body["client_reference"] = "eval-intents"
    response = httpx.post(f"{model_url}/v1/forecasts", json=body, timeout=300)
    response.raise_for_status()
    data = response.json()
    return data["forecast_id"], data


def screen_context(forecast_id: str | None, forecast: dict[str, Any]) -> dict[str, Any]:
    """The context the app would send for Huaraz on 2024-07-10."""
    valid_times = [frame["valid_time"] for frame in forecast.get("forecasts", [])]
    valid_time = next((t for t in valid_times if t.startswith(DAY)), valid_times[0] if valid_times else None)
    context: dict[str, Any] = {"day": DAY, **HUARAZ}
    if forecast_id:
        context |= {
            "forecast_id": forecast_id,
            "valid_time": valid_time,
            "summary": f"Pronóstico 3 km del {DAY} ({len(valid_times)} horas). Punto: Huaraz, ciudad (3187 m).",
        }
    else:
        context["summary"] = "Aún no hay pronóstico en pantalla: el usuario no ha pulsado Predecir."
    return context


def markdown_table(results: list[dict[str, Any]]) -> str:
    """One row per case."""
    lines = [
        "| case | message | expect | tools | tokens | 1st token / done (s) | numbers | pass | problems |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['case']} | {r['message']} | {r['expect']} | {', '.join(r['tools']) or '-'} | {r['tokens']} | "
            f"{r['first_token_s']} / {r['done_s']} | {r['numbers']} | {'PASS' if r['passed'] else 'FAIL'} | "
            f"{'; '.join(r['problems']) or '-'} |"
        )
    passed = sum(r["passed"] for r in results)
    lines.append(f"\n**{passed}/{len(results)} passed**")
    return "\n".join(lines)


def main() -> int:
    """Runs the evaluation and writes ``run<N>.json`` and ``run<N>.md`` into ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-url", default="http://localhost:8000")
    parser.add_argument("--agent-url", default="http://localhost:8001")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--only", default="", help="Comma-separated case keys to run (default: all).")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = [c for c in CASES if not args.only or c.key in args.only.split(",")]

    forecast_id, forecast = create_forecast(args.model_url)
    print(f"forecast {forecast_id}")
    client_id = f"eval{secrets.token_hex(6)}"
    threads: list[str] = []
    all_passed = True
    try:
        with httpx.Client() as client:
            for run in range(1, args.runs + 1):
                results = []
                for case in cases:
                    thread_id = f"{client_id}.{case.key}{run}{secrets.token_hex(4)}"
                    threads.append(thread_id)
                    context = screen_context(forecast_id if case.with_forecast else None, forecast)
                    result = judge(case, run_turn(client, args.agent_url, thread_id, case.message, context))
                    results.append(result)
                    print(f"run {run} {case.key}: {'PASS' if result['passed'] else 'FAIL'} {result['tools']} {result['problems']}")
                stamp = time.strftime("%H%M%S")
                (args.out / f"run{run}-{stamp}.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
                table = markdown_table(results)
                (args.out / f"run{run}-{stamp}.md").write_text(table + "\n")
                print(table)
                all_passed &= sum(r["passed"] for r in results) >= len(results) - 1
    finally:
        for thread_id in threads:
            status = httpx.delete(f"{args.agent_url}/v1/threads/{thread_id}", timeout=30).status_code
            if status not in (204, 404):
                print(f"could not delete thread {thread_id}: {status}")
        print(f"deleted {len(threads)} threads")
        status = httpx.delete(f"{args.model_url}/v1/forecasts/{forecast_id}", timeout=30).status_code
        print(f"deleted forecast {forecast_id}: {status}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
