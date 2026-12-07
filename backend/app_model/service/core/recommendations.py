"""Rule-based decision support: which forecast hours suit an outdoor activity at one site.

These are transparent heuristics applied to the model forecast at one WRF pixel, not a trained model. Each activity is
a list of rules, each on one variable: temperature (°C), relative humidity (%), wind speed (m/s) or wind chill (°C).
A rule scores 1 when the value lies in its ideal range, 0.5 when it lies only in its wider tolerated range and 0
outside it (bounds are inclusive). A forecast hour scores 0 when any rule fails and otherwise the mean of its rule
scores; its status is ``good`` (every rule ideal), ``fair`` (every rule at least tolerated) or ``poor``. Consecutive
good hours (at most 3 h apart) form the best windows; when no hour is good, consecutive fair hours do.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import StrEnum

from service.core.products import SiteConditions

LIMA = timezone(timedelta(hours=-5), "America/Lima")
SLOT_GAP = timedelta(hours=3)
IDEAL_SCORE, TOLERATED_SCORE, FAILED_SCORE = 1.0, 0.5, 0.0
IDEAL_MARK, TOLERATED_MARK, FAILED_MARK = "✓", "~", "✗"
WIND_CHILL_MAX_T_C = 10.0
WIND_CHILL_MIN_WIND_KMH = 4.8
KMH_PER_MS = 3.6
METHOD = (
    "Rule-based heuristic on the model forecast at the nearest WRF pixel, not a trained model. Each rule scores 1 "
    "inside its ideal range, 0.5 inside its tolerated range and 0 outside (inclusive bounds). An hour scores 0 if "
    "any rule fails, otherwise the mean of its rule scores; status good = every rule ideal, fair = every rule at "
    "least tolerated, poor = some rule fails. best_windows merges consecutive good hours (3 h apart), or fair hours "
    "when none is good, best first (most hours, then highest score, then earliest). Wind chill follows the "
    "Environment Canada / NWS formula (T <= 10 °C and wind >= 4.8 km/h, otherwise it equals T). Local time is "
    "America/Lima (UTC-5, no daylight saving)."
)


class Activity(StrEnum):
    """Activities with a decision-support profile."""

    SPRAYING = "spraying"
    FROST_PROTECTION = "frost_protection"
    MOUNTAINEERING = "mountaineering"
    DRONE_FLIGHT = "drone_flight"
    CROP_DRYING = "crop_drying"
    OUTDOOR_WORKS = "outdoor_works"


class Variable(StrEnum):
    """Site variables the rules read."""

    T_C = "t_c"
    RH = "rh"
    WIND = "wind_speed_ms"
    WIND_CHILL = "wind_chill_c"


class Status(StrEnum):
    """Suitability of one forecast hour."""

    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"


VARIABLE_UNITS: dict[Variable, str] = {Variable.T_C: "°C", Variable.RH: "%", Variable.WIND: "m/s",
                                       Variable.WIND_CHILL: "°C"}
Bounds = tuple[float | None, float | None]


def within(value: float, bounds: Bounds) -> bool:
    """Whether a value lies inside inclusive bounds.

    Args:
        value: The value.
        bounds: Lower and upper bound; None leaves that side open.

    Returns:
        True when the value is inside.
    """
    low, high = bounds
    return (low is None or value >= low) and (high is None or value <= high)


@dataclass(frozen=True)
class RuleCheck:
    """The outcome of one rule at one forecast hour.

    Attributes:
        label: Label of the outcome, e.g. ``viento`` or ``helada``.
        value: The value checked.
        score: 1 (ideal), 0.5 (tolerated) or 0 (failed).
        text: Readable reason, e.g. ``viento 2.1 m/s ✓``.
    """

    label: str
    value: float
    score: float
    text: str


@dataclass(frozen=True)
class Rule:
    """One condition on one variable.

    Attributes:
        variable: The variable checked.
        label: Label used in the reasons, e.g. ``viento``.
        ideal: Bounds that score 1.
        tolerated: Wider bounds that score 0.5 (they contain ``ideal``).
        warn_label: Label used instead of ``label`` when the value is only tolerated.
        fail_label: Label used instead of ``label`` when the rule fails.
    """

    variable: Variable
    label: str
    ideal: Bounds
    tolerated: Bounds
    warn_label: str | None = None
    fail_label: str | None = None

    def check(self, value: float) -> RuleCheck:
        """Score a value against the rule.

        Args:
            value: The value of ``variable`` at one hour.

        Returns:
            The score and the readable reason.
        """
        if within(value, self.ideal):
            label, score, mark = self.label, IDEAL_SCORE, IDEAL_MARK
        elif within(value, self.tolerated):
            label, score, mark = self.warn_label or self.label, TOLERATED_SCORE, TOLERATED_MARK
        else:
            label, score, mark = self.fail_label or self.label, FAILED_SCORE, FAILED_MARK
        text = f"{label} {value:.1f} {VARIABLE_UNITS[self.variable]} {mark}"
        return RuleCheck(label=label, value=value, score=score, text=text)


@dataclass(frozen=True)
class ActivityProfile:
    """What an activity needs and who it is for.

    Attributes:
        activity: The activity identifier.
        name: Short name in Spanish.
        for_whom: Who uses it, in Spanish.
        looks_for: The conditions it looks for, in Spanish.
        purpose: Infinitive phrase used in the summary, e.g. ``fumigar``.
        rules: The rules that score an hour.
    """

    activity: Activity
    name: str
    for_whom: str
    looks_for: str
    purpose: str
    rules: tuple[Rule, ...]


NO_FROST = Rule(Variable.T_C, "sin helada", ideal=(0.0, None), tolerated=(0.0, None), fail_label="helada")
SPRAYING_RULES: tuple[Rule, ...] = (
    Rule(Variable.WIND, "viento", ideal=(1.0, 4.0), tolerated=(1.0, 5.0)),
    Rule(Variable.T_C, "temperatura", ideal=(10.0, 25.0), tolerated=(8.0, 28.0)),
    Rule(Variable.RH, "humedad", ideal=(50.0, 80.0), tolerated=(40.0, 85.0)),
    NO_FROST,
)
FROST_PROTECTION_RULES: tuple[Rule, ...] = (
    Rule(Variable.T_C, "sin riesgo de helada", ideal=(2.0, None), tolerated=(0.0, None),
         warn_label="riesgo de helada", fail_label="helada"),
)
MOUNTAINEERING_RULES: tuple[Rule, ...] = (
    Rule(Variable.WIND, "viento", ideal=(None, 6.0), tolerated=(None, 10.0)),
    Rule(Variable.WIND_CHILL, "sensación térmica", ideal=(-10.0, None), tolerated=(-15.0, None)),
)
DRONE_FLIGHT_RULES: tuple[Rule, ...] = (
    Rule(Variable.WIND, "viento", ideal=(None, 5.0), tolerated=(None, 8.0)),
    Rule(Variable.T_C, "temperatura", ideal=(0.0, None), tolerated=(-10.0, None)),
    Rule(Variable.RH, "humedad", ideal=(None, 80.0), tolerated=(None, 90.0)),
)
CROP_DRYING_RULES: tuple[Rule, ...] = (
    Rule(Variable.RH, "humedad", ideal=(None, 40.0), tolerated=(None, 50.0)),
    Rule(Variable.T_C, "temperatura", ideal=(15.0, None), tolerated=(10.0, None)),
    Rule(Variable.WIND, "viento", ideal=(2.0, 5.0), tolerated=(1.0, 6.0)),
)
OUTDOOR_WORKS_RULES: tuple[Rule, ...] = (
    Rule(Variable.T_C, "temperatura", ideal=(10.0, 25.0), tolerated=(5.0, 30.0)),
    Rule(Variable.WIND, "viento", ideal=(None, 6.0), tolerated=(None, 10.0)),
    NO_FROST,
)
ACTIVITIES: dict[Activity, ActivityProfile] = {
    profile.activity: profile for profile in (
        ActivityProfile(
            Activity.SPRAYING, "Fumigación y aplicación de agroquímicos",
            "Agricultores, cooperativas y técnicos agrícolas",
            "Viento suave sin calma (evita deriva e inversión), temperatura templada, humedad media y sin helada",
            "fumigar", SPRAYING_RULES),
        ActivityProfile(
            Activity.FROST_PROTECTION, "Protección de cultivos y ganado ante heladas",
            "Agricultores, ganaderos de altura y gobiernos locales",
            "Horas con riesgo de helada (T < 2 °C) y helada (T < 0 °C); hay que actuar antes de la primera",
            "proteger cultivos y ganado", FROST_PROTECTION_RULES),
        ActivityProfile(
            Activity.MOUNTAINEERING, "Ascenso y trekking de alta montaña",
            "Guías, andinistas, agencias de turismo y rescatistas",
            "Viento moderado y sensación térmica soportable", "ascender o hacer trekking", MOUNTAINEERING_RULES),
        ActivityProfile(
            Activity.DRONE_FLIGHT, "Vuelos de dron",
            "Operadores de minería, obras, topografía y agricultura de precisión",
            "Viento por debajo del límite del equipo, sin frío extremo y aire no saturado", "volar drones",
            DRONE_FLIGHT_RULES),
        ActivityProfile(
            Activity.CROP_DRYING, "Secado al aire libre de granos y cosechas",
            "Productores de maíz, quinua, papa (chuño) y café",
            "Aire seco, temperatura templada y algo de viento que renueve el aire", "secar granos al aire libre",
            CROP_DRYING_RULES),
        ActivityProfile(
            Activity.OUTDOOR_WORKS, "Obras y vaciado de concreto",
            "Constructoras, municipios y residentes de obra",
            "Temperatura de fraguado adecuada, viento moderado y sin helada", "trabajar en obra o vaciar concreto",
            OUTDOOR_WORKS_RULES),
    )
}


@dataclass(frozen=True)
class Slot:
    """One forecast hour judged for an activity.

    Attributes:
        valid_time: Valid time (UTC).
        conditions: Value of every site variable at that hour.
        checks: Outcome of each rule of the activity, in rule order.
        score: 0 when a rule fails, otherwise the mean of the rule scores.
        status: ``good``, ``fair`` or ``poor``.
    """

    valid_time: datetime
    conditions: dict[Variable, float]
    checks: tuple[RuleCheck, ...]
    score: float
    status: Status

    @property
    def local_time(self) -> datetime:
        """The valid time in America/Lima.

        Returns:
            The same instant with the UTC-5 offset.
        """
        return self.valid_time.astimezone(LIMA)

    @property
    def failures(self) -> tuple[RuleCheck, ...]:
        """The rules that fail at this hour.

        Returns:
            The failed checks, in rule order.
        """
        return tuple(check for check in self.checks if check.score == FAILED_SCORE)


@dataclass(frozen=True)
class Window:
    """Consecutive forecast hours of the same quality.

    Attributes:
        slots: The hours, in time order.
        quality: ``good`` or ``fair``.
    """

    slots: tuple[Slot, ...]
    quality: Status

    @property
    def score(self) -> float:
        """Mean score of the hours.

        Returns:
            The mean score.
        """
        return sum(slot.score for slot in self.slots) / len(self.slots)


@dataclass(frozen=True)
class Recommendation:
    """Decision support for one activity at one site.

    Attributes:
        profile: The activity profile used.
        slots: Every forecast hour, in time order.
        windows: Best windows, best first.
        avoid: Hours whose status is ``poor``.
        act_before: For frost protection, the first hour with frost (or, without frost, with frost risk).
        summary: One sentence in Spanish.
    """

    profile: ActivityProfile
    slots: tuple[Slot, ...]
    windows: tuple[Window, ...]
    avoid: tuple[Slot, ...]
    act_before: Slot | None
    summary: str


def wind_chill_c(t_c: float, wind_ms: float) -> float:
    """Wind chill temperature (Environment Canada / NWS 2001 formula, wind at 10 m).

    Args:
        t_c: Air temperature in °C.
        wind_ms: Wind speed in m/s.

    Returns:
        The wind chill in °C; outside the domain of the formula (T > 10 °C or wind < 4.8 km/h) the air temperature.
    """
    wind_kmh = wind_ms * KMH_PER_MS
    if t_c > WIND_CHILL_MAX_T_C or wind_kmh < WIND_CHILL_MIN_WIND_KMH:
        return t_c
    power = wind_kmh ** 0.16
    return 13.12 + 0.6215 * t_c - 11.37 * power + 0.3965 * t_c * power


def site_variables(site: SiteConditions) -> dict[Variable, float]:
    """The values the rules read at one hour.

    Args:
        site: Weather at the pixel.

    Returns:
        Temperature (°C), relative humidity (%), wind speed (m/s) and wind chill (°C).
    """
    return {Variable.T_C: site.t_c, Variable.RH: site.rh, Variable.WIND: site.wind_speed_ms,
            Variable.WIND_CHILL: wind_chill_c(site.t_c, site.wind_speed_ms)}


def assess(profile: ActivityProfile, valid_time: datetime, site: SiteConditions) -> Slot:
    """Judge one forecast hour for an activity.

    Args:
        profile: The activity profile.
        valid_time: Valid time (UTC).
        site: Weather at the pixel at that hour.

    Returns:
        The judged hour.
    """
    conditions = site_variables(site)
    checks = tuple(rule.check(conditions[rule.variable]) for rule in profile.rules)
    scores = [check.score for check in checks]
    if min(scores) == FAILED_SCORE:
        return Slot(valid_time, conditions, checks, FAILED_SCORE, Status.POOR)
    status = Status.GOOD if min(scores) == IDEAL_SCORE else Status.FAIR
    return Slot(valid_time, conditions, checks, sum(scores) / len(scores), status)


def best_windows(slots: tuple[Slot, ...]) -> tuple[Window, ...]:
    """Merge consecutive good hours (or fair ones when none is good) into windows, best first.

    Args:
        slots: The judged hours, in time order.

    Returns:
        The windows ranked by number of hours, then mean score, then start time.
    """
    quality = Status.GOOD if any(s.status is Status.GOOD for s in slots) else Status.FAIR
    runs: list[list[Slot]] = []
    previous: Slot | None = None
    for slot in slots:
        if slot.status is not quality:
            previous = None
            continue
        if previous is not None and slot.valid_time - previous.valid_time <= SLOT_GAP:
            runs[-1].append(slot)
        else:
            runs.append([slot])
        previous = slot
    windows = [Window(tuple(run), quality) for run in runs]
    return tuple(sorted(windows, key=lambda w: (-len(w.slots), -w.score, w.slots[0].valid_time)))


def first_frost(slots: tuple[Slot, ...]) -> Slot | None:
    """The hour before which frost protection must be in place.

    Args:
        slots: The hours judged for frost protection, in time order.

    Returns:
        The first hour with frost (poor), else the first with frost risk (fair), else None.
    """
    for status in (Status.POOR, Status.FAIR):
        found = next((slot for slot in slots if slot.status is status), None)
        if found is not None:
            return found
    return None


def local_text(moment: datetime) -> str:
    """Format a time in America/Lima for the summary.

    Args:
        moment: An aware datetime.

    Returns:
        Text such as ``10/07 a las 09:00``.
    """
    local = moment.astimezone(LIMA)
    return f"{local:%d/%m} a las {local:%H:%M}"


def window_text(window: Window) -> str:
    """Describe a window in America/Lima for the summary.

    Args:
        window: The window.

    Returns:
        Text such as ``el 10/07 de 09:00 a 15:00``.
    """
    start, end = window.slots[0].local_time, window.slots[-1].local_time
    if start == end:
        return f"el {local_text(start)}"
    if start.date() == end.date():
        return f"el {start:%d/%m} de {start:%H:%M} a {end:%H:%M}"
    return f"del {start:%d/%m %H:%M} al {end:%d/%m %H:%M}"


def frost_summary(slots: tuple[Slot, ...], act_before: Slot | None) -> str:
    """Summary sentence of the frost-protection profile.

    Args:
        slots: The judged hours.
        act_before: The first frost (or frost-risk) hour, or None.

    Returns:
        One sentence in Spanish.
    """
    lowest = min(slot.conditions[Variable.T_C] for slot in slots)
    if act_before is None:
        return f"Sin riesgo de helada en los {len(slots)} horarios pronosticados (mínima {lowest:.1f} °C)."
    if act_before.status is Status.POOR:
        first_risk = next(slot for slot in slots if slot.status is not Status.GOOD)
        risk = "" if first_risk is act_before else f", con riesgo desde el {local_text(first_risk.valid_time)}"
        return (f"Helada prevista desde el {local_text(act_before.valid_time)} hora de Lima (mínima {lowest:.1f} °C"
                f"{risk}): proteja cultivos y ganado antes de esa hora.")
    return (f"Riesgo de helada desde el {local_text(act_before.valid_time)} hora de Lima (mínima {lowest:.1f} °C, "
            f"sin bajar de 0 °C): prepare la protección antes de esa hora.")


def activity_summary(profile: ActivityProfile, slots: tuple[Slot, ...], windows: tuple[Window, ...]) -> str:
    """Summary sentence of the activities that look for good hours.

    Args:
        profile: The activity profile.
        slots: The judged hours.
        windows: The best windows, best first.

    Returns:
        One sentence in Spanish.
    """
    if windows and windows[0].quality is Status.GOOD:
        good = sum(slot.status is Status.GOOD for slot in slots)
        return (f"Mejor ventana para {profile.purpose}: {window_text(windows[0])} hora de Lima; {good} de los "
                f"{len(slots)} horarios pronosticados tienen condiciones buenas.")
    if windows:
        return (f"Ningún horario pronosticado es ideal para {profile.purpose}; el más aceptable es "
                f"{window_text(windows[0])} hora de Lima.")
    failed = Counter(check.label for slot in slots for check in slot.failures)
    limiting = failed.most_common(1)[0][0]
    return (f"Ningún horario pronosticado es apto para {profile.purpose} en este punto; el factor limitante más "
            f"frecuente es: {limiting}.")


def recommend(activity: Activity, times: list[datetime], sites: list[SiteConditions]) -> Recommendation:
    """Judge every forecast hour at a site for an activity.

    Args:
        activity: The activity.
        times: Valid times (UTC), increasing.
        sites: Weather at the pixel, one entry per valid time.

    Returns:
        Hour-by-hour judgement, best windows, hours to avoid and a summary sentence.

    Raises:
        ValueError: If ``times`` is empty or its length differs from ``sites``.
    """
    if not times or len(times) != len(sites):
        raise ValueError("times and sites must be non-empty and of the same length")
    profile = ACTIVITIES[activity]
    slots = tuple(assess(profile, t, site) for t, site in zip(times, sites, strict=True))
    windows = best_windows(slots)
    avoid = tuple(slot for slot in slots if slot.status is Status.POOR)
    if activity is Activity.FROST_PROTECTION:
        act_before = first_frost(slots)
        summary = frost_summary(slots, act_before)
    else:
        act_before = None
        summary = activity_summary(profile, slots, windows)
    return Recommendation(profile=profile, slots=slots, windows=windows, avoid=avoid, act_before=act_before,
                          summary=summary)
