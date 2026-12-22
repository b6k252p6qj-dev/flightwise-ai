"""FlightWise AI — Genuine tool-using AI travel agent.

Primary mode: Autonomous multi-step ReAct / native tool-calling loop over local
Ollama (/api/chat with JSON-schema tools, e.g., gemma4:e2b). The LLM interprets
the user's natural-language request, chooses which tools to invoke, observes real
tool outputs, and synthesizes a grounded explanation.

Fallback mode: If Ollama is unreachable or fails, falls back transparently to a
deterministic rule-based workflow and labels itself explicitly as
"Rule-Based Fallback" (never pretending to be an autonomous LLM).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import flight_agent as core


MAX_AGENT_STEPS = 8

PRIORITY_LABELS = {
    "balanced": "Best Value (Price + Duration)",
    "cheapest": "Lowest Price",
    "fastest": "Shortest Duration",
    "fewest_stops": "Fewest Stops",
}

CURRENCY_SYMBOLS = {
    "EUR": "€",
    "USD": "$",
    "GBP": "£",
    "IQD": "IQD ",
}

MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def format_duration(seconds: Optional[int]) -> str:
    if seconds is None or seconds <= 0:
        return "N/A"
    hours, rem = divmod(int(seconds), 3600)
    minutes = rem // 60
    if hours:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m"


def format_price(amount: Optional[float], currency: str = "EUR") -> str:
    if amount is None:
        return "Price unavailable"
    code = (currency or "EUR").upper()
    symbol = CURRENCY_SYMBOLS.get(code)
    if symbol in ("€", "$", "£"):
        return f"{symbol}{amount:,.2f}"
    return f"{amount:,.2f} {code}"


@dataclass
class ToolCallRecord:
    tool: str
    arguments: Dict[str, Any]
    status: str
    summary: str
    step: int = 1


@dataclass
class TravelState:
    origin_query: Optional[str] = None
    origin_code: Optional[str] = None
    origin_name: Optional[str] = None
    destination_query: Optional[str] = None
    destination_code: Optional[str] = None
    destination_name: Optional[str] = None
    departure_date: Optional[str] = None
    budget: Optional[float] = None
    budget_currency: str = "EUR"
    priority: str = "balanced"
    max_stops: Optional[int] = None
    preferred_airline: Optional[str] = None
    last_search_key: Optional[Tuple[str, str, str]] = None
    raw_data: Optional[Dict[str, Any]] = None
    offers: List[Dict[str, Any]] = field(default_factory=list)
    ranked_offers: List[Dict[str, Any]] = field(default_factory=list)
    filtered_out_count: int = 0
    rejected_count: int = 0
    budget_currency_mismatch: bool = False
    last_error: Optional[Dict[str, str]] = None
    last_llm_error: Optional[str] = None
    last_llm_error_detail: Optional[str] = None


@dataclass
class AssistantReply:
    message: str
    mode_used: str  # "llm" or "fallback"
    mode_label: str
    intent: str
    tool_trace: List[ToolCallRecord] = field(default_factory=list)
    error: Optional[Dict[str, str]] = None
    did_search: bool = False
    needs_clarification: bool = False


# =============================================================================
# NATIVE JSON-SCHEMA TOOL DEFINITIONS FOR OLLAMA /api/chat
# =============================================================================

AGENT_TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "lookup_airports",
            "description": (
                "Look up scheduled airports in airports.csv by English/Arabic city name "
                "or 3-letter IATA airport code. Always call this for city names before search_flights."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "City name (e.g. 'Baghdad', 'Zurich', 'Dubai') or 3-letter IATA code (e.g. 'BGW').",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_flights",
            "description": (
                "Search real flight offers from the live DRCT API for two 3-letter IATA airport codes "
                "and a departure date in YYYY-MM-DD format. Only call this when searching a new route/date "
                "or when no offers are loaded yet."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "origin_code": {
                        "type": "string",
                        "description": "3-letter departure IATA airport code (e.g. 'BGW').",
                    },
                    "destination_code": {
                        "type": "string",
                        "description": "3-letter arrival IATA airport code (e.g. 'ZRH').",
                    },
                    "departure_date": {
                        "type": "string",
                        "description": "Departure date in YYYY-MM-DD format (today or future).",
                    },
                },
                "required": ["origin_code", "destination_code", "departure_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "rank_and_compare_flights",
            "description": (
                "Compare, filter, and rank the already-retrieved real flight offers according to "
                "user priorities (cheapest, fastest, fewest_stops, or balanced), optional budget, "
                "max_stops, or preferred_airline. Does NOT re-call the flight API."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "priority": {
                        "type": "string",
                        "enum": ["balanced", "cheapest", "fastest", "fewest_stops"],
                        "description": "Ranking priority: 'cheapest' for lowest price/affordable, 'fastest' for shortest duration, 'fewest_stops' for direct/fewest stops, 'balanced' for best overall value.",
                    },
                    "max_budget": {
                        "type": "number",
                        "description": "Optional maximum budget amount (e.g. 1500). Omit if not specified.",
                    },
                    "budget_currency": {
                        "type": "string",
                        "description": "Currency code for budget (e.g. 'EUR', 'USD', 'GBP', 'IQD').",
                    },
                    "max_stops": {
                        "type": "integer",
                        "description": "Optional maximum stops allowed (0 for direct only, 1 for up to 1 stop). Omit for any stops.",
                    },
                    "preferred_airline": {
                        "type": "string",
                        "description": "Optional airline name filter (e.g. 'Turkish Airlines').",
                    },
                },
                "required": ["priority"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_current_offers",
            "description": (
                "Inspect detailed real flight data (baggage allowances, layover hubs & wait times, "
                "base fare/taxes breakdown, segment schedules, aircraft, flight numbers) from the "
                "currently loaded offers to answer follow-up questions without re-searching."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "detail_focus": {
                        "type": "string",
                        "enum": ["all", "baggage", "layovers", "price_breakdown", "comparison"],
                        "description": "Aspect of the loaded flight offers to inspect.",
                    },
                    "offer_ranks": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Optional list of 1-based option ranks to inspect (e.g. [1, 2]).",
                    },
                },
                "required": ["detail_focus"],
            },
        },
    },
]


# =============================================================================
# DETERMINISTIC REAL-DATA TOOLS (USED BY BOTH AGENT LOOP AND FALLBACK)
# =============================================================================

def tool_lookup_airports(
    query: str,
    airports_db: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    return core.find_airports(query, airports_db)


def tool_compare_and_rank_flights(
    offers: List[Dict[str, Any]],
    priority: str = "balanced",
    budget: Optional[float] = None,
    budget_currency: str = "EUR",
    max_stops: Optional[int] = None,
    preferred_airline: Optional[str] = None,
) -> Dict[str, Any]:
    """Filter, score, rank, and annotate real flight offers using only returned fields."""
    if not offers:
        return {
            "ranked_offers": [],
            "filtered_out_count": 0,
            "budget_currency_mismatch": False,
            "summary": {},
        }

    priority = priority if priority in PRIORITY_LABELS else "balanced"
    budget_curr = (budget_currency or "EUR").upper()
    currencies = {str(o.get("currency") or "EUR").upper() for o in offers}
    currency_mismatch = bool(budget is not None and budget_curr not in currencies)

    working = []
    for offer in offers:
        if max_stops is not None and offer.get("stops", 0) > max_stops:
            continue
        if preferred_airline:
            airline_str = " ".join(offer.get("airlines") or [offer.get("airline", "")]).lower()
            if preferred_airline.lower() not in airline_str:
                continue
        working.append(dict(offer))

    filtered_out = len(offers) - len(working)
    if not working:
        return {
            "ranked_offers": [],
            "filtered_out_count": filtered_out,
            "budget_currency_mismatch": currency_mismatch,
            "summary": {
                "total_offers": len(offers),
                "matching_offers": 0,
            },
        }

    prices = [o["price"] for o in working]
    durations = [o["duration_seconds"] for o in working if o.get("duration_seconds", 0) > 0]
    stops_list = [o["stops"] for o in working]

    min_price = min(prices)
    max_price = max(prices)
    avg_price = sum(prices) / len(prices)
    min_dur = min(durations) if durations else 0
    max_dur = max(durations) if durations else 0
    min_stops = min(stops_list)
    max_stops_val = max(stops_list)

    def norm(value: float, low: float, high: float) -> float:
        if high <= low:
            return 0.0
        return (value - low) / (high - low)

    within_budget_count = 0
    for o in working:
        o_curr = str(o.get("currency") or "EUR").upper()
        if budget is not None and not currency_mismatch and o_curr == budget_curr:
            o["within_budget"] = o["price"] <= float(budget)
            o["budget_delta"] = float(budget) - o["price"]
            if o["within_budget"]:
                within_budget_count += 1
        else:
            o["within_budget"] = None
            o["budget_delta"] = None

        p_norm = norm(o["price"], min_price, max_price)
        d_norm = norm(o["duration_seconds"], min_dur, max_dur) if max_dur > min_dur else 0.0
        s_norm = norm(o["stops"], min_stops, max_stops_val) if max_stops_val > min_stops else 0.0
        budget_penalty = 0.35 if o["within_budget"] is False else 0.0

        if priority == "cheapest":
            score = 0.72 * p_norm + 0.18 * d_norm + 0.10 * s_norm + budget_penalty
        elif priority == "fastest":
            score = 0.72 * d_norm + 0.18 * p_norm + 0.10 * s_norm + budget_penalty
        elif priority == "fewest_stops":
            score = 0.65 * s_norm + 0.20 * d_norm + 0.15 * p_norm + budget_penalty
        else:
            score = 0.45 * p_norm + 0.40 * d_norm + 0.15 * s_norm + budget_penalty

        o["rank_score"] = round(score, 4)

    def sort_key(o: Dict[str, Any]) -> Tuple:
        budget_tier = 0 if o["within_budget"] is not False else 1
        if priority == "cheapest":
            return (budget_tier, o["price"], o["duration_seconds"], o["stops"])
        if priority == "fastest":
            return (budget_tier, o["duration_seconds"], o["price"], o["stops"])
        if priority == "fewest_stops":
            return (budget_tier, o["stops"], o["duration_seconds"], o["price"])
        return (budget_tier, o["rank_score"], o["price"], o["duration_seconds"])

    working.sort(key=sort_key)

    cheapest_id = min(working, key=lambda o: (o["price"], o["duration_seconds"]))["id"]
    fastest_id = min(working, key=lambda o: (o["duration_seconds"], o["price"]))["id"]
    fewest_stops_id = min(working, key=lambda o: (o["stops"], o["duration_seconds"], o["price"]))["id"]

    for idx, o in enumerate(working, start=1):
        o["rank"] = idx
        badges = []
        if idx == 1:
            badges.append("Top Recommendation")
        if o["id"] == cheapest_id:
            badges.append("Lowest Price")
        if o["id"] == fastest_id:
            badges.append("Fastest Journey")
        if o["id"] == fewest_stops_id and o["stops"] == 0:
            badges.append("Direct Flight")
        elif o["id"] == fewest_stops_id and max_stops_val > min_stops:
            badges.append("Fewest Stops")
        o["badges"] = badges
        o["recommendation_reason"] = _build_grounded_reason(
            o,
            priority=priority,
            budget=budget,
            budget_currency=budget_curr,
            min_price=min_price,
            min_dur=min_dur,
            avg_price=avg_price,
            is_cheapest=(o["id"] == cheapest_id),
            is_fastest=(o["id"] == fastest_id),
        )

    return {
        "ranked_offers": working,
        "filtered_out_count": filtered_out,
        "budget_currency_mismatch": currency_mismatch,
        "summary": {
            "total_offers": len(offers),
            "matching_offers": len(working),
            "within_budget_count": within_budget_count if budget is not None and not currency_mismatch else None,
            "min_price": min_price,
            "max_price": max_price,
            "avg_price": round(avg_price, 2),
            "min_duration_seconds": min_dur,
            "max_duration_seconds": max_dur,
            "min_stops": min_stops,
            "currency": working[0]["currency"],
            "cheapest_id": cheapest_id,
            "fastest_id": fastest_id,
        },
    }


def _build_grounded_reason(
    offer: Dict[str, Any],
    priority: str,
    budget: Optional[float],
    budget_currency: str,
    min_price: float,
    min_dur: int,
    avg_price: float,
    is_cheapest: bool,
    is_fastest: bool,
) -> str:
    """Create a factual, non-fabricated explanation strictly from returned offer data."""
    parts = []
    price_str = format_price(offer["price"], offer["currency"])
    dur_str = format_duration(offer["duration_seconds"])
    stops = offer["stops"]
    stops_str = "direct" if stops == 0 else f"{stops} stop" + ("s" if stops != 1 else "")

    if is_cheapest and is_fastest:
        parts.append(f"Both the lowest fare ({price_str}) and the shortest journey ({dur_str}) in this search")
    elif is_cheapest:
        if offer["duration_seconds"] > min_dur and min_dur > 0:
            extra = format_duration(offer["duration_seconds"] - min_dur)
            parts.append(f"Lowest returned fare at {price_str} ({dur_str} total, {extra} longer than the fastest option)")
        else:
            parts.append(f"Lowest returned fare at {price_str} with {dur_str} total travel time")
    elif is_fastest:
        diff = offer["price"] - min_price
        if diff > 0.01:
            parts.append(
                f"Shortest total journey at {dur_str}, costing {format_price(diff, offer['currency'])} more than the cheapest fare"
            )
        else:
            parts.append(f"Shortest total journey at {dur_str} while matching the lowest fare ({price_str})")
    else:
        if priority == "fastest":
            parts.append(f"{dur_str} total journey ({stops_str}) at {price_str}")
        elif priority == "cheapest":
            diff = offer["price"] - min_price
            parts.append(f"{price_str} ({format_price(diff, offer['currency'])} above lowest) with {dur_str} travel time")
        else:
            if offer["price"] < avg_price:
                parts.append(f"Below-average fare ({price_str}) paired with {dur_str} total duration ({stops_str})")
            else:
                parts.append(f"{dur_str} journey ({stops_str}) priced at {price_str}")

    if offer.get("within_budget") is True and budget is not None:
        saved = format_price(offer["budget_delta"], offer["currency"])
        parts.append(f"{saved} under your {format_price(budget, budget_currency)} budget")
    elif offer.get("within_budget") is False and budget is not None:
        over = format_price(abs(offer["budget_delta"]), offer["currency"])
        parts.append(f"{over} above your {format_price(budget, budget_currency)} budget")

    if offer.get("baggage"):
        parts.append("includes " + " + ".join(offer["baggage"]))

    if offer.get("layovers"):
        hubs = [
            f"{lv['airport_code']} ({format_duration(lv['wait_seconds'])})"
            if lv.get("wait_seconds") else lv.get("airport_code", "")
            for lv in offer["layovers"]
            if lv.get("airport_code")
        ]
        if hubs:
            parts.append("layover via " + ", ".join(hubs))

    return "; ".join(parts) + "."


def _build_offers_digest(
    ranked_offers: List[Dict[str, Any]],
    limit: int = 5,
    offer_ranks: Optional[List[int]] = None,
) -> List[Dict[str, Any]]:
    """Compact factual snapshot of top real offers plus global cheapest/fastest."""
    if offer_ranks:
        rank_set = set(offer_ranks)
        selected = [o for o in ranked_offers if o.get("rank") in rank_set]
        if not selected:
            selected = list(ranked_offers[:limit])
    else:
        selected = list(ranked_offers[:limit])
        seen_ids = {o.get("id") for o in selected}
        if ranked_offers:
            cheapest = min(ranked_offers, key=lambda o: (o["price"], o["duration_seconds"]))
            fastest = min(ranked_offers, key=lambda o: (o["duration_seconds"], o["price"]))
            for special in (cheapest, fastest):
                if special.get("id") not in seen_ids:
                    selected.append(special)
                    seen_ids.add(special.get("id"))

    digest = []
    for o in selected:
        digest.append({
            "option_rank": o.get("rank"),
            "badges": o.get("badges", []),
            "airline": o.get("airline"),
            "flight_numbers": o.get("flight_numbers", []),
            "route": f"{o.get('origin')} -> {o.get('destination')}",
            "departure": f"{o.get('departure_date')} {o.get('departure_time')}".strip(),
            "arrival": f"{o.get('arrival_date')} {o.get('arrival_time')}".strip(),
            "duration": format_duration(o.get("duration_seconds")),
            "stops": o.get("stops"),
            "layovers": [
                {
                    "airport": lv.get("airport_code"),
                    "airport_name": lv.get("airport_name"),
                    "wait": format_duration(lv.get("wait_seconds")),
                }
                for lv in o.get("layovers", [])
            ],
            "price": format_price(o.get("price"), o.get("currency", "EUR")),
            "price_amount": o.get("price"),
            "currency": o.get("currency"),
            "base_fare": format_price(o["base_fare"], o["currency"]) if o.get("base_fare") is not None else None,
            "taxes": format_price(o["taxes"], o["currency"]) if o.get("taxes") is not None else None,
            "within_budget": o.get("within_budget"),
            "fare_name": o.get("fare_name") or None,
            "cabin_class": o.get("cabin_class") or None,
            "baggage": o.get("baggage", []),
            "segments": [
                {
                    "flight": s.get("flight_number"),
                    "from": f"{s.get('origin_code')} {s.get('departure_date')} {s.get('departure_time')}",
                    "to": f"{s.get('destination_code')} {s.get('arrival_date')} {s.get('arrival_time')}",
                    "aircraft": s.get("aircraft") or None,
                }
                for s in o.get("segments", [])
            ],
        })
    return digest


# =============================================================================
# DETERMINISTIC PARSING HELPERS (FOR FALLBACK & CONTEXT CAPTURE)
# =============================================================================

def _parse_date_from_text(text: str, today: Optional[date] = None) -> Optional[str]:
    today = today or date.today()
    lower = text.lower()

    iso_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text)
    if iso_match:
        try:
            date.fromisoformat(iso_match.group(1))
            return iso_match.group(1)
        except ValueError:
            pass

    slash_ymd = re.search(r"\b(20\d{2})/(\d{1,2})/(\d{1,2})\b", text)
    if slash_ymd:
        try:
            return date(int(slash_ymd.group(1)), int(slash_ymd.group(2)), int(slash_ymd.group(3))).isoformat()
        except ValueError:
            pass

    dmy_match = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", text)
    if dmy_match:
        a, b, y = int(dmy_match.group(1)), int(dmy_match.group(2)), int(dmy_match.group(3))
        for day_val, mon_val in ((a, b), (b, a)):
            try:
                return date(y, mon_val, day_val).isoformat()
            except ValueError:
                continue

    month_pattern = "|".join(MONTH_MAP.keys())
    m_first = re.search(
        rf"\b({month_pattern})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?:,?\s*(20\d{{2}}))?\b",
        lower,
    )
    if m_first:
        month = MONTH_MAP[m_first.group(1)]
        day = int(m_first.group(2))
        year = int(m_first.group(3)) if m_first.group(3) else today.year
        try:
            parsed = date(year, month, day)
            if not m_first.group(3) and parsed < today:
                parsed = date(year + 1, month, day)
            return parsed.isoformat()
        except ValueError:
            pass

    d_first = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({month_pattern})(?:,?\s*(20\d{{2}}))?\b",
        lower,
    )
    if d_first:
        day = int(d_first.group(1))
        month = MONTH_MAP[d_first.group(2)]
        year = int(d_first.group(3)) if d_first.group(3) else today.year
        try:
            parsed = date(year, month, day)
            if not d_first.group(3) and parsed < today:
                parsed = date(year + 1, month, day)
            return parsed.isoformat()
        except ValueError:
            pass

    if re.search(r"\btomorrow\b", lower):
        return (today + timedelta(days=1)).isoformat()
    if re.search(r"\bnext week\b", lower):
        return (today + timedelta(days=7)).isoformat()
    if re.search(r"\btoday\b", lower):
        return today.isoformat()

    return None


def _parse_budget_from_text(text: str) -> Tuple[Optional[float], Optional[str]]:
    patterns = [
        r"(?:under|below|max(?:imum)?|up to|budget(?:\s+of)?|less than|<=?)\s*(€|\$|£|eur|usd|gbp|iqd)?\s*([\d,]+(?:\.\d+)?)\s*(€|\$|£|eur|usd|gbp|iqd)?",
        r"(€|\$|£)\s*([\d,]+(?:\.\d+)?)",
        r"([\d,]+(?:\.\d+)?)\s*(eur|usd|gbp|iqd|euros?|dollars?)\b",
    ]
    lower = text.lower()
    for idx, pattern in enumerate(patterns):
        m = re.search(pattern, lower, flags=re.IGNORECASE)
        if not m:
            continue
        if idx == 0:
            sym1, num, sym2 = m.group(1), m.group(2), m.group(3)
            raw_curr = sym1 or sym2
        elif idx == 1:
            raw_curr, num = m.group(1), m.group(2)
        else:
            num, raw_curr = m.group(1), m.group(2)
        try:
            amount = float(num.replace(",", ""))
        except ValueError:
            continue
        curr = None
        if raw_curr:
            rc = raw_curr.strip().lower()
            if rc in ("€", "eur", "euro", "euros"):
                curr = "EUR"
            elif rc in ("$", "usd", "dollar", "dollars"):
                curr = "USD"
            elif rc in ("£", "gbp"):
                curr = "GBP"
            elif rc == "iqd":
                curr = "IQD"
        return amount, curr
    return None, None


_ROUTE_STOPWORDS = {
    "the", "a", "an", "it", "this", "that", "these", "those", "my", "our", "your",
    "flight", "flights", "option", "options", "cheapest", "fastest", "shortest",
    "affordable", "recommended", "recommendation", "best", "top", "first", "second",
    "third", "baggage", "checked", "carry", "luggage", "layover", "layovers", "stop",
    "stops", "direct", "nonstop", "budget", "price", "fare", "taxes", "tax", "time",
    "date", "airline", "airlines", "search", "results", "offer", "offers", "me", "one",
    "switch", "change", "compare", "show", "tell", "explain", "check", "include",
    "includes", "included", "have", "has", "does", "do", "is", "are", "be", "get",
}


def _clean_city_phrase(phrase: str) -> str:
    phrase = re.sub(
        r"\b(on|for|under|below|with|without|budget|departing|leaving|in|around|next|tomorrow|today|"
        r"flight|flights|cheap|cheapest|affordable|fastest|shortest|direct|nonstop|instead|"
        r"include|includes|included|have|has|does|do|is|are|was|were|cost|costs|take|takes|offer|offers|please)\b.*$",
        "",
        phrase,
        flags=re.IGNORECASE,
    )
    phrase = re.sub(r"[,\.\?!€\$£0-9].*$", "", phrase).strip()
    return phrase.strip(" -")


def _matches_exact_airport_or_city(
    candidate: str,
    airports_db: Dict[str, List[Dict[str, Any]]],
) -> bool:
    """Return True only if candidate is a real 3-letter IATA code, known alias, or exact city name."""
    cand = str(candidate or "").strip()
    if not cand or len(cand) < 2:
        return False
    lower = cand.lower()
    if lower in _ROUTE_STOPWORDS:
        return False
    if len(cand) == 3 and cand.isalpha():
        upper = cand.upper()
        return any(
            a["code"] == upper
            for city_airports in airports_db.values()
            for a in city_airports
        )
    normalized = core.normalize_city(cand)
    if normalized in _ROUTE_STOPWORDS or len(normalized) < 3:
        return False
    if normalized in airports_db:
        return True
    # Allow accent-insensitive exact city match (e.g., "zurich" -> "zürich")
    import unicodedata
    def _strip_accents(s: str) -> str:
        return "".join(
            ch for ch in unicodedata.normalize("NFKD", s) if not unicodedata.combining(ch)
        )
    norm_ascii = _strip_accents(normalized)
    return any(_strip_accents(city_name) == norm_ascii for city_name in airports_db)


def _extract_route_from_text(text: str, airports_db: Dict[str, List[Dict[str, Any]]]) -> Tuple[Optional[str], Optional[str]]:
    origin, destination = None, None

    m = re.search(r"\bfrom\s+([^\n,]+?)\s+to\s+([^\n,]+)", text, flags=re.IGNORECASE)
    if m:
        cand_o = _clean_city_phrase(m.group(1))
        cand_d = _clean_city_phrase(m.group(2))
        if cand_o and cand_o.lower() not in _ROUTE_STOPWORDS:
            origin = cand_o
        if cand_d and cand_d.lower() not in _ROUTE_STOPWORDS:
            destination = cand_d
        if origin or destination:
            return origin, destination

    m_arrow = re.search(
        r"\b([A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF\s]{1,25}?)\s*(?:->|→|\bto\b)\s*([A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF\s]{1,25}?)(?=\s+(?:on|in|under|below|for|next|tomorrow|today|with|budget|is|are|does|do|include|\d)|[,\.\?!]|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m_arrow:
        left = _clean_city_phrase(m_arrow.group(1))
        right = _clean_city_phrase(m_arrow.group(2))
        for _ in range(3):
            left = re.sub(
                r"^(?:find|show|get|search|book|fly|flying|me|a|an|the|cheapest|fastest|affordable|flight|flights|best|direct|nonstop|between|recommended|does|which)\s+",
                "",
                left,
                flags=re.IGNORECASE,
            ).strip()
        if left and _matches_exact_airport_or_city(left, airports_db):
            origin = left
        if right and _matches_exact_airport_or_city(right, airports_db):
            destination = right
        if origin or destination:
            return origin, destination

    m_ar = re.search(r"من\s+([^\s]+(?:\s+[^\s]+)?)\s+(?:إلى|الى|ل)\s+([^\s]+(?:\s+[^\s]+)?)", text)
    if m_ar:
        return m_ar.group(1).strip(), m_ar.group(2).strip()

    # Single-city destination change when explicitly framed as changing destination
    m_dest = re.search(
        r"\b(?:fly to|flying to|change destination to|destination to|switch destination to|instead to|what about flying to|check flights to)\s+([A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF\s]{1,20}?)(?=\s+(?:on|under|instead|please)|[,\.\?!]|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m_dest:
        cand = _clean_city_phrase(m_dest.group(1))
        if cand and _matches_exact_airport_or_city(cand, airports_db):
            destination = cand

    # Single-city origin change when explicitly framed as changing departure city
    m_orig = re.search(
        r"\b(?:fly from|flying from|depart from|departing from|leave from|leaving from|change origin to|origin to|switch origin to|start from|from)\s+([A-Za-z\u0600-\u06FF][A-Za-z\u0600-\u06FF\s]{1,20}?)(?=\s+(?:instead|on|under|please)|[,\.\?!]|$)",
        text,
        flags=re.IGNORECASE,
    )
    if m_orig and not origin:
        # Only treat bare "from X" as an origin change when accompanied by "instead" or explicit verb
        matched_prefix = m_orig.group(0).lower()
        if (not matched_prefix.startswith("from ")) or ("instead" in text.lower()):
            cand = _clean_city_phrase(m_orig.group(1))
            if cand and _matches_exact_airport_or_city(cand, airports_db):
                origin = cand

    return origin, destination


def _parse_priority_and_filters(text: str) -> Tuple[Optional[str], Optional[int]]:
    lower = text.lower().strip()
    priority = None
    max_stops = None

    # Do NOT treat interrogative questions ("Is it direct or does it have stops?") as a hard max_stops=0 filter!
    is_direct_question = bool(
        re.search(r"\b(is it|is this|is the|are there|does it|does the|any|how many)\b.*\b(direct|non-?stop|stop|stops)\b", lower)
        or (lower.endswith("?") and re.search(r"\b(direct|non-?stop)\b", lower) and not re.search(r"\b(only|find|show|prefer|want|need|filter)\b", lower))
    )

    if not is_direct_question:
        if re.search(r"\b(direct|non-?stop|no stops|0 stops)\b", lower):
            max_stops = 0
            priority = "fewest_stops"
        elif re.search(r"\b(max(?:imum)?\s*1\s*stop|at most 1 stop|one stop only)\b", lower):
            max_stops = 1

    if re.search(r"\b(fastest|shortest|quickest|least time|less travel time|minimum duration|quick)\b", lower):
        priority = "fastest"
    elif re.search(r"\b(cheapest|lowest price|most affordable|affordable|budget-friendly|save money|lowest fare)\b", lower):
        priority = "cheapest"
    elif re.search(r"\b(fewest stops|least stops|minimum stops)\b", lower):
        priority = "fewest_stops"
    elif re.search(r"\b(best value|balanced|overall best|best overall)\b", lower):
        priority = "balanced"

    return priority, max_stops


def _detect_followup_question(text: str, has_offers: bool) -> bool:
    if not has_offers:
        return False
    lower = text.lower()
    followup_signals = [
        "baggage", "luggage", "bag", "checked", "carry-on", "carry on",
        "layover", "connection", "transit", "stopover", "stop", "stops", "wait time",
        "tax", "taxes", "base fare", "breakdown", "fare class", "cabin", "fare",
        "flight number", "aircraft", "airline", "carrier", "duration", "direct", "nonstop",
        "compare", "difference", "why", "explain", "recommend", "recommended", "which one",
        "option 1", "option 2", "option 3", "first one", "second one", "top pick",
        "cheapest one", "fastest one", "shortest one", "how long", "when does", "what time",
        "departure", "arrival", "within budget", "over budget", "budget", "details", "more about",
        "does it", "is it", "does the", "should i",
    ]
    return any(sig in lower for sig in followup_signals)


def _fallback_recommendation_summary(state: TravelState, summary: Dict[str, Any]) -> str:
    ranked = state.ranked_offers
    if not ranked:
        if state.offers and state.filtered_out_count > 0:
            return (
                f"Found {len(state.offers)} real flight offer(s) for {state.origin_code} -> {state.destination_code} "
                f"on {state.departure_date}, but none matched your active filters "
                f"(max stops: {state.max_stops if state.max_stops is not None else 'any'}). "
                "Ask me to include flights with stops or relax your airline filter to view all offers."
            )
        return (
            f"No flight offers were returned by the DRCT API for {state.origin_code} -> {state.destination_code} "
            f"on {state.departure_date}. Try another departure date or nearby city."
        )

    top = ranked[0]
    lines = [
        f"Found **{len(ranked)} flight option(s)** from **{state.origin_code}** to **{state.destination_code}** "
        f"on **{state.departure_date}**, ranked by **{PRIORITY_LABELS.get(state.priority, state.priority)}**.",
        "",
        f"**Top Recommendation — Option #1 ({top['airline']}, {', '.join(top['flight_numbers']) or 'Flight'}):** "
        f"{format_price(top['price'], top['currency'])} | {format_duration(top['duration_seconds'])} | "
        f"{'Direct' if top['stops'] == 0 else str(top['stops']) + ' stop(s)'}. "
        f"{top['recommendation_reason']}",
    ]

    cheapest = next((o for o in ranked if o["id"] == summary.get("cheapest_id")), None)
    fastest = next((o for o in ranked if o["id"] == summary.get("fastest_id")), None)
    if cheapest and fastest and cheapest["id"] != fastest["id"]:
        price_diff = fastest["price"] - cheapest["price"]
        time_saved = cheapest["duration_seconds"] - fastest["duration_seconds"]
        lines.append(
            f"\n**Key Trade-off:** The fastest option (**Option #{fastest['rank']}**, {format_duration(fastest['duration_seconds'])}) "
            f"saves **{format_duration(time_saved)}** compared to the lowest fare (**Option #{cheapest['rank']}**, "
            f"{format_price(cheapest['price'], cheapest['currency'])}) for an extra **{format_price(price_diff, fastest['currency'])}**."
        )

    if state.budget is not None:
        if state.budget_currency_mismatch:
            lines.append(
                f"\n*Note:* Returned offers are priced in **{top['currency']}**, while your budget was set in "
                f"**{state.budget_currency}**, so budget filtering was not enforced."
            )
        else:
            within = summary.get("within_budget_count", 0)
            lines.append(
                f"\n**Budget Check:** {within} of {len(ranked)} option(s) fit within your "
                f"**{format_price(state.budget, state.budget_currency)}** maximum budget."
            )

    lines.append(
        "\nAsk me any follow-up — for example about baggage, layovers, taxes, fastest vs. cheapest trade-offs, "
        "or a different date."
    )
    return "\n".join(lines)


def _select_referenced_offer(user_message: str, ranked: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Identify which ranked offer the user is referring to (defaults to Option #1, the recommended flight)."""
    lower = user_message.lower()
    m_opt = re.search(r"\boption\s*#?(\d+)\b", lower)
    if m_opt:
        idx = int(m_opt.group(1))
        for o in ranked:
            if o.get("rank") == idx:
                return o
    if "second" in lower and len(ranked) >= 2:
        return ranked[1]
    if "third" in lower and len(ranked) >= 3:
        return ranked[2]
    if any(k in lower for k in ("fastest", "shortest", "quickest")):
        return min(ranked, key=lambda o: (o["duration_seconds"], o["price"]))
    if any(k in lower for k in ("cheapest", "lowest")):
        return min(ranked, key=lambda o: (o["price"], o["duration_seconds"]))
    return ranked[0]


def _fallback_followup_answer(user_message: str, state: TravelState) -> str:
    ranked = state.ranked_offers
    if not ranked:
        if state.offers:
            return (
                f"There are **{len(state.offers)} loaded flight offer(s)** for **{state.origin_code} -> {state.destination_code}** "
                f"on **{state.departure_date}**, but none match your active filters "
                f"(max stops: {state.max_stops if state.max_stops is not None else 'any'}). "
                "Say *\"show all stops\"* or *\"clear stops filter\"* to view all offers."
            )
        return "There are no active flight results yet. Tell me your route and departure date to start a search."

    lower = user_message.lower()
    top = _select_referenced_offer(user_message, ranked)

    if any(k in lower for k in ("baggage", "luggage", "bag", "checked", "carry")):
        ask_all = any(k in lower for k in ("which flights", "which options", "all flights", "all options", "compare"))
        fnums = ", ".join(top.get("flight_numbers") or []) or "Flight"
        fare_label = f" ({top['fare_name']})" if top.get("fare_name") else ""
        offer_ref = (
            f"**Option #{top['rank']} ({top['airline']}, {fnums})** for "
            f"**{state.origin_code} -> {state.destination_code}** on **{state.departure_date}** "
            f"({format_price(top['price'], top['currency'])}{fare_label})"
        )

        if not ask_all:
            baggage_list = top.get("baggage") or []
            if not baggage_list:
                return (
                    f"Baggage details are **not available** in the DRCT API response for your recommended flight, "
                    f"{offer_ref}. Please check the airline's fare rules before booking."
                )
            if "checked" in lower:
                if top.get("checked_bag_included"):
                    return (
                        f"**Yes.** Your recommended flight — {offer_ref} — includes checked baggage. "
                        f"Returned baggage allowance: **{', '.join(baggage_list)}**."
                    )
                return (
                    f"**No checked baggage** is listed in the DRCT API response for your recommended flight — {offer_ref}. "
                    f"Returned baggage allowance: **{', '.join(baggage_list)}**."
                )
            if "carry" in lower:
                if top.get("carry_on_included"):
                    return (
                        f"**Yes.** Your recommended flight — {offer_ref} — includes carry-on baggage. "
                        f"Returned baggage allowance: **{', '.join(baggage_list)}**."
                    )
                return (
                    f"**No carry-on baggage** is listed in the DRCT API response for your recommended flight — {offer_ref}. "
                    f"Returned baggage allowance: **{', '.join(baggage_list)}**."
                )
            return (
                f"For your recommended flight — {offer_ref} — the returned baggage allowance is: "
                f"**{', '.join(baggage_list)}**."
            )

        lines = [
            f"Baggage allowances returned for **{state.origin_code} -> {state.destination_code}** ({state.departure_date}):"
        ]
        for o in ranked[:5]:
            bag_text = ", ".join(o["baggage"]) if o.get("baggage") else "Not available in API response"
            fare_text = f" ({o['fare_name']})" if o.get("fare_name") else ""
            lines.append(
                f"- **Option #{o['rank']} — {o['airline']}** ({format_price(o['price'], o['currency'])}){fare_text}: {bag_text}"
            )
        return "\n".join(lines)

    if any(k in lower for k in ("layover", "connection", "transit", "stopover", "stop", "wait")):
        lines = [
            f"Layover and stop details for **{state.origin_code} -> {state.destination_code}**:"
        ]
        for o in ranked[:5]:
            if o["stops"] == 0:
                lv_desc = "Direct flight (no layovers)"
            else:
                parts = [
                    f"{lv.get('airport_code') or 'Connection'} ({format_duration(lv.get('wait_seconds'))} wait)"
                    for lv in o.get("layovers", [])
                ]
                lv_desc = ", ".join(parts) if parts else f"{o['stops']} stop(s)"
            lines.append(
                f"- **Option #{o['rank']}** ({format_price(o['price'], o['currency'])}, {format_duration(o['duration_seconds'])} total): {lv_desc}"
            )
        return "\n".join(lines)

    if any(k in lower for k in ("tax", "taxes", "breakdown", "base fare", "fare")):
        lines = ["Price and fare breakdown from the returned DRCT offers:"]
        for o in ranked[:5]:
            details = []
            if o.get("base_fare") is not None:
                details.append(f"base fare {format_price(o['base_fare'], o['currency'])}")
            if o.get("taxes") is not None:
                details.append(f"taxes {format_price(o['taxes'], o['currency'])}")
            if o.get("fare_name"):
                details.append(f"fare class {o['fare_name']}")
            detail_str = ", ".join(details) if details else "breakdown not provided by API"
            lines.append(
                f"- **Option #{o['rank']} — {o['airline']}**: **{format_price(o['price'], o['currency'])}** ({detail_str})"
            )
        return "\n".join(lines)

    if any(k in lower for k in ("fastest", "shortest", "quickest")):
        fastest = min(ranked, key=lambda o: (o["duration_seconds"], o["price"]))
        return (
            f"The fastest returned flight is **Option #{fastest['rank']} ({fastest['airline']}, {', '.join(fastest['flight_numbers'])})** "
            f"at **{format_duration(fastest['duration_seconds'])}** total duration for **{format_price(fastest['price'], fastest['currency'])}**, "
            f"departing {fastest['departure_date']} {fastest['departure_time']} and arriving {fastest['arrival_date']} {fastest['arrival_time']}. "
            f"{fastest['recommendation_reason']}"
        )

    if any(k in lower for k in ("cheapest", "lowest", "affordable")):
        cheapest = min(ranked, key=lambda o: (o["price"], o["duration_seconds"]))
        return (
            f"The lowest-priced returned flight is **Option #{cheapest['rank']} ({cheapest['airline']}, {', '.join(cheapest['flight_numbers'])})** "
            f"at **{format_price(cheapest['price'], cheapest['currency'])}** with **{format_duration(cheapest['duration_seconds'])}** total travel time "
            f"and **{cheapest['stops']} stop(s)**. {cheapest['recommendation_reason']}"
        )

    if any(k in lower for k in ("what time", "depart", "arrive", "departure", "arrival", "schedule", "when does")):
        fnums = ", ".join(top.get("flight_numbers") or []) or "Flight"
        seg_lines = []
        for idx, s in enumerate(top.get("segments") or [], start=1):
            seg_lines.append(
                f"- **Segment {idx} ({s['airline']} {s['flight_number']}):** "
                f"{s['origin_code']} {s['departure_date']} {s['departure_time']} -> "
                f"{s['destination_code']} {s['arrival_date']} {s['arrival_time']}"
            )
        seg_block = ("\n" + "\n".join(seg_lines)) if seg_lines else ""
        return (
            f"Schedule for **Option #{top['rank']} ({top['airline']}, {fnums})** on **{state.origin_code} -> {state.destination_code}**:\n"
            f"- **Departure:** {top['departure_date']} at **{top['departure_time']}** ({top['origin']})\n"
            f"- **Arrival:** {top['arrival_date']} at **{top['arrival_time']}** ({top['destination']})\n"
            f"- **Total Duration:** {format_duration(top['duration_seconds'])} ({'Direct' if top['stops'] == 0 else str(top['stops']) + ' stop(s)'})"
            f"{seg_block}"
        )

    if any(k in lower for k in ("why", "explain", "recommend")):
        fnums = ", ".join(top.get("flight_numbers") or []) or "Flight"
        return (
            f"**Why Option #{top['rank']} ({top['airline']}, {fnums}) is recommended:**\n"
            f"- **Route & Date:** {state.origin_code} -> {state.destination_code} on {state.departure_date}\n"
            f"- **Price & Duration:** {format_price(top['price'], top['currency'])} | {format_duration(top['duration_seconds'])} | "
            f"{'Direct' if top['stops'] == 0 else str(top['stops']) + ' stop(s)'}\n"
            f"- **Ranking Basis ({PRIORITY_LABELS.get(state.priority, state.priority)}):** {top['recommendation_reason']}"
        )

    if any(k in lower for k in ("compare", "difference", " vs ", "versus", "top 2", "top two", "between")):
        if len(ranked) >= 2:
            a, b = ranked[0], ranked[1]
            p_diff = b["price"] - a["price"]
            d_diff = b["duration_seconds"] - a["duration_seconds"]
            return (
                f"**Comparison of Top 2 Options:**\n"
                f"- **Option #1 ({a['airline']})**: {format_price(a['price'], a['currency'])}, "
                f"{format_duration(a['duration_seconds'])}, {a['stops']} stop(s), departs {a['departure_time']}.\n"
                f"- **Option #2 ({b['airline']})**: {format_price(b['price'], b['currency'])}, "
                f"{format_duration(b['duration_seconds'])}, {b['stops']} stop(s), departs {b['departure_time']}.\n"
                f"- **Difference:** Option #2 is {format_price(abs(p_diff), a['currency'])} "
                f"{'more' if p_diff >= 0 else 'less'} and {format_duration(abs(d_diff))} "
                f"{'longer' if d_diff >= 0 else 'shorter'} than Option #1."
            )

    return (
        f"Based on the {len(ranked)} current offers for **{state.origin_code} -> {state.destination_code}** on **{state.departure_date}**, "
        f"**Option #1 ({top['airline']})** leads under **{PRIORITY_LABELS.get(state.priority, state.priority)}** at "
        f"**{format_price(top['price'], top['currency'])}** and **{format_duration(top['duration_seconds'])}**. "
        f"{top['recommendation_reason']}"
    )


# =============================================================================
# GENUINE TOOL-CALLING AI TRAVEL AGENT ORCHESTRATOR
# =============================================================================

class FlightWiseAssistant:
    """Autonomous tool-calling travel agent using Ollama /api/chat + honest deterministic fallback."""

    def __init__(
        self,
        airports_db: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        search_fn: Optional[Callable[[str, str, str], Dict[str, Any]]] = None,
        chat_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        use_llm: bool = True,
        ollama_status: Optional[Dict[str, Any]] = None,
        engine_status: Optional[Dict[str, Any]] = None,
    ):
        self.airports_db = airports_db if airports_db is not None else core.load_airports()
        self.search_fn = search_fn or core.search_flights
        self.custom_chat_fn = chat_fn
        self.use_llm = use_llm

        if engine_status is not None:
            self.engine_status = engine_status
        elif ollama_status is not None:
            # Backward compatibility with callers passing ollama_status
            self.engine_status = {
                "available": bool(ollama_status.get("available")),
                "provider": ollama_status.get("provider") or ("ollama" if ollama_status.get("available") else "fallback"),
                "provider_label": ollama_status.get("provider_label") or ("Local Ollama" if ollama_status.get("available") else "Rule-Based Fallback"),
                "model": ollama_status.get("model"),
                "base_url": ollama_status.get("base_url"),
                "reason": ollama_status.get("reason", ""),
            }
        elif use_llm:
            self.engine_status = core.detect_llm_engine()
        else:
            self.engine_status = {
                "available": False,
                "provider": "fallback",
                "provider_label": "Rule-Based Fallback",
                "model": None,
                "base_url": None,
                "reason": "LLM disabled",
            }
        self.ollama_status = self.engine_status

    @property
    def llm_available(self) -> bool:
        return bool(self.use_llm and self.engine_status.get("available") and self.engine_status.get("model"))

    @property
    def llm_model(self) -> Optional[str]:
        return self.engine_status.get("model") if self.llm_available else None

    @property
    def llm_provider(self) -> str:
        return str(self.engine_status.get("provider") or "fallback")

    def _call_llm_chat(self, messages: List[Dict[str, Any]], model: str) -> Dict[str, Any]:
        if self.custom_chat_fn is not None:
            return self.custom_chat_fn(
                messages=messages,
                tools=AGENT_TOOLS,
                model=model,
                timeout=45,
                think=False,
            )
        if self.llm_provider == "ollama":
            return core.chat_with_ollama(
                messages=messages,
                tools=AGENT_TOOLS,
                model=model,
                timeout=45,
                think=False,
            )
        if self.llm_provider == "gemini":
            return core.chat_with_gemini(
                messages=messages,
                tools=AGENT_TOOLS,
                model=model,
                base_url=self.engine_status.get("base_url"),
                timeout=45,
            )
        return core.chat_with_openai_compatible(
            messages=messages,
            tools=AGENT_TOOLS,
            model=model,
            provider=self.llm_provider,
            base_url=self.engine_status.get("base_url"),
            timeout=45,
        )

    def handle_message(
        self,
        user_message: str,
        state: TravelState,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> AssistantReply:
        history = history or []
        state.last_error = None

        # Capture any explicit trip hints passively so partial slots stay visible during clarification
        self._capture_passive_context(user_message, state)

        if self.llm_available and self.llm_model:
            llm_reply = self._run_native_tool_agent(user_message, state, history, self.llm_model)
            if llm_reply is not None:
                return llm_reply

        # Honest deterministic fallback when Ollama is offline or unavailable
        return self._run_rule_based_fallback(user_message, state)

    def _resolve_code_or_none(self, query: Optional[str]) -> Optional[str]:
        if not query:
            return None
        matches = tool_lookup_airports(query, self.airports_db)
        return matches[0]["code"] if matches else None

    def _capture_passive_context(self, user_message: str, state: TravelState):
        """Non-destructively remember explicit city/budget/date/priority clues without clobbering active search memory."""
        origin, dest = _extract_route_from_text(user_message, self.airports_db)
        if origin and not state.origin_query:
            state.origin_query = origin
        if dest and not state.destination_query:
            state.destination_query = dest
        dep_date = _parse_date_from_text(user_message)
        if dep_date and not state.departure_date:
            state.departure_date = dep_date
        budget, curr = _parse_budget_from_text(user_message)
        if budget is not None:
            state.budget = budget
        if curr:
            state.budget_currency = curr
        priority, max_stops = _parse_priority_and_filters(user_message)
        if priority in PRIORITY_LABELS and not state.offers:
            state.priority = priority
        if max_stops is not None and not state.offers:
            state.max_stops = max_stops

    # -------------------------------------------------------------------------
    # NATIVE MULTI-STEP TOOL-CALLING AGENT LOOP (OLLAMA / CLOUD LLM)
    # -------------------------------------------------------------------------

    def _build_system_prompt(self, state: TravelState) -> str:
        top_offer_summary = None
        if state.ranked_offers:
            top = state.ranked_offers[0]
            top_offer_summary = {
                "option_rank": top.get("rank"),
                "airline": top.get("airline"),
                "flight_numbers": top.get("flight_numbers", []),
                "price": format_price(top.get("price"), top.get("currency", "EUR")),
                "duration": format_duration(top.get("duration_seconds")),
                "stops": top.get("stops"),
                "baggage": top.get("baggage", []),
                "checked_bag_included": top.get("checked_bag_included"),
            }
        memory = {
            "today": date.today().isoformat(),
            "known_origin": f"{state.origin_query or ''} ({state.origin_code or 'unresolved'})".strip(),
            "known_destination": f"{state.destination_query or ''} ({state.destination_code or 'unresolved'})".strip(),
            "known_departure_date": state.departure_date,
            "known_budget": f"{state.budget} {state.budget_currency}" if state.budget is not None else None,
            "active_priority": state.priority,
            "max_stops": state.max_stops,
            "loaded_route": (
                f"{state.last_search_key[0]} -> {state.last_search_key[1]} on {state.last_search_key[2]}"
                if state.last_search_key else None
            ),
            "loaded_offer_count": len(state.offers),
            "top_recommended_offer": top_offer_summary,
        }
        return (
            "You are FlightWise AI, an autonomous, tool-using travel assistant.\n"
            "You help travelers find, compare, and understand real flights using your tools.\n\n"
            f"Current session memory:\n{json.dumps(memory, indent=2)}\n\n"
            "AGENT WORKFLOW RULES:\n"
            "1. When the user wants flights for a city pair, call `lookup_airports` for each unresolved city first to obtain 3-letter IATA codes.\n"
            "2. Never guess a missing origin, destination, or departure date. HOWEVER, if `known_departure_date` is ALREADY set or `loaded_offer_count > 0`, NEVER ask the user for the departure date again.\n"
            "3. Once you have origin_code, destination_code, and a valid future YYYY-MM-DD departure_date, call `search_flights`.\n"
            "4. After `search_flights` succeeds, if the user specified a budget, priority (affordable/cheapest, fastest/shortest, direct/fewest_stops, balanced), or stop/airline preference, call `rank_and_compare_flights`.\n"
            "5. For follow-up questions about already-loaded offers (baggage, layovers, taxes, flight numbers, comparing options, or questions about the recommended flight), call `inspect_current_offers` — do NOT call `search_flights` again unless the route or date changed.\n"
            "6. If the user changes priority, budget, or stops on the loaded offers (e.g., 'show fastest instead' or 'under €580'), call `rank_and_compare_flights` — do NOT call `search_flights` again.\n"
            "7. If the user changes origin, destination, or departure date, call `lookup_airports` (if new city) and `search_flights` for the new trip.\n"
            "8. CRITICAL GROUNDING: Cite ONLY real airlines, flight numbers, prices, currencies, durations, stops, layovers, and baggage returned by your tools. If baggage or another field is not present in the tool output, state clearly that it is unavailable rather than guessing.\n"
            "9. Keep your final response clear, structured, helpful, and free of emojis. Always explain WHY your top recommendation suits the user's request and highlight key trade-offs (e.g., cheapest vs. fastest)."
        )

    def _run_native_tool_agent(
        self,
        user_message: str,
        state: TravelState,
        history: List[Dict[str, Any]],
        model: str,
    ) -> Optional[AssistantReply]:
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(state)}
        ]
        # Include recent conversational turns (skip initial welcome boilerplate if no user turns yet)
        recent_history = [
            {"role": m["role"], "content": str(m.get("content", ""))[:1200]}
            for m in history[-8:]
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]
        messages.extend(recent_history)
        messages.append({"role": "user", "content": user_message})

        tool_trace: List[ToolCallRecord] = []
        seen_calls: set = set()
        did_search = False
        intent = "conversation"
        final_content = ""
        nudged_for_tool = False
        active_model = model

        for step in range(1, MAX_AGENT_STEPS + 1):
            try:
                response_msg = self._call_llm_chat(messages=messages, model=active_model)
            except core.LLMAPIError as exc:
                code_str = f"HTTP {exc.status_code}" if exc.status_code else (exc.error_status or "error")
                state.last_llm_error = f"{exc.provider} {code_str}"
                state.last_llm_error_detail = str(exc)
                return None
            except Exception as exc:
                # Record a safe, secret-free diagnostic reason and fall back honestly
                state.last_llm_error = f"{self.llm_provider} unavailable ({type(exc).__name__})"
                state.last_llm_error_detail = f"{self.llm_provider} failed with {type(exc).__name__}."
                return None

            if not isinstance(response_msg, dict):
                return None

            if response_msg.get("_model_used"):
                active_model = str(response_msg["_model_used"])
                self.engine_status["model"] = active_model

            tool_calls = response_msg.get("tool_calls") or []
            content = str(response_msg.get("content") or "").strip()

            if not tool_calls:
                # Anti-hallucination guardrail: if real offers are already loaded and the model
                # answered a flight/ranking/follow-up turn without calling ANY tool first,
                # prompt it once to call rank_and_compare_flights or inspect_current_offers.
                if state.offers and not tool_trace and not nudged_for_tool:
                    nudged_for_tool = True
                    asst_turn = {"role": "assistant", "content": content}
                    if response_msg.get("_gemini_parts"):
                        asst_turn["_gemini_parts"] = response_msg["_gemini_parts"]
                    messages.append(asst_turn)
                    messages.append({
                        "role": "user",
                        "content": (
                            "Important: You must call `rank_and_compare_flights` (to re-rank/filter by fastest, "
                            "cheapest, fewest_stops, budget, or stops) or `inspect_current_offers` (to answer "
                            "questions about the loaded flights) BEFORE replying. Do not invent any airlines, "
                            "flight numbers, times, or prices."
                        ),
                    })
                    continue
                final_content = content
                break

            # Ensure every tool_call carries a consistent non-empty id for both Ollama & Gemini/OpenAI
            normalized_tcs = []
            for tc_idx, tc in enumerate(tool_calls):
                if isinstance(tc, dict):
                    tc_copy = dict(tc)
                    if not tc_copy.get("id"):
                        tc_copy["id"] = f"call_{step}_{tc_idx}"
                    normalized_tcs.append(tc_copy)

            asst_msg_entry = {
                "role": "assistant",
                "content": content,
                "tool_calls": normalized_tcs,
            }
            if response_msg.get("_gemini_parts"):
                asst_msg_entry["_gemini_parts"] = response_msg["_gemini_parts"]
            messages.append(asst_msg_entry)

            for tc_idx, tc in enumerate(normalized_tcs):
                fn = tc.get("function") if isinstance(tc, dict) else {}
                tool_call_id = tc.get("id") or f"call_{step}_{tc_idx}"
                tool_name = str((fn or {}).get("name") or "").strip()
                raw_args = (fn or {}).get("arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raw_args = {}
                if not isinstance(raw_args, dict):
                    raw_args = {}

                call_sig = (tool_name, json.dumps(raw_args, sort_keys=True))
                if call_sig in seen_calls:
                    tool_result = {
                        "note": "This exact tool call was already executed in this turn. Use the previous result to answer the user."
                    }
                else:
                    seen_calls.add(call_sig)
                    tool_result, record, searched_now = self._dispatch_tool(
                        tool_name=tool_name,
                        arguments=raw_args,
                        state=state,
                        step=step,
                    )
                    tool_trace.append(record)
                    if searched_now:
                        did_search = True
                    if tool_name == "search_flights":
                        intent = "search_flights"
                    elif tool_name == "rank_and_compare_flights" and intent != "search_flights":
                        intent = "filter_or_rerank"
                    elif tool_name == "inspect_current_offers" and intent == "conversation":
                        intent = "followup_qa"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "name": tool_name,
                    "content": json.dumps(tool_result, ensure_ascii=False),
                })

        if not final_content:
            # If the loop hit MAX_AGENT_STEPS after executing real tools, synthesize cleanly
            if state.last_error:
                final_content = (
                    f"I could not complete the flight search: {state.last_error['message']}"
                )
            elif state.ranked_offers:
                final_content = _fallback_recommendation_summary(state, self._current_summary(state))
            else:
                return None

        needs_clarification = (not tool_trace and not state.offers) or (
            not state.offers and not state.last_error and intent == "conversation"
        )

        state.last_llm_error = None
        state.last_llm_error_detail = None
        provider_label = self.engine_status.get("provider_label") or "Native Tools"
        return AssistantReply(
            message=final_content,
            mode_used="llm",
            mode_label=f"AI Agent ({active_model} · {provider_label})",
            intent="clarify" if needs_clarification else intent,
            tool_trace=tool_trace,
            error=state.last_error,
            did_search=did_search,
            needs_clarification=needs_clarification,
        )

    def _dispatch_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        state: TravelState,
        step: int,
    ) -> Tuple[Dict[str, Any], ToolCallRecord, bool]:
        """Execute a single tool requested by the LLM against real project functions."""
        if tool_name == "lookup_airports":
            query = str(arguments.get("query") or "").strip()
            matches = tool_lookup_airports(query, self.airports_db)
            top_matches = [
                {
                    "code": m["code"],
                    "name": m["name"],
                    "city": m.get("city", ""),
                    "country": m.get("country", ""),
                    "type": m.get("type", ""),
                }
                for m in matches[:5]
            ]
            if top_matches:
                # Update known origin/destination name/code if matching query
                if state.origin_query and query.lower() == state.origin_query.lower():
                    state.origin_code = top_matches[0]["code"]
                    state.origin_name = top_matches[0]["name"]
                elif state.destination_query and query.lower() == state.destination_query.lower():
                    state.destination_code = top_matches[0]["code"]
                    state.destination_name = top_matches[0]["name"]

                summary = f"Resolved '{query}' -> {top_matches[0]['code']} ({top_matches[0]['name']})"
                return (
                    {"query": query, "matches": top_matches},
                    ToolCallRecord(tool=tool_name, arguments={"query": query}, status="success", summary=summary, step=step),
                    False,
                )
            return (
                {"query": query, "matches": [], "message": f"No scheduled airport found for '{query}'."},
                ToolCallRecord(
                    tool=tool_name,
                    arguments={"query": query},
                    status="empty",
                    summary=f"No scheduled airport found for '{query}'",
                    step=step,
                ),
                False,
            )

        if tool_name == "search_flights":
            origin_code = str(arguments.get("origin_code") or "").strip().upper()
            dest_code = str(arguments.get("destination_code") or "").strip().upper()
            dep_date = str(arguments.get("departure_date") or "").strip()

            # Resolve city names defensively if the model passed a city name instead of 3-letter IATA
            if len(origin_code) != 3 or not origin_code.isalpha():
                m = tool_lookup_airports(origin_code, self.airports_db)
                if m:
                    origin_code = m[0]["code"]
            if len(dest_code) != 3 or not dest_code.isalpha():
                m = tool_lookup_airports(dest_code, self.airports_db)
                if m:
                    dest_code = m[0]["code"]

            # Guardrail: prevent LLM from guessing today's date when user never provided a date
            if not state.departure_date and dep_date == date.today().isoformat():
                err_msg = (
                    "The user has not provided a departure date yet. "
                    "Do not guess today's date; ask the user for their preferred departure date (YYYY-MM-DD)."
                )
                return (
                    {"error": err_msg, "category": "missing_date"},
                    ToolCallRecord(
                        tool=tool_name,
                        arguments=arguments,
                        status="clarification_needed",
                        summary="Blocked guessed date — awaiting user's departure date.",
                        step=step,
                    ),
                    False,
                )

            # Validate date
            try:
                parsed_d = date.fromisoformat(dep_date[:10])
                dep_date = parsed_d.isoformat()
            except ValueError:
                err_msg = f"Invalid departure_date '{dep_date}'. Must be YYYY-MM-DD."
                return (
                    {"error": err_msg, "category": "validation_error"},
                    ToolCallRecord(tool=tool_name, arguments=arguments, status="error", summary=err_msg, step=step),
                    False,
                )

            if parsed_d < date.today():
                err_msg = f"Departure date {dep_date} is in the past. Ask the user for today or a future date."
                return (
                    {"error": err_msg, "category": "validation_error"},
                    ToolCallRecord(tool=tool_name, arguments=arguments, status="error", summary=err_msg, step=step),
                    False,
                )

            if origin_code == dest_code:
                err_msg = f"Origin and destination airport codes cannot both be {origin_code}."
                return (
                    {"error": err_msg, "category": "validation_error"},
                    ToolCallRecord(tool=tool_name, arguments=arguments, status="error", summary=err_msg, step=step),
                    False,
                )

            # Populate state metadata from airports DB
            o_matches = tool_lookup_airports(origin_code, self.airports_db)
            d_matches = tool_lookup_airports(dest_code, self.airports_db)
            state.origin_code = origin_code
            state.origin_name = o_matches[0]["name"] if o_matches else origin_code
            state.origin_query = o_matches[0].get("city") or state.origin_query or origin_code
            state.destination_code = dest_code
            state.destination_name = d_matches[0]["name"] if d_matches else dest_code
            state.destination_query = d_matches[0].get("city") or state.destination_query or dest_code
            state.departure_date = dep_date

            search_key = (origin_code, dest_code, dep_date)
            if state.last_search_key == search_key and state.offers:
                rank_res = tool_compare_and_rank_flights(
                    state.offers,
                    priority=state.priority,
                    budget=state.budget,
                    budget_currency=state.budget_currency,
                    max_stops=state.max_stops,
                    preferred_airline=state.preferred_airline,
                )
                state.ranked_offers = rank_res["ranked_offers"]
                return (
                    {
                        "cached": True,
                        "route": f"{origin_code} -> {dest_code}",
                        "departure_date": dep_date,
                        "summary": rank_res["summary"],
                        "top_offers": _build_offers_digest(state.ranked_offers, limit=5),
                    },
                    ToolCallRecord(
                        tool=tool_name,
                        arguments={"origin_code": origin_code, "destination_code": dest_code, "departure_date": dep_date},
                        status="cached",
                        summary=f"Reused {len(state.offers)} cached offer(s) for {origin_code} -> {dest_code} ({dep_date})",
                        step=step,
                    ),
                    False,
                )

            try:
                raw_data = self.search_fn(origin_code, dest_code, dep_date)
                offers, rejected = core.parse_flight_offers(raw_data)
                state.raw_data = raw_data
                state.offers = offers
                state.rejected_count = rejected
                state.last_search_key = search_key
                state.last_error = None

                rank_res = tool_compare_and_rank_flights(
                    offers,
                    priority=state.priority,
                    budget=state.budget,
                    budget_currency=state.budget_currency,
                    max_stops=state.max_stops,
                    preferred_airline=state.preferred_airline,
                )
                state.ranked_offers = rank_res["ranked_offers"]
                state.filtered_out_count = rank_res["filtered_out_count"]
                state.budget_currency_mismatch = rank_res["budget_currency_mismatch"]

                summary = (
                    f"Retrieved {len(offers)} real offer(s) for {origin_code} -> {dest_code} on {dep_date}"
                    + (f" ({rejected} invalid connection(s) excluded)" if rejected else "")
                )
                return (
                    {
                        "cached": False,
                        "route": f"{origin_code} -> {dest_code}",
                        "departure_date": dep_date,
                        "offer_count": len(offers),
                        "rejected_invalid_connections": rejected,
                        "summary": rank_res["summary"],
                        "top_offers": _build_offers_digest(state.ranked_offers, limit=5),
                    },
                    ToolCallRecord(
                        tool=tool_name,
                        arguments={"origin_code": origin_code, "destination_code": dest_code, "departure_date": dep_date},
                        status="success",
                        summary=summary,
                        step=step,
                    ),
                    True,
                )
            except core.FlightSearchError as exc:
                err_payload = {
                    "category": exc.category,
                    "message": str(exc),
                    "details": exc.details,
                }
                state.last_error = err_payload
                return (
                    {"error": str(exc), "category": exc.category},
                    ToolCallRecord(
                        tool=tool_name,
                        arguments={"origin_code": origin_code, "destination_code": dest_code, "departure_date": dep_date},
                        status="error",
                        summary=f"{exc.category}: {exc}",
                        step=step,
                    ),
                    False,
                )
            except Exception as exc:
                err_payload = {
                    "category": "unexpected_error",
                    "message": f"Unexpected flight search error: {type(exc).__name__}",
                    "details": str(exc),
                }
                state.last_error = err_payload
                return (
                    {"error": err_payload["message"], "category": "unexpected_error"},
                    ToolCallRecord(
                        tool=tool_name,
                        arguments={"origin_code": origin_code, "destination_code": dest_code, "departure_date": dep_date},
                        status="error",
                        summary=f"unexpected_error: {type(exc).__name__}",
                        step=step,
                    ),
                    False,
                )

        if tool_name == "rank_and_compare_flights":
            if not state.offers:
                return (
                    {"error": "No flight offers are currently loaded. Call search_flights first."},
                    ToolCallRecord(
                        tool=tool_name,
                        arguments=arguments,
                        status="empty",
                        summary="No offers loaded yet to rank.",
                        step=step,
                    ),
                    False,
                )

            priority = str(arguments.get("priority") or state.priority or "balanced").lower()
            if priority not in PRIORITY_LABELS:
                priority = "balanced"
            state.priority = priority

            if arguments.get("max_budget") is not None:
                try:
                    b_val = float(arguments["max_budget"])
                    state.budget = b_val if b_val > 0 else None
                except (TypeError, ValueError):
                    pass

            if arguments.get("budget_currency"):
                state.budget_currency = str(arguments["budget_currency"]).upper()

            if "max_stops" in arguments:
                if arguments["max_stops"] is None:
                    state.max_stops = None
                else:
                    try:
                        state.max_stops = max(0, int(arguments["max_stops"]))
                    except (TypeError, ValueError):
                        pass

            if "preferred_airline" in arguments:
                pref = arguments.get("preferred_airline")
                state.preferred_airline = str(pref).strip() if pref else None

            rank_res = tool_compare_and_rank_flights(
                state.offers,
                priority=state.priority,
                budget=state.budget,
                budget_currency=state.budget_currency,
                max_stops=state.max_stops,
                preferred_airline=state.preferred_airline,
            )
            state.ranked_offers = rank_res["ranked_offers"]
            state.filtered_out_count = rank_res["filtered_out_count"]
            state.budget_currency_mismatch = rank_res["budget_currency_mismatch"]

            summary = (
                f"Ranked {len(state.ranked_offers)} offer(s) by {PRIORITY_LABELS[state.priority]}"
                + (f" (budget <= {format_price(state.budget, state.budget_currency)})" if state.budget is not None else "")
            )
            return (
                {
                    "priority": state.priority,
                    "budget": state.budget,
                    "budget_currency": state.budget_currency,
                    "budget_currency_mismatch": state.budget_currency_mismatch,
                    "filtered_out_count": state.filtered_out_count,
                    "summary": rank_res["summary"],
                    "ranked_offers": _build_offers_digest(state.ranked_offers, limit=5),
                },
                ToolCallRecord(
                    tool=tool_name,
                    arguments={
                        "priority": state.priority,
                        "max_budget": state.budget,
                        "budget_currency": state.budget_currency,
                        "max_stops": state.max_stops,
                    },
                    status="success",
                    summary=summary,
                    step=step,
                ),
                False,
            )

        if tool_name == "inspect_current_offers":
            if not state.ranked_offers:
                return (
                    {"error": "No flight offers are currently loaded to inspect."},
                    ToolCallRecord(
                        tool=tool_name,
                        arguments=arguments,
                        status="empty",
                        summary="No loaded offers to inspect.",
                        step=step,
                    ),
                    False,
                )

            focus = str(arguments.get("detail_focus") or "all")
            raw_ranks = arguments.get("offer_ranks")
            ranks = None
            if isinstance(raw_ranks, list):
                ranks = [int(r) for r in raw_ranks if str(r).isdigit()]

            digest = _build_offers_digest(state.ranked_offers, limit=6, offer_ranks=ranks)
            summary = f"Inspected {len(digest)} loaded offer(s) (focus: {focus}) without re-calling DRCT API."
            return (
                {
                    "route": f"{state.origin_code} -> {state.destination_code}",
                    "departure_date": state.departure_date,
                    "active_priority": state.priority,
                    "detail_focus": focus,
                    "total_loaded_offers": len(state.ranked_offers),
                    "offers": digest,
                },
                ToolCallRecord(
                    tool=tool_name,
                    arguments={"detail_focus": focus, "offer_ranks": ranks},
                    status="success",
                    summary=summary,
                    step=step,
                ),
                False,
            )

        return (
            {"error": f"Unknown tool '{tool_name}'."},
            ToolCallRecord(
                tool=tool_name or "unknown",
                arguments=arguments,
                status="error",
                summary=f"Unknown tool requested: {tool_name}",
                step=step,
            ),
            False,
        )

    # -------------------------------------------------------------------------
    # HONEST RULE-BASED FALLBACK (ONLY WHEN OLLAMA IS OFFLINE / UNAVAILABLE)
    # -------------------------------------------------------------------------

    def _run_rule_based_fallback(
        self,
        user_message: str,
        state: TravelState,
    ) -> AssistantReply:
        tool_trace: List[ToolCallRecord] = []
        origin, destination = _extract_route_from_text(user_message, self.airports_db)
        dep_date = _parse_date_from_text(user_message)
        budget, budget_curr = _parse_budget_from_text(user_message)
        priority, max_stops = _parse_priority_and_filters(user_message)

        lower = user_message.lower()
        clear_stops = bool(re.search(r"\b(any stops|all stops|include stops|clear stops)\b", lower))
        clear_budget = bool(re.search(r"\b(no budget|any budget|remove budget|ignore budget)\b", lower))

        route_or_date_changed = False
        if origin:
            new_o_code = self._resolve_code_or_none(origin)
            same_origin = bool(
                (new_o_code and state.origin_code and new_o_code == state.origin_code)
                or (state.origin_query and origin.lower() == state.origin_query.lower())
            )
            if not same_origin:
                state.origin_query = origin
                state.origin_code = None
                state.origin_name = None
                route_or_date_changed = True
        if destination:
            new_d_code = self._resolve_code_or_none(destination)
            same_dest = bool(
                (new_d_code and state.destination_code and new_d_code == state.destination_code)
                or (state.destination_query and destination.lower() == state.destination_query.lower())
            )
            if not same_dest:
                state.destination_query = destination
                state.destination_code = None
                state.destination_name = None
                route_or_date_changed = True
        if dep_date and dep_date != state.departure_date:
            state.departure_date = dep_date
            route_or_date_changed = True

        if clear_budget:
            state.budget = None
        elif budget is not None:
            state.budget = float(budget)
        if budget_curr:
            state.budget_currency = budget_curr
        if priority in PRIORITY_LABELS:
            state.priority = priority
        if clear_stops:
            state.max_stops = None
        elif max_stops is not None:
            state.max_stops = max_stops

        has_offers = bool(state.offers)
        is_followup = _detect_followup_question(user_message, has_offers)
        pref_changed = bool(budget is not None or priority is not None or max_stops is not None or clear_stops or clear_budget)

        # When real offers are already loaded and route/date did NOT change, NEVER lose context
        # or ask for departure date again: either re-rank/filter or answer the follow-up directly.
        if has_offers and not route_or_date_changed:
            wants_rerank = pref_changed and (
                not is_followup
                or any(k in lower for k in ("show", "sort", "rank", "filter", "only", "switch", "under", "below", "instead"))
            )
            if wants_rerank:
                _, rec, _ = self._dispatch_tool(
                    "rank_and_compare_flights",
                    {
                        "priority": state.priority,
                        "max_budget": state.budget,
                        "budget_currency": state.budget_currency,
                        "max_stops": state.max_stops,
                    },
                    state,
                    step=1,
                )
                tool_trace.append(rec)
                return AssistantReply(
                    message=_fallback_recommendation_summary(state, self._current_summary(state)),
                    mode_used="fallback",
                    mode_label="Rule-Based Fallback",
                    intent="filter_or_rerank",
                    tool_trace=tool_trace,
                    did_search=False,
                )

            _, rec, _ = self._dispatch_tool(
                "inspect_current_offers",
                {"detail_focus": "baggage" if any(k in lower for k in ("baggage", "luggage", "bag", "checked", "carry")) else "all"},
                state,
                step=1,
            )
            tool_trace.append(rec)
            return AssistantReply(
                message=_fallback_followup_answer(user_message, state),
                mode_used="fallback",
                mode_label="Rule-Based Fallback",
                intent="followup_qa",
                tool_trace=tool_trace,
                did_search=False,
            )

        # Search flow: clarify missing required details first
        missing = []
        if not state.origin_query:
            missing.append("departure city")
        if not state.destination_query:
            missing.append("destination city")
        if not state.departure_date:
            missing.append("departure date (e.g., 2027-01-15)")

        if missing:
            known = []
            if state.origin_query:
                known.append(f"from **{state.origin_query}**")
            if state.destination_query:
                known.append(f"to **{state.destination_query}**")
            if state.departure_date:
                known.append(f"on **{state.departure_date}**")
            if state.budget is not None:
                known.append(f"under **{format_price(state.budget, state.budget_currency)}**")
            prefix = f"Got it — I have {', '.join(known)}. " if known else ""
            return AssistantReply(
                message=f"{prefix}Please share your **{', '.join(missing)}** so I can search live flight offers.",
                mode_used="fallback",
                mode_label="Rule-Based Fallback",
                intent="clarify",
                tool_trace=tool_trace,
                needs_clarification=True,
            )

        # Step 1 & 2: lookup airports
        o_res, o_rec, _ = self._dispatch_tool("lookup_airports", {"query": state.origin_query}, state, step=1)
        tool_trace.append(o_rec)
        if not o_res.get("matches"):
            return AssistantReply(
                message=f"I couldn't find a scheduled airport for **{state.origin_query}**. Try an English city name or 3-letter IATA code.",
                mode_used="fallback",
                mode_label="Rule-Based Fallback",
                intent="clarify",
                tool_trace=tool_trace,
                needs_clarification=True,
            )

        d_res, d_rec, _ = self._dispatch_tool("lookup_airports", {"query": state.destination_query}, state, step=2)
        tool_trace.append(d_rec)
        if not d_res.get("matches"):
            return AssistantReply(
                message=f"I couldn't find a scheduled airport for **{state.destination_query}**. Try an English city name or 3-letter IATA code.",
                mode_used="fallback",
                mode_label="Rule-Based Fallback",
                intent="clarify",
                tool_trace=tool_trace,
                needs_clarification=True,
            )

        o_code = o_res["matches"][0]["code"]
        d_code = d_res["matches"][0]["code"]

        # Step 3: search flights
        s_res, s_rec, did_search = self._dispatch_tool(
            "search_flights",
            {"origin_code": o_code, "destination_code": d_code, "departure_date": state.departure_date},
            state,
            step=3,
        )
        tool_trace.append(s_rec)
        if s_res.get("error"):
            return AssistantReply(
                message=f"I could not complete the flight search for **{o_code} -> {d_code}** on **{state.departure_date}**: {s_res['error']}",
                mode_used="fallback",
                mode_label="Rule-Based Fallback",
                intent="search_flights",
                tool_trace=tool_trace,
                error=state.last_error,
                did_search=False,
            )

        # Step 4: rank & compare
        r_res, r_rec, _ = self._dispatch_tool(
            "rank_and_compare_flights",
            {
                "priority": state.priority,
                "max_budget": state.budget,
                "budget_currency": state.budget_currency,
                "max_stops": state.max_stops,
            },
            state,
            step=4,
        )
        tool_trace.append(r_rec)
        return AssistantReply(
            message=_fallback_recommendation_summary(state, r_res.get("summary") or {}),
            mode_used="fallback",
            mode_label="Rule-Based Fallback",
            intent="search_flights",
            tool_trace=tool_trace,
            did_search=did_search,
        )

    def _current_summary(self, state: TravelState) -> Dict[str, Any]:
        if not state.ranked_offers:
            return {}
        prices = [o["price"] for o in state.ranked_offers]
        durs = [o["duration_seconds"] for o in state.ranked_offers if o.get("duration_seconds", 0) > 0]
        cheapest_id = min(state.ranked_offers, key=lambda o: (o["price"], o["duration_seconds"]))["id"]
        fastest_id = min(state.ranked_offers, key=lambda o: (o["duration_seconds"], o["price"]))["id"]
        within = (
            sum(1 for o in state.ranked_offers if o.get("within_budget") is True)
            if state.budget is not None and not state.budget_currency_mismatch
            else None
        )
        return {
            "total_offers": len(state.offers),
            "matching_offers": len(state.ranked_offers),
            "within_budget_count": within,
            "min_price": min(prices),
            "max_price": max(prices),
            "min_duration_seconds": min(durs) if durs else 0,
            "currency": state.ranked_offers[0]["currency"],
            "cheapest_id": cheapest_id,
            "fastest_id": fastest_id,
        }
