import csv
import json
import os
import re
import urllib.request
import urllib.error
from datetime import date
from pathlib import Path

MODEL = "gemma4:e2b"
OLLAMA_URL = "http://localhost:11434/api/generate"
DRCT_URL = "https://sandbox-api.drct.aero/offers_search"
AIRPORTS_FILE = Path(__file__).resolve().parent / "airports.csv"


CITY_ALIASES = {
    "baghdad": "baghdad",
    "بغداد": "baghdad",
    "istanbul": "istanbul",
    "اسطنبول": "istanbul",
    "إسطنبول": "istanbul",
    "zurich": "zurich",
    "زيورخ": "zurich",
    "switzerland": "zurich",
    "سويسرا": "zurich",
    "dubai": "dubai",
    "دبي": "dubai",
    "doha": "doha",
    "الدوحة": "doha",
    "erbil": "erbil",
    "اربيل": "erbil",
    "أربيل": "erbil",
    "basra": "basra",
    "البصرة": "basra",
    "najaf": "najaf",
    "النجف": "najaf",
    "london": "london",
    "لندن": "london",
    "paris": "paris",
    "باريس": "paris",
    "cairo": "cairo",
    "القاهرة": "cairo",
    "amman": "amman",
    "عمان": "amman",
    "riyadh": "riyadh",
    "الرياض": "riyadh",
    "jeddah": "jeddah",
    "جدة": "jeddah",
    "kuwait": "kuwait city",
    "الكويت": "kuwait city",
    "abu dhabi": "abu dhabi",
    "أبوظبي": "abu dhabi",
    "ankara": "ankara",
    "أنقرة": "ankara",
    "new york": "new york",
    "نيويورك": "new york",
}


def normalize_city(city):
    city = str(city or "").strip().lower()
    city = re.sub(r"\s+", " ", city)
    return CITY_ALIASES.get(city, city)


def load_airports():
    if not AIRPORTS_FILE.exists():
        raise FileNotFoundError(
            f"Airport database not found: {AIRPORTS_FILE}"
        )

    airports = {}

    with open(AIRPORTS_FILE, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            code = (row.get("iata_code") or "").strip().upper()
            city = (row.get("municipality") or "").strip().lower()
            scheduled = (row.get("scheduled_service") or "").lower()

            if code and city and scheduled == "yes":
                airports.setdefault(city, []).append({
                    "code": code,
                    "name": (row.get("name") or "").strip(),
                    "country": (row.get("iso_country") or "").strip()
                })

    return airports


def find_airports(city, airports):
    city = normalize_city(city)

    matches = airports.get(city, [])

    if not matches:
        matches = [
            airport
            for city_name, city_airports in airports.items()
            if city in city_name or city_name in city
            for airport in city_airports
        ]

    unique = {}

    for airport in matches:
        unique[airport["code"]] = airport

    return sorted(unique.values(), key=lambda item: item["name"])


def choose_airport(city, airports):
    matches = find_airports(city, airports)

    if not matches:
        print(f"No matching airport found for: {city}")
        print("Try entering the city name in English.")
        return None

    if len(matches) == 1:
        airport = matches[0]
        print(
            f"Airport selected for {city}: "
            f"{airport['name']} ({airport['code']})"
        )
        return airport["code"]

    print(f"\nMultiple airports found for {city}:")

    for number, airport in enumerate(matches, 1):
        print(
            f"{number}. {airport['name']} "
            f"({airport['code']}) - {airport['country']}"
        )

    while True:
        choice = input(
            "Choose an airport number, or 0 to cancel: "
        ).strip()

        if choice == "0":
            return None

        if choice.isdigit() and 1 <= int(choice) <= len(matches):
            return matches[int(choice) - 1]["code"]

        print("Invalid selection. Try again.")


def ask_gemma(prompt):
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )

    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["response"]


def extract_json(text):
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end < start:
        raise ValueError("Could not extract JSON from Gemma response.")

    return json.loads(text[start:end + 1])


def get_search_criteria():
    user_request = input(
        "Enter route, departure date, and optional budget: "
    )

    prompt = f"""
Extract flight search information from the user's request.
Return only one JSON object with these keys:
origin, destination, departure_date, budget, budget_currency.

Return origin and destination as city names in English.
Translate Arabic city names to English when possible.
Use YYYY-MM-DD for departure_date.
Use a number for budget, or null if missing.
Use USD, EUR, or IQD for budget_currency, or null if missing.
Do not guess a missing departure date.
Do not include Markdown or explanations.

User request: {user_request}
"""

    return extract_json(ask_gemma(prompt))


def search_flights(origin, destination, departure_date):
    api_key = os.environ.get("DRCT_API_KEY")

    if not api_key:
        raise ValueError(
            "API key not loaded. Run source .env first."
        )

    payload = {
        "flights": [{
            "departure_airport_code": origin,
            "arrival_airport_code": destination,
            "departure_date": departure_date
        }],
        "passengers": [{"type": "ADT"}]
    }

    request = urllib.request.Request(
        DRCT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "DRCT-Version": "2026-09-01"
        }
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))



def display_flights(data, budget, budget_currency):
    from datetime import datetime, date, time, timedelta
    from zoneinfo import ZoneInfo

    segments = {
        segment["id"]: segment
        for segment in data.get("segments", [])
    }

    def parse_datetime(value, date_value=None):
        if not value:
            return None

        if isinstance(value, datetime):
            return value

        value = str(value).strip()

        try:
            return datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError:
            pass

        parsed_date = None

        if date_value:
            try:
                parsed_date = date.fromisoformat(
                    str(date_value)[:10]
                )
            except ValueError:
                pass

        try:
            parsed_time = time.fromisoformat(value)
            if parsed_date:
                return datetime.combine(
                    parsed_date, parsed_time
                )
        except ValueError:
            pass

        return None

    # Airport-local time zones used to calculate real elapsed durations.
    # Add more airport codes here as needed; unknown airports retain local-time
    # arithmetic rather than causing the whole search to fail.
    airport_timezones = {
        "BGW": "Asia/Baghdad",
        "IST": "Europe/Istanbul",
        "SAW": "Europe/Istanbul",
        "ZRH": "Europe/Zurich",
        "LHR": "Europe/London",
        "CDG": "Europe/Paris",
        "DXB": "Asia/Dubai",
        "DOH": "Asia/Qatar",
        "AMM": "Asia/Amman",
        "CAI": "Africa/Cairo",
        "JFK": "America/New_York",
        "EWR": "America/New_York",
    }

    def get_segment_datetime(segment, kind):
        value = segment.get(f"{kind}_time")
        date_value = (
            segment.get(f"{kind}_date")
            or segment.get(f"{kind}_datetime")
        )

        parsed = parse_datetime(value, date_value)
        if parsed is None and date_value and value:
            parsed = parse_datetime(f"{date_value}T{value}")

        if parsed is None:
            return None

        airport_key = "departure_airport" if kind == "departure" else "arrival_airport"
        airport_code = str(
            (segment.get(airport_key) or {}).get("code", "")
        ).upper()
        timezone_name = airport_timezones.get(airport_code)

        # If the API already supplies an offset, preserve it. Otherwise attach
        # the timezone for the airport where this local time is recorded.
        if parsed.tzinfo is None and timezone_name:
            try:
                parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
            except Exception:
                pass

        return parsed

    def elapsed_seconds(start, end):
        """Return elapsed seconds without mixing aware and naive datetimes."""
        if start is None or end is None:
            return None
        if (start.tzinfo is None) != (end.tzinfo is None):
            # Avoid TypeError if one airport has no timezone mapping.
            start = start.replace(tzinfo=None)
            end = end.replace(tzinfo=None)
        return int((end - start).total_seconds())

    def display_time_with_date(segment, kind):
        value = segment.get(f"{kind}_time", "Unknown")
        date_value = segment.get(f"{kind}_date")
        if date_value:
            return f"{value} ({date_value})"
        return str(value)

    results = []
    rejected = 0

    for option in data.get("flights_options", []):
        for offer in option.get("offers", []):
            flight_segments = []

            for flight in option.get("flights", []):
                for segment_id in flight.get("segments", []):
                    segment = segments.get(segment_id)
                    if segment:
                        flight_segments.append(segment)

            if not flight_segments:
                continue

            price_info = offer.get("price", {})
            if price_info.get("amount") is None:
                continue

            # Preserve the itinerary order returned by the API.
            first = flight_segments[0]
            last = flight_segments[-1]

            departure_dt = get_segment_datetime(
                first, "departure"
            )
            arrival_dt = get_segment_datetime(
                last, "arrival"
            )

            segment_times = []
            valid = True

            for segment in flight_segments:
                depart = get_segment_datetime(
                    segment, "departure"
                )
                arrive = get_segment_datetime(
                    segment, "arrival"
                )

                segment_seconds = elapsed_seconds(depart, arrive)
                if segment_seconds is not None and segment_seconds <= 0:
                    valid = False
                    break

                segment_times.append((depart, arrive))

            # Reject connections that are impossible according
            # to the dates and times supplied by the API.
            for index in range(len(segment_times) - 1):
                current_arrival = segment_times[index][1]
                next_departure = segment_times[index + 1][0]

                connection_seconds = elapsed_seconds(
                    current_arrival, next_departure
                )
                if connection_seconds is not None and connection_seconds < 0:
                    valid = False
                    break

            if not valid:
                rejected += 1
                continue

            total_duration = None
            layovers = []

            # Prefer the provider's journey_time when present, since it is
            # already an elapsed duration. Otherwise calculate using airport
            # time zones so Baghdad/Istanbul/Zurich offsets are handled.
            journey_time = option.get("journey_time")
            if isinstance(journey_time, dict):
                journey_time = journey_time.get("seconds") or journey_time.get("duration")
            try:
                if journey_time is not None and int(journey_time) > 0:
                    total_duration = int(journey_time)
            except (TypeError, ValueError):
                total_duration = None

            if total_duration is None and departure_dt and arrival_dt:
                seconds = elapsed_seconds(departure_dt, arrival_dt)
                if seconds is not None and seconds >= 0:
                    total_duration = seconds

            for index in range(len(segment_times) - 1):
                current_arrival = segment_times[index][1]
                next_departure = segment_times[index + 1][0]

                if current_arrival and next_departure:
                    layovers.append(
                        elapsed_seconds(current_arrival, next_departure)
                    )
                else:
                    layovers.append(None)

            if total_duration is None:
                # Without full dates, only flight time is reliable.
                total_duration = sum(
                    int(segment.get("duration", 0))
                    for segment in flight_segments
                )
                duration_type = "Flight time only"
            else:
                duration_type = "Total journey time"

            results.append({
                "price": float(price_info["amount"]),
                "currency": price_info.get("currency", ""),
                "airline": first.get(
                    "carrier", {}
                ).get("airline_name", "Unknown"),
                "origin": first.get(
                    "departure_airport", {}
                ).get("code", ""),
                "destination": last.get(
                    "arrival_airport", {}
                ).get("code", ""),
                "departure": first.get("departure_time", ""),
                "arrival": last.get("arrival_time", ""),
                "segments": flight_segments,
                "duration": total_duration,
                "duration_type": duration_type,
                "stops": len(flight_segments) - 1,
                "layovers": layovers,
            })

    budget_currency = str(
        budget_currency or ""
    ).upper()

    currencies = {
        flight["currency"].upper()
        for flight in results
    }

    if budget is not None and results:
        if len(currencies) != 1 or budget_currency not in currencies:
            print(
                "Budget filter skipped: currency mismatch."
            )
        else:
            results = [
                flight for flight in results
                if flight["price"] <= float(budget)
            ]

    if not results:
        print("No valid flight offers found.")
        if rejected:
            print(
                f"Rejected {rejected} offers with invalid connections."
            )
        return

    # Cheapest flights first; shorter journeys break price ties.
    results.sort(
        key=lambda flight: (
            flight["price"],
            flight["duration"]
        )
    )

    print("\nFLIGHT COMPARISON")
    print("=" * 60)

    for number, flight in enumerate(results, 1):
        hours, remainder = divmod(
            flight["duration"], 3600
        )
        minutes = remainder // 60

        print(f"\nOption {number}: {flight['airline']}")
        print(
            f"Route: {flight['origin']} -> "
            f"{flight['destination']}"
        )
        print(f"Departure: {flight['departure']}")
        print(f"Arrival: {flight['arrival']}")
        if flight["segments"]:
            first_date = flight["segments"][0].get("departure_date")
            last_date = flight["segments"][-1].get("arrival_date")
            if first_date:
                print(f"Departure date: {first_date}")
            if last_date:
                print(f"Arrival date: {last_date}")
        print(
            f"{flight['duration_type']}: "
            f"{hours}h {minutes}m"
        )
        print(f"Stops: {flight['stops']}")

        for index, segment in enumerate(
            flight["segments"]
        ):
            carrier = segment.get("carrier", {})
            airline = carrier.get(
                "airline_name", "Unknown"
            )
            flight_number = segment.get(
                "flight_number", "Unknown"
            )
            origin = segment.get(
                "departure_airport", {}
            ).get("code", "")
            destination = segment.get(
                "arrival_airport", {}
            ).get("code", "")

            print(
                f"  {index + 1}. {airline} "
                f"{flight_number}: "
                f"{origin} -> {destination}"
            )
            print(
                f"     Departure: "
                f"{display_time_with_date(segment, 'departure')}"
            )
            print(
                f"     Arrival: "
                f"{display_time_with_date(segment, 'arrival')}"
            )

            if index < len(flight["layovers"]):
                wait = flight["layovers"][index]

                if wait is not None:
                    wait_hours, wait_remainder = divmod(
                        wait, 3600
                    )
                    wait_minutes = wait_remainder // 60
                    print(
                        f"     Connection wait: "
                        f"{wait_hours}h {wait_minutes}m"
                    )

        print(
            f"Price: {flight['price']:.2f} "
            f"{flight['currency']}"
        )
        print("-" * 60)

    if rejected:
        print(
            f"\nNote: {rejected} offers were excluded "
            "because their connection times were invalid."
        )
def main():
    try:
        airports = load_airports()
        criteria = get_search_criteria()

        origin_name = str(criteria.get("origin") or "").strip()
        destination_name = str(
            criteria.get("destination") or ""
        ).strip()

        if not origin_name or not destination_name:
            print("Could not identify both cities. Please try again.")
            return

        origin = choose_airport(origin_name, airports)

        if not origin:
            return

        destination = choose_airport(destination_name, airports)

        if not destination:
            return

        if origin == destination:
            print("Departure and destination airports must be different.")
            return

        departure_date = str(
            criteria.get("departure_date") or ""
        ).strip()

        try:
            parsed_date = date.fromisoformat(departure_date)

            if parsed_date < date.today():
                print("Departure date cannot be in the past.")
                return
        except ValueError:
            print("Please provide a valid date in YYYY-MM-DD format.")
            return

        budget_value = criteria.get("budget")

        try:
            budget = (
                None if budget_value is None
                else float(budget_value)
            )
        except (ValueError, TypeError):
            print("Budget must be a valid number.")
            return

        if budget is not None and budget < 0:
            print("Budget cannot be negative.")
            return

        print("\nSearching flight offers...")

        data = search_flights(
            origin,
            destination,
            departure_date
        )

        with open("drct_debug.json", "w", encoding="utf-8") as file:
             json.dump(data, file, indent=2, ensure_ascii=False)

        print("API response saved to drct_debug.json")
        display_flights(
            data,
            budget,
            criteria.get("budget_currency")
        )

    except urllib.error.HTTPError as error:
        print(f"DRCT API error: HTTP {error.code}")
        print(
            error.read().decode("utf-8", errors="replace")[:1000]
        )
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()
