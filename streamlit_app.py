import os
from pathlib import Path
from datetime import date

import streamlit as st
import flight_agent as agent


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="FlightWise AI",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==================================================
# LOAD ENVIRONMENT VARIABLES
# ==================================================

def load_local_env():
    env_path = Path(__file__).parent / ".env"

    if not env_path.exists():
        return

    for line in env_path.read_text().splitlines():
        line = line.strip()

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        if key and key not in os.environ:
            os.environ[key] = value


load_local_env()


# ==================================================
# DESIGN
# ==================================================

st.markdown(
    """
    <style>
    .stApp {
        background-color: #080f20;
        color: #f4f7ff;
    }

    header[data-testid="stHeader"] {
        background-color: #080f20;
    }

    .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    .hero {
        background: linear-gradient(125deg, #10264b, #174b88);
        padding: 35px 32px;
        border-radius: 22px;
        margin-bottom: 25px;
        border: 1px solid #2d568a;
    }

    .hero h1 {
        color: #ffffff;
        font-size: 40px;
        margin-bottom: 8px;
    }

    .hero p {
        color: #d1e4ff;
        font-size: 16px;
        margin-bottom: 0;
    }

    .section-title {
        color: #ffffff;
        font-size: 23px;
        font-weight: 700;
        margin-top: 15px;
        margin-bottom: 18px;
    }

    .flight-card {
        background: #111d33;
        border: 1px solid #293b59;
        border-radius: 17px;
        padding: 22px;
        margin: 12px 0;
    }

    .airline {
        color: #a9caff;
        font-size: 14px;
        font-weight: 600;
    }

    .route {
        color: #ffffff;
        font-size: 25px;
        font-weight: 700;
        margin: 10px 0;
    }

    .muted {
        color: #aab8ce;
        font-size: 14px;
    }

    .price {
        color: #65a8ff;
        font-size: 30px;
        font-weight: 800;
    }

    div[data-testid="stForm"] {
        background: #0d172a;
        border: 1px solid #263957;
        border-radius: 18px;
        padding: 24px;
    }

    div[data-testid="stFormSubmitButton"] button {
        background: #2478e5;
        color: white;
        border: none;
        border-radius: 10px;
        min-height: 48px;
        font-weight: 700;
    }

    div[data-testid="stFormSubmitButton"] button:hover {
        background: #398bfa;
        color: white;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def format_duration(seconds):
    try:
        seconds = int(seconds or 0)
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60

        if hours:
            return f"{hours}h {minutes}m"

        return f"{minutes}m"

    except (TypeError, ValueError):
        return "Not available"


def get_segment_map(data):
    result = {}
    segments = data.get("segments", []) or []

    if isinstance(segments, dict):
        segments = list(segments.values())

    for segment in segments:
        if isinstance(segment, dict) and segment.get("id") is not None:
            result[str(segment["id"])] = segment

    return result
def get_fare_map(data):
    result = {}
    fares = data.get("fares", []) or []

    if isinstance(fares, dict):
        fares = list(fares.values())

    for fare in fares:
        if isinstance(fare, dict) and fare.get("id") is not None:
            result[str(fare["id"])] = fare

    return result
def get_airport_value(segment, direction, field):
    airport_key = (
        "departure_airport"
        if direction == "departure"
        else "arrival_airport"
    )

    airport = segment.get(airport_key, {})

    # Support alternative API response formats too.
    if not airport:
        airport = segment.get(direction, {})

    if isinstance(airport, dict):
        if field == "code":
            return (
                airport.get("code")
                or airport.get("iata_code")
                or airport.get("iata")
                or "?"
            )

        return (
            airport.get("name")
            or airport.get("airport_name")
            or airport.get("code")
            or "Unknown airport"
        )

    return str(airport or "Unknown airport")


def get_segment_time(segment, field):
    return str(segment.get(field) or "--:--")


def get_airline_name(segment):
    carrier = segment.get("carrier", {})

    if isinstance(carrier, dict):
        return (
            carrier.get("airline_name")
            or carrier.get("name")
            or carrier.get("airline_code")
            or segment.get("carrier_name")
            or segment.get("airline_name")
            or "Airline not specified"
        )

    return (
        str(carrier)
        if carrier
        else (
            segment.get("carrier_name")
            or segment.get("airline_name")
            or "Airline not specified"
        )
    )


def get_price(option):
    offers = option.get("offers", []) or []

    if isinstance(offers, dict):
        offers = [offers]

    for offer in offers:
        if not isinstance(offer, dict):
            continue

        price = offer.get("price") or offer.get("total_price") or {}

        if isinstance(price, dict):
            amount = price.get("amount")
            currency = price.get("currency", "EUR")
        else:
            amount = price
            currency = "EUR"

        try:
            if amount is not None:
                return float(amount), currency, offer
        except (TypeError, ValueError):
            continue

    # Some API responses put the price directly on the option.
    price = option.get("price")
    if isinstance(price, dict):
        try:
            return float(price["amount"]), price.get("currency", "EUR"), None
        except (KeyError, TypeError, ValueError):
            pass
    elif price is not None:
        try:
            return float(price), "EUR", None
        except (TypeError, ValueError):
            pass

    return None, "EUR", None
def get_option_segments(option, segment_map):
    segments = []
    journey_seconds = 0

    flights = option.get("flights", []) or []

    if isinstance(flights, dict):
        flights = [flights]

    for flight in flights:
        if not isinstance(flight, dict):
            continue

        try:
            journey_seconds += int(flight.get("journey_time") or 0)
        except (TypeError, ValueError):
            pass

        flight_segments = flight.get("segments", []) or []

        for segment_id in flight_segments:
            if isinstance(segment_id, dict):
                segment = segment_id
            else:
                segment = segment_map.get(str(segment_id))

            if segment:
                segments.append(segment)

    return segments, journey_seconds


def render_flight(option, segment_map, fare_map, index):
    if not isinstance(option, dict):
        return

    segments, journey_seconds = get_option_segments(
        option,
        segment_map,
    )

    price, price_currency, offer = get_price(option)

    if not segments:
        st.warning(
            f"Flight option {index + 1}: flight segments could not "
            "be matched with the API response."
        )

        if price is not None:
            st.write(f"Price returned by API: {price:.2f} {price_currency}")

        return

    first_segment = segments[0]
    last_segment = segments[-1]

    origin_code = get_airport_value(
        first_segment, "departure", "code"
    )
    destination_code = get_airport_value(
        last_segment, "arrival", "code"
    )

    origin_name = get_airport_value(
        first_segment, "departure", "name"
    )
    destination_name = get_airport_value(
        last_segment, "arrival", "name"
    )

    airline = get_airline_name(first_segment)

    departure_time = get_segment_time(
        first_segment, "departure_time"
    )
    arrival_time = get_segment_time(
        last_segment, "arrival_time"
    )

    if not journey_seconds:
        try:
            journey_seconds = sum(
                int(segment.get("duration") or 0)
                for segment in segments
            )
        except (TypeError, ValueError):
            journey_seconds = 0

    stops = max(0, len(segments) - 1)

    st.markdown(
        '<div class="flight-card">',
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 1])

    with left:
        st.markdown(
            f'<div class="airline">✈️ {airline}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="route">{origin_code} → '
            f'{destination_code}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="muted">{origin_name} → '
            f'{destination_name}</div>',
            unsafe_allow_html=True,
        )

        st.write(
            f"**Departure:** {departure_time}　"
            f"**Arrival:** {arrival_time}"
        )

        st.write(
            f"**Duration:** {format_duration(journey_seconds)}　"
            f"**Stops:** {stops}"
        )

        flight_numbers = [
            str(segment.get("flight_number"))
            for segment in segments
            if segment.get("flight_number")
        ]

        if flight_numbers:
            st.write("**Flight number(s):** " + ", ".join(flight_numbers))

    with right:
        if price is not None:
            if price_currency == "EUR":
                st.markdown(
                    f'<div class="price">€{price:,.2f}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.warning(
                    f"API returned {price_currency}, not EUR: "
                    f"{price:,.2f}"
                )
        else:
            st.markdown(
                '<div class="price">Price unavailable</div>',
                unsafe_allow_html=True,
            )

        st.caption("Price returned by the flight API.")

    with st.expander("Flight details and baggage"):
        for number, segment in enumerate(segments, start=1):
            st.markdown(f"**Segment {number}**")

            dep_name = get_airport_value(
                segment, "departure", "name"
            )
            arr_name = get_airport_value(
                segment, "arrival", "name"
            )
            dep_code = get_airport_value(
                segment, "departure", "code"
            )
            arr_code = get_airport_value(
                segment, "arrival", "code"
            )

            st.write(
                f"{dep_name} ({dep_code}) → "
                f"{arr_name} ({arr_code})"
            )

            st.write(
                f"Departure: {get_segment_time(segment, 'departure_time')} "
                f"| Arrival: {get_segment_time(segment, 'arrival_time')}"
            )

            st.write(f"Airline: {get_airline_name(segment)}")

            flight_number = segment.get("flight_number")
            if flight_number:
                st.write(f"Flight number: {flight_number}")

            aircraft = segment.get("aircraft")
            if aircraft:
                if isinstance(aircraft, dict):
                    aircraft = aircraft.get("name", str(aircraft))
                st.write(f"Aircraft: {aircraft}")

        if offer:
            fare_ids = offer.get("fares", []) or []

            if isinstance(fare_ids, (str, dict)):
                fare_ids = [fare_ids]

            for fare_id in fare_ids:
                if isinstance(fare_id, dict):
                    fare = fare_id
                else:
                    fare = fare_map.get(str(fare_id), {})

                if not fare:
                    continue

                fare_name = (
                    fare.get("price_class_name")
                    or fare.get("name")
                    or "Fare details"
                )

                st.write(f"**Fare:** {fare_name}")

                baggage = fare.get("baggage")
                if baggage:
                    st.write("**Baggage:**", baggage)

    st.markdown("</div>", unsafe_allow_html=True)


# ==================================================
# HEADER
# ==================================================

st.markdown(
    """
    <div class="hero">
        <h1>✈️ FlightWise AI</h1>
        <p>
            Find and compare flight options for your next journey.
            Search flights and compare returned prices.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="section-title">Search for flights</div>',
    unsafe_allow_html=True,
)


# ==================================================
# SEARCH FORM
# All inputs and submit button are inside this form.
# ==================================================

with st.form("flight_search_form"):
    col1, col2 = st.columns(2)

    with col1:
        origin = st.text_input(
            "Departure city",
            value="Baghdad",
            placeholder="Enter departure city",
        )

    with col2:
        destination = st.text_input(
            "Destination city",
            value="Zurich",
            placeholder="Enter destination city",
        )

    col3, col4 = st.columns(2)

    with col3:
        departure_date = st.date_input(
            "Departure date",
            value=date(2027, 1, 15),
            min_value=date.today(),
        )

    with col4:
        budget = st.number_input(
            "Maximum budget (€)",
            min_value=0,
            value=1500,
            step=50,
        )

    st.text_input(
        "Currency",
        value="EUR (€)",
        disabled=True,
    )

    currency = "EUR"

    submitted = st.form_submit_button(
        "Search Flights ✈️",
        use_container_width=True,
    )


# ==================================================
# SEARCH FLIGHTS
# ==================================================

if submitted:
    if not origin.strip() or not destination.strip():
        st.error("Please enter both departure and destination cities.")

    elif origin.strip().casefold() == destination.strip().casefold():
        st.error("Departure and destination must be different.")

    elif departure_date < date.today():
        st.error("Please choose today or a future departure date.")

    else:
        try:
            with st.spinner("Searching for flights..."):
                airports = agent.load_airports()

                origins = agent.find_airports(
                    origin.strip(),
                    airports,
                )

                destinations = agent.find_airports(
                    destination.strip(),
                    airports,
                )

                if not origins:
                    st.error(
                        f"No airport found for '{origin}'. "
                        "Try another city name."
                    )

                elif not destinations:
                    st.error(
                        f"No airport found for '{destination}'. "
                        "Try another city name."
                    )

                else:
                    origin_code = origins[0]["code"]
                    destination_code = destinations[0]["code"]

                    data = agent.search_flights(
                        origin_code,
                        destination_code,
                        str(departure_date),
                    )

                    if not isinstance(data, dict):
                        st.error(
                            "The flight API returned an unexpected response."
                        )

                    else:
                        st.session_state["flight_data"] = data
                        st.session_state["flight_budget"] = float(budget)
                        st.session_state["flight_currency"] = currency
                        st.session_state["search_route"] = (
                            origin.strip(),
                            destination.strip(),
                            str(departure_date),
                        )

        except Exception as exc:
            st.error("Flight search failed.")
            st.exception(exc)


# ==================================================
# DISPLAY RESULTS
# ==================================================

data = st.session_state.get("flight_data")

if isinstance(data, dict):
    route = st.session_state.get("search_route")

    if route:
        st.markdown(
            f'<div class="section-title">'
            f'Available flights: {route[0]} → {route[1]}'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Departure date: {route[2]}")

    options = data.get("flights_options", []) or []

    if isinstance(options, dict):
        options = [options]

    if not options:
        st.info(
            "No flight options were returned. "
            "Try another route or departure date."
        )

    else:
        st.success(
            f"{len(options)} flight option(s) returned by the API."
        )

        st.caption(
            "Prices and availability are based on the API response "
            "and are not a confirmed booking."
        )

        segment_map = get_segment_map(data)
        fare_map = get_fare_map(data)

        budget_value = st.session_state.get(
            "flight_budget",
            1500.0,
        )

        for index, option in enumerate(options):
            price, price_currency, _ = get_price(option)

            if (
                price is not None
                and price_currency == "EUR"
                and price > budget_value
            ):
                st.caption(
                    f"Option {index + 1} is above your "
                    f"€{budget_value:,.2f} budget."
                )

            render_flight(
                option,
                segment_map,
                fare_map,
                index,
            )

elif not submitted:
    st.info(
        "Enter your departure city, destination, and date, "
        "then click Search Flights."
    )
