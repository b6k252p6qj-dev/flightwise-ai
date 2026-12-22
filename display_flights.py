
import json
from datetime import datetime

with open("drct_results.json", "r", encoding="utf-8") as file:
    data = json.load(file)

segments = {
    segment["id"]: segment
    for segment in data.get("segments", [])
}

results = []

for option in data.get("flights_options", []):
    for offer in option.get("offers", []):
        flight_details = []

        for flight in option.get("flights", []):
            for segment_id in flight.get("segments", []):
                segment = segments.get(segment_id)
                if segment:
                    flight_details.append(segment)

        if not flight_details:
            continue

        departure = flight_details[0]["departure_time"]
        arrival = flight_details[-1]["arrival_time"]

        try:
            start = datetime.fromisoformat(
                departure.replace("Z", "+00:00")
            )
            end = datetime.fromisoformat(
                arrival.replace("Z", "+00:00")
            )
            total_duration = int((end - start).total_seconds())

            if total_duration < 0:
                total_duration += 24 * 3600

        except (ValueError, TypeError):
            total_duration = sum(
                segment.get("duration", 0)
                for segment in flight_details
            )

        results.append({
            "price": float(offer["price"]["amount"]),
            "currency": offer["price"]["currency"],
            "airline": flight_details[0]["carrier"]["airline_name"],
            "departure": departure,
            "arrival": arrival,
            "origin": flight_details[0]["departure_airport"]["code"],
            "destination": flight_details[-1]["arrival_airport"]["code"],
            "segments": flight_details,
            "duration": total_duration,
            "stops": max(0, len(flight_details) - 1)
        })

results.sort(key=lambda flight: flight["price"])

if not results:
    print("No flight offers found.")
else:
    print("\nFLIGHT COMPARISON")
    print("=" * 60)

    for i, flight in enumerate(results, 1):
        hours, remainder = divmod(flight["duration"], 3600)
        minutes = remainder // 60

        print(f"\nOption {i}: {flight['airline']}")
        print(
            f"Route: {flight['origin']} -> "
            f"{flight['destination']}"
        )
        print(f"Departure: {flight['departure']}")
        print(f"Arrival: {flight['arrival']}")
        print(f"Total journey time: {hours}h {minutes}m")
        print(f"Stops: {flight['stops']}")

        print("Flight segments:")
        for segment in flight["segments"]:
            airline = segment["carrier"]["airline_name"]
            number = segment.get("flight_number", "N/A")
            origin = segment["departure_airport"]["code"]
            destination = segment["arrival_airport"]["code"]

            print(
                f"  {airline} {number}: "
                f"{origin} -> {destination}"
            )
            print(f"    Depart: {segment['departure_time']}")
            print(f"    Arrive: {segment['arrival_time']}")

        print(
            f"Price: {flight['price']:.2f} "
            f"{flight['currency']}"
        )
        print("-" * 60)


