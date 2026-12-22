
import json

with open("flights.json", "r", encoding="utf-8") as file:
    flights = json.load(file)

origin = input("Departure city: ").strip().lower()
destination = input("Destination city: ").strip().lower()
budget = float(input("Maximum budget in USD: "))

results = [
    flight for flight in flights
    if flight["origin"].lower() == origin
    and flight["destination"].lower() == destination
    and flight["price_usd"] <= budget
]

results.sort(key=lambda flight: flight["price_usd"])

if results:
    print("\nMatching flights:")
    for flight in results:
        print(
            f'{flight["airline"]} | '
            f'${flight["price_usd"]} | '
            f'{flight["duration_hours"]} hours | '
            f'{flight["stops"]} stop(s)'
        )
else:
    print("No flights match your search.")
 