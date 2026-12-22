
import json

with open("flights.json", "r", encoding="utf-8") as file:
    flights = json.load(file)

for flight in flights:
    print(
        flight["airline"],
        flight["origin"],
        "to",
        flight["destination"],
        "-",
        flight["price_usd"],
        "USD"
    )
 