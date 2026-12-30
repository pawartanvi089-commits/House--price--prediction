from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

city_prices = {
    "Pune": 6500,
    "Mumbai": 18000,
    "Bangalore": 8500,
    "Hyderabad": 7500,
    "Delhi": 11000
}

locations = {
    "Pune": ["Hinjewadi", "Wakad", "Kothrud", "Hadapsar", "Baner"],
    "Mumbai": ["Thane", "Andheri", "Borivali", "Powai", "Kandivali"],
    "Bangalore": ["Whitefield", "Electronic City", "Sarjapur", "Indiranagar", "Yelahanka"],
    "Hyderabad": ["Gachibowli", "Kondapur", "Miyapur", "Kukatpally", "Madhapur"],
    "Delhi": ["Dwarka", "Rohini", "Saket", "Janakpuri", "Vasant Kunj"]
}

location_factors = {
    loc: rng.uniform(0.85, 1.30)
    for city_locations in locations.values()
    for loc in city_locations
}

rows = []

for city, base_rate in city_prices.items():

    for _ in range(200):

        location = rng.choice(locations[city])
        bhk = int(rng.choice([1, 2, 3, 4]))
        area = int(max(350, rng.normal(450 + bhk * 380, 130)))

        bathrooms = int(
            np.clip(bhk + rng.choice([-1, 0, 0, 1]), 1, 5)
        )

        age = int(rng.integers(0, 31))
        parking = int(rng.choice([0, 1]))

        rate = base_rate * location_factors[location]

        price = (
            area * rate
            * (1 + 0.10 * (bhk - 2))
            * (1 - min(age, 35) * 0.004)
            * (1 + 0.035 * parking)
        )

        price *= rng.normal(1, 0.10)

        rows.append({
            "city": city,
            "location": location,
            "bhk": bhk,
            "area_sqft": area,
            "bathrooms": bathrooms,
            "property_age": age,
            "parking": parking,
            "price_inr": int(max(500000, price))
        })

df = pd.DataFrame(rows)

output_folder = Path("dataset")
output_folder.mkdir(exist_ok=True)

df.to_csv(
    output_folder / "demo_house_prices.csv",
    index=False
)

print("Dataset generated successfully!")
print("Total records:", len(df))
print(df.head())

print("\nCity-wise records:")
print(df["city"].value_counts())

print("\nWARNING: This is synthetic demonstration data.")