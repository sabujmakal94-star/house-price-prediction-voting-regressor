"""Deterministic dataset generator for House Price Prediction using Voting Regressor."""

from pathlib import Path
import numpy as np
import pandas as pd


ZONE_MULTIPLIER = {
    "Eastside": 0.85,
    "Valley": 0.95,
    "Downtown": 1.12,
    "University": 1.07,
    "Hillcrest": 1.22,
    "Bayview": 1.38,
    "Greenwood": 1.03,
}


def generate_residential_housing(n_samples: int = 2800, seed: int = 106, reference_year: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    zones = list(ZONE_MULTIPLIER.keys())
    zone = rng.choice(zones, size=n_samples, p=[0.14, 0.17, 0.15, 0.14, 0.15, 0.10, 0.15])
    quality_grade = rng.integers(3, 11, size=n_samples)
    living_area_sqft = (850 + quality_grade * 235 + rng.normal(0, 310, n_samples)).clip(620, 4800).round().astype(int)
    lot_size_sqft = (rng.lognormal(mean=8.95, sigma=0.4, size=n_samples)).clip(2000, 40000).round().astype(int)
    basement_sqft = np.where(rng.uniform(0, 1, n_samples) < 0.1, 0, (living_area_sqft * rng.uniform(0.4, 0.8, n_samples)).round().astype(int))
    year_built = rng.integers(1960, 2025, size=n_samples)
    bedrooms = np.clip((living_area_sqft / 590 + rng.integers(-1, 2, n_samples)).round().astype(int), 1, 6)
    bathrooms = np.clip((living_area_sqft / 830 + rng.uniform(-0.2, 0.7, n_samples)).round().astype(int), 1, 4)
    garage_capacity = np.clip((quality_grade / 3.1 + rng.normal(0, 0.6, n_samples)).round().astype(int), 0, 4)
    solar_panels = np.where(year_built >= 2005, rng.choice([1, 0], size=n_samples, p=[0.38, 0.62]), rng.choice([1, 0], size=n_samples, p=[0.12, 0.88]))
    pool_flag = np.where(quality_grade >= 7, rng.choice([1, 0], size=n_samples, p=[0.30, 0.70]), rng.choice([1, 0], size=n_samples, p=[0.06, 0.94]))
    transit_distance_km = np.round(rng.uniform(0.4, 22.0, n_samples), 2)
    school_score = np.clip(np.round(4.5 + (quality_grade - 5) * 0.42 + rng.normal(0, 1.0, n_samples), 1), 2.0, 10.0)

    age = reference_year - year_built
    z_mult = np.array([ZONE_MULTIPLIER[z] for z in zone])
    raw_price = (
        70_000
        + living_area_sqft * (96.0 + 10.5 * quality_grade)
        + basement_sqft * 36.0
        + np.sqrt(lot_size_sqft) * 240.0
        + (quality_grade ** 2.1) * 2_100.0
        + garage_capacity * 13_500.0
        + bathrooms * 11_500.0
        + solar_panels * 15_000.0
        + pool_flag * 22_000.0
        + school_score * 5_500.0
        - age * 850.0
        - transit_distance_km * 1_900.0
    )
    house_price = (raw_price * z_mult * rng.normal(1.0, 0.045, n_samples)).clip(75_000, 1_950_000).round(-2).astype(int)

    return pd.DataFrame(
        {
            "zone": zone,
            "quality_grade": quality_grade,
            "living_area_sqft": living_area_sqft,
            "lot_size_sqft": lot_size_sqft,
            "basement_sqft": basement_sqft,
            "year_built": year_built,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "garage_capacity": garage_capacity,
            "solar_panels": solar_panels,
            "pool_flag": pool_flag,
            "transit_distance_km": transit_distance_km,
            "school_score": school_score,
            "house_price": house_price,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "residential_housing_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_residential_housing()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset with shape {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
