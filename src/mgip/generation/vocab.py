"""Text pools for names and review text.

Faker is only used to build small, seeded pools (cities, company names, brands, filler
sentences), which NumPy then samples. That keeps generation fast at millions of rows.
Note: Faker output can change between Faker versions, so the manifest records the version.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from faker import Faker

PRODUCT_ADJECTIVES = (
    "Classic",
    "Premium",
    "Essential",
    "Compact",
    "Ultra",
    "Eco",
    "Pro",
    "Smart",
    "Deluxe",
    "Everyday",
    "Lightweight",
    "Signature",
    "Modern",
    "Vintage",
    "Advanced",
    "Comfort",
)

POSITIVE_TEXT = (
    "Great quality, exactly as described.",
    "Very happy with this purchase.",
    "Excellent value for the price.",
    "Works perfectly, would buy again.",
    "Fast shipping and well packaged.",
    "Better than I expected.",
    "Solid product, highly recommend.",
)
NEUTRAL_TEXT = (
    "It's okay, does the job.",
    "Decent product but nothing special.",
    "Average quality for the price.",
    "Fine overall, a few minor issues.",
    "As expected, no complaints but no surprises.",
)
NEGATIVE_TEXT = (
    "Disappointed with the quality.",
    "Not as described.",
    "Stopped working after a short time.",
    "Would not recommend.",
    "Poor value, expected much better.",
    "Item arrived in bad condition.",
)
LATE_TEXT = "Delivery took longer than promised."
RETURN_TEXT = "Had to return it."


@dataclass(frozen=True)
class TextPools:
    cities: np.ndarray
    seller_names: np.ndarray
    brands: np.ndarray
    filler_sentences: np.ndarray

    @classmethod
    def build(cls, seed: int, n_sellers: int) -> TextPools:
        fake = Faker("en_US")
        fake.seed_instance(seed)
        cities = sorted({fake.city() for _ in range(600)})
        companies: list[str] = []
        seen: set[str] = set()
        attempts = 0
        while len(companies) < max(n_sellers, 1) and attempts < n_sellers * 20 + 100:
            name = fake.company()
            attempts += 1
            if name not in seen:
                seen.add(name)
                companies.append(name)
        # Guarantee uniqueness even if Faker runs out of distinct names
        while len(companies) < n_sellers:
            companies.append(f"{fake.company()} #{len(companies) + 1}")
        brands = sorted({fake.last_name() for _ in range(800)})
        fillers = [fake.sentence(nb_words=8) for _ in range(300)]
        return cls(
            cities=np.asarray(cities, dtype=object),
            seller_names=np.asarray(companies, dtype=object),
            brands=np.asarray(brands, dtype=object),
            filler_sentences=np.asarray(fillers, dtype=object),
        )
