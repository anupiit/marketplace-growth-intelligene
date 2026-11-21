"""Shared generation context: config, business rules, timeline and per-entity RNG streams."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mgip.analytics.kpi_catalog import AttributionRules, KpiCatalog, SharedDefinitions
from mgip.generation.config import Assumptions, GeneratorConfig, Profile
from mgip.generation.timeline import Timeline
from mgip.generation.vocab import TextPools

# Fixed, append-only list. Each entity draws from its own child stream, so changing one
# entity's logic never shifts the random numbers of another.
RNG_STREAMS = (
    "catalog",
    "sellers",
    "products",
    "customers",
    "orders",
    "items",
    "discounts",
    "sessions",
    "browse_sessions",
    "payments",
    "shipments",
    "cancellations",
    "returns",
    "reviews",
    "unverified_reviews",
    "text",
)


@dataclass(frozen=True)
class GenerationContext:
    config: GeneratorConfig
    profile_name: str
    profile: Profile
    seed: int
    catalog: KpiCatalog
    timeline: Timeline
    pools: TextPools
    rngs: dict[str, np.random.Generator]

    @property
    def a(self) -> Assumptions:
        return self.config.assumptions

    @property
    def rules(self) -> SharedDefinitions:
        return self.catalog.shared_definitions

    @property
    def attribution(self) -> AttributionRules:
        return self.catalog.conversion_attribution

    def rng(self, stream: str) -> np.random.Generator:
        return self.rngs[stream]

    @classmethod
    def create(
        cls,
        config: GeneratorConfig,
        profile_name: str,
        seed: int,
        catalog: KpiCatalog,
        profile: Profile | None = None,
    ) -> GenerationContext:
        prof = profile if profile is not None else config.profile(profile_name)
        children = np.random.SeedSequence(seed).spawn(len(RNG_STREAMS))
        rngs = {
            name: np.random.default_rng(s) for name, s in zip(RNG_STREAMS, children, strict=True)
        }
        return cls(
            config=config,
            profile_name=profile_name,
            profile=prof,
            seed=seed,
            catalog=catalog,
            timeline=Timeline.from_config(config),
            pools=TextPools.build(seed, prof.sellers),
            rngs=rngs,
        )
