from __future__ import annotations

import numpy as np

from quickscan_core import Intervention, make_products_mask


"""
Intervention factory functions.

Conventions (must match quickscan_core behaviour):

- Diet scenarios (Z + Y):
    * `change_Z=True`.
    * `sectors_target_AS` = which output sectors' columns in Z to change.
    * `products_reduce` / `products_increase` = which input rows in Z/Y to
      reduce / increase.
    * Core logic (run_example / run_mc) will:
          - modify Z and Y via apply_intervention_ZY(...)
          - keep x0 fixed
          - recompute A, L via pymrio.calc_A/calc_L (S from baseline).

- Pure demand-side scenarios (Y-only):
    * `change_Z=False`, `change_S=False`
    * `sectors_target_AS` = all False
    * `products_reduce` / `products_increase` used only for Y.
    * Core will:
          - modify Y via apply_intervention(...)
          - leave Z, x0, A0, L0, S0 unchanged
          - compute footprints with baseline S0, L0.

- Production-side scenarios (A-only):
    * `change_Z=False`, `change_S=False`
    * `sectors_target_AS` defines A-columns to scale.
    * Core will:
          - modify A via apply_intervention(...)
          - keep Z, x0 fixed
          - recompute L via pymrio.calc_L(A_mod), keep S from baseline.

- Production-side S-only (e.g. lower_beef_emissions):
    * `change_Z=False`, `change_S=True`
    * No A or Y change; only S is scaled in targeted sectors.
    * Core will:
          - modify S_map directly (S_new)
          - use original L and Y.
"""


# -------------------------
# CONSUMER-SIDE INTERVENTIONS (diet: Z+Y, others: Y-only)
# -------------------------


def diet_shift_vegetarian_20(A, regions):
    """
    Household vegetarian diet shift with structural change in hospitality.

    FINAL DEMAND (Y, EU HH):
        - 50% cut in expenditure on targeted meat categories.
        - 30% of freed expenditure shifts to plant-based bundle.
        - Remaining freed budget rebounds to rest of HH basket.

    INTERMEDIATE FLOWS (Z, EU hospitality):
        - For hotel & restaurant output columns in EU:
            * Reduce meat input rows using effective Reduction_Y * penetration.
            * Shift part of freed flows to plant-based input rows.
            * Remainder to rest of column by marginal shares.

    STRUCTURAL REBUILD:
        - Z is changed.
        - x0 is fixed; core recomputes A, L from (Z_mod, x0) via pymrio.
    """
    red = [
        "Products of meat cattle",
        "Products of meat pigs",
        "Products of meat poultry",
        "Meat products nec",
        "Animal products nec",
        "Cattle",
        "Fish products",
        "Poultry",
        "Pigs"
    ]
    inc = [
        "Vegetables, fruit, nuts",
        "Cereal grains nec",
        "Paddy rice",
        "Food products nec",
        "Plant-based fibers",
        "Oil seeds",
        "Sugar",
        "Processed rice",
        "products of Vegetable oils and fats",
        "Wheat",
        "Sugar cane, sugar beet"
        
    ]
    prod_targets = ["Hotel and restaurant services (55)"]

    return Intervention(
        region_prod=["EU"],
        region_cons=["EU"],
        Reduction_A=1.0,   # Z path, not A-scaling per se
        Reduction_S=1.0,
        Reduction_Y=0.50,
        shift_deflation=0.30,
        products_reduce=make_products_mask(A, red),
        products_increase=make_products_mask(A, inc),
        sectors_target_AS=make_products_mask(A, prod_targets),
        name="diet_shift_vegetarian_20",
        description=(
            "Household vegetarian diet shift with 50% reduction in meat demand, "
            "30% shift to plant-based bundle, and remaining rebound."
        ),
        rebound_share=1.0,
        penetration=1.0,  
        change_Z=True,
        change_S=False,
    )


def meat_switch_beef_to_lower_intensity_30(A, regions):
    """
    Beef → lower-intensity meat switch with structural change in hospitality.

    FINAL DEMAND (Y, EU HH):
        - 50% cut in expenditure on beef ("Products of meat cattle").
        - 66% of freed expenditure shifts to lower-intensity meats
          (pigs, poultry, meat nec).
        - Remaining 20% rebounds proportionally across the HH basket.

    INTERMEDIATE FLOWS (Z, EU hospitality):
        - For hotel & restaurant service columns in EU:
            * Reduce beef input rows using effective Reduction_Y * penetration.
            * Allocate `shift_deflation` (0.80) of freed flows to the
              lower-intensity meat rows.
            * Remainder redistributed to rest of the column by marginal shares.

    STRUCTURAL REBUILD:
        - Z is modified.
        - x0 (baseline output) remains fixed.
        - Core recomputes A, L, S from (Z_mod, x0).
    """

    # beef reduced in Y and Z
    red = [
        "Products of meat cattle",
        "Cattle"
    ]

    # lower-intensity meats to receive the shifted flows
    inc = [
        "Products of meat pigs",
        "Products of meat poultry",
        "Poultry",
        "Pigs",
        "Fish products"
    ]

    # hospitality outputs whose input columns we modify
    prod_targets = ["Hotel and restaurant services (55)"]

    return Intervention(
        region_prod=["EU"],       # producers: modify Z columns here
        region_cons=["EU"],       # consumers: modify Y for HH EU
        Reduction_A=1.0,          # no direct A-scaling
        Reduction_S=1.0,          # no S change
        Reduction_Y=0.50,         # 50% reduction in beef (keep 70%)
        shift_deflation=0.66,     # 66% of freed budget/flows shift to inc
        products_reduce=make_products_mask(A, red),
        products_increase=make_products_mask(A, inc),
        sectors_target_AS=make_products_mask(A, prod_targets),

        name="meat_switch_beef_to_lower_intensity_30",
        description=(
            "Reduce EU beef demand by 50% and shift 66% of freed expenditure "
            "to lower-intensity meat categories. Hospitality Z-structure updated "
            "consistently with diet interventions; remaining budget rebounds."
        ),

        rebound_share=1.0,        # full rebound on residual
        penetration=1.0,          # base penetration, MC will overwrite if needed
        change_Z=True,            # ***critical*** – same as vegetarian intervention
        change_S=False,
    )


def reduce_longhaul_air_travel_15(A, regions):
    """
    Long-haul air travel reduction scenario (Y-only).

    - 20% cut in EU HH air transport expenditure.
    - No explicit modal substitution.
    - Full rebound of freed budget.

    Structural:
        - Z, x0, A0, L0, S0 are left unchanged.
    """
    red = ["Air transport services"]
    return Intervention(
        region_prod=["EU"],
        region_cons=["EU"],
        Reduction_A=1.0,
        Reduction_S=1.0,
        Reduction_Y=0.80,
        shift_deflation=1.0,
        products_reduce=make_products_mask(A, red),
        products_increase=np.zeros(200, dtype=bool),
        sectors_target_AS=np.zeros(200, dtype=bool),
        name="reduce_longhaul_air_travel_20_effective",
        description=(
            "Reduce EU HH air-transport purchases by 20%; no explicit modal "
            "substitution; full monetary rebound to marginal expenditure."
        ),
        rebound_share=1.0,
        penetration=1.0,
        change_Z=False,
        change_S=False,
    )


def transport_modal_shift_air_to_rail_10(A, regions):
    """
    Modal shift from air to rail/land transport (Y-only).

    - 20% cut in EU HH air-transport expenditure.
    - 90% of freed budget shifts into rail/other land transport.
    - Full monetary rebound of any remaining savings.

    Structural:
        - Z, x0, A0, L0, S0 are left unchanged.
    """
    red = ["Air transport services"]
    inc = ["Railway transportation services", "Other land transportation services"]
    return Intervention(
        region_prod=["EU"],
        region_cons=["EU"],
        Reduction_A=1.0,
        Reduction_S=1.0,
        Reduction_Y=0.80,  # base 20% reduction
        shift_deflation=0.90,
        products_reduce=make_products_mask(A, red),
        products_increase=make_products_mask(A, inc),
        sectors_target_AS=np.zeros(200, dtype=bool),
        name="transport_modal_shift_air_to_rail_10",
        description=(
            "Reduce EU HH air travel by 20% and shift 90% of freed budget into "
            "rail/land transport; remaining savings rebound to marginal basket."
        ),
        rebound_share=1.0,  # MC changes this
        penetration=1.0,
        change_Z=False,
        change_S=False,
    )


def home_appliance_efficiency_electricity_5(A, regions):
    """
    Household electricity-use efficiency scenario (Y-only).

    - 10% cut in EU HH electricity purchases.
    - No explicit shift to substitutes.
    - Full monetary rebound of freed budget.

    Structural:
        - Z, x0, A0, L0, S0 are left unchanged.
    """
    red = [
        "Distribution and trade services of electricity",
        "Transmission services of electricity",
        "Electricity nec",
        "Electricity by coal",
        "Electricity by gas",
        "Electricity by petroleum and other oil derivatives",
        "Electricity by hydro",
        "Electricity by wind",
        "Electricity by solar photovoltaic",
        "Electricity by biomass and waste",
        "Electricity by nuclear",
        "Electricity by Geothermal",
        "Electricity by tide, wave, ocean",
        "Electricity by solar thermal",
    ]
    return Intervention(
        region_prod=["EU"],
        region_cons=["EU"],
        Reduction_A=1.0,
        Reduction_S=1.0,
        Reduction_Y=0.90,
        shift_deflation=1.0,
        products_reduce=make_products_mask(A, red),
        products_increase=np.zeros(200, dtype=bool),
        sectors_target_AS=np.zeros(200, dtype=bool),
        name="home_appliance_efficiency_electricity_5",
        description=(
            "10% cut in EU household electricity purchases; no explicit shift; "
            "full rebound of freed budget."
        ),
        rebound_share=1.0,
        penetration=1.0,
        change_Z=False,
        change_S=False,
    )


# -------------------------
# PRODUCTION-SIDE INTERVENTIONS (S-only)
# -------------------------



def lower_beef_emissions(A, regions):
    """
    Production-side S-only intervention lowering beef emission intensities.

    - Adjusts the S(GHG) row for beef sectors and reduces by 35% (factor 0.65).
    - No change to A, Z, x or Y.
    - No rebound or penetration; production-side only.
    """
    # Beef sector mask – adjust as needed once you inspect exact EXIO names.
    beef_sectors = [
        "Products of meat cattle",
         "Meat products nec",
         "Animal products nec",
         "Cattle"]
    return Intervention(
        region_prod=["EU"],        # used only for reporting; S-change is global over beef sectors
        region_cons=["EU"],
        Reduction_A=1.0,
        Reduction_S=0.65,         # 35% reduction in S
        Reduction_Y=1.0,
        shift_deflation=1.0,
        products_reduce=make_products_mask(A, beef_sectors),
        products_increase=np.zeros(200, dtype=bool),
        sectors_target_AS=np.zeros(200, dtype=bool),
        name="lower_beef_emissions",
        description="Reduce GHG S-intensity for beef sectors by 35%; production-side S-only.",
        rebound_share=0.0,
        penetration=1.0,
        change_Z=False,
        change_S=True,
    )


# -------------------------
# Registry
# -------------------------

ALL = [
    # consumer
    diet_shift_vegetarian_20,
    meat_switch_beef_to_lower_intensity_30,
    reduce_longhaul_air_travel_15,
    transport_modal_shift_air_to_rail_10,
    home_appliance_efficiency_electricity_5,
    # production (S-only)
    lower_beef_emissions,
]


def combined_intervention(A, regions):
    """Marker/factory for the manuscript's simultaneous Z+Y+S scenario.

    The runner applies diet, transport and beef components concurrently; the
    two demand components share one penetration and one rebound draw.
    """
    return (diet_shift_vegetarian_20(A, regions),
            transport_modal_shift_air_to_rail_10(A, regions),
            lower_beef_emissions(A, regions))
