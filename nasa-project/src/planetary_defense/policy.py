"""Three-tier observation policy, impact energy, telescope hours and priority queue."""

import numpy as np
import pandas as pd

from . import config as C
from .classification import crosses_earth_orbit

TIERS = ["Tier 1", "Tier 2", "Tier 3"]


def impact_energy_mt(diameter_km, v_inf_kms):
    """Kinetic energy (Mt TNT) of a rocky sphere hitting Earth: 1/2 m v^2, v = sqrt(v_inf^2 + 11.2^2) km/s."""
    v_impact_ms = np.sqrt(np.asarray(v_inf_kms) ** 2 + C.ESCAPE_VELOCITY_KMS ** 2) * 1e3
    mass = C.DENSITY_KG_M3 * np.pi / 6 * (np.asarray(diameter_km) * 1e3) ** 3
    return 0.5 * mass * v_impact_ms ** 2 / C.MT_TNT_J


def assemble(asteroids, diameters, scores, clusters, next_approach, v_inf) -> pd.DataFrame:
    """One row per asteroid with everything the policy needs."""
    df = (asteroids[["pdes", "full_name", "pha", "H", "moid_au", "condition_code", "first_obs", "class"]]
          .merge(diameters[["pdes", "diameter_km", "diameter_km_low", "diameter_km_high", "diameter_source", "out_of_domain"]], on="pdes", how="left")
          .merge(scores[["pdes", "pha_proba", "flagged"]], on="pdes", how="left")
          .merge(clusters[["pdes", "cluster"]], on="pdes", how="left")
          .merge(next_approach, left_on="pdes", right_index=True, how="left")
          .merge(v_inf, left_on="pdes", right_index=True, how="left"))
    df["full_name"] = df["full_name"].str.strip()
    df["first_obs"] = pd.to_datetime(df["first_obs"], errors="coerce")
    return df


def apply_policy(df: pd.DataFrame, extraction: pd.Timestamp, v_inf_default: float) -> tuple[pd.DataFrame, dict]:
    """Add impact energies, risk category, tier and reasons. Returns the table and the boolean rules (for analysis)."""
    df = df.copy()
    v_inf = df["v_inf_kms"].fillna(v_inf_default)
    df["impact_energy_Mt"] = impact_energy_mt(df["diameter_km"], v_inf)
    df["impact_energy_Mt_high"] = impact_energy_mt(df["diameter_km_high"], v_inf)

    close_orbit = df["moid_au"] <= C.MOID_MAX_AU
    probable = close_orbit & (df["diameter_km"] >= C.MIN_DIAMETER_KM)
    possible = close_orbit & ~probable & (df["diameter_km_high"] >= C.MIN_DIAMETER_KM)
    close_approach = df["closest_approach_LD"] < C.URGENT_APPROACH_LD
    uncertain_orbit = df["condition_code"] >= C.UNCERTAIN_CONDITION_CODE
    recent_discovery = df["first_obs"] >= extraction - pd.Timedelta(days=C.RECENT_DISCOVERY_DAYS)
    urgent = close_approach | uncertain_orbit | recent_discovery
    safety_net = recent_discovery & df["flagged"].fillna(False).astype(bool) & (df["diameter_km_high"] >= C.MIN_DIAMETER_KM)

    tier1 = probable & urgent
    tier2 = ~tier1 & (probable | possible | safety_net)
    df["tier"] = np.select([tier1, tier2], ["Tier 1", "Tier 2"], default="Tier 3")
    df["risk_category"] = np.select([probable, possible], ["Probable PHA", "Possible PHA"], default="—")

    def reasons(i):
        r = []
        if probable[i]: r.append("probable PHA")
        if possible[i]: r.append("possible PHA (upper bound)")
        if close_approach[i]: r.append(f"approach at {df.at[i, 'closest_approach_LD']:.1f} LD")
        if uncertain_orbit[i]: r.append(f"uncertain orbit (code {int(df.at[i, 'condition_code'])})")
        if recent_discovery[i]: r.append("recent discovery")
        if safety_net[i] and not (probable[i] or possible[i]): r.append("flagged by the model (step 5)")
        return " · ".join(r)

    df["reasons"] = [reasons(i) for i in df.index]
    rules = {"probable": probable, "possible": possible, "close_approach": close_approach,
             "uncertain_orbit": uncertain_orbit, "recent_discovery": recent_discovery, "safety_net": safety_net}
    return df, rules


def tier_of(moid_au: float, diameter_m: float, approach_ld: float, condition_code: int, flagged: bool) -> str:
    """Simplified tier of a single What-If asteroid (same thresholds as the catalogue policy)."""
    is_pha_rule = moid_au <= C.MOID_MAX_AU and diameter_m >= C.MIN_DIAMETER_KM * 1000
    urgent = approach_ld < C.URGENT_APPROACH_LD or condition_code >= C.UNCERTAIN_CONDITION_CODE
    if is_pha_rule and urgent:
        return "Tier 1"
    if is_pha_rule or flagged:
        return "Tier 2"
    return "Tier 3"


def telescope_hours(tier_counts) -> float:
    """Dedicated telescope hours per year for a number of objects per tier (team assumption)."""
    return sum(C.OBS_PER_YEAR[t] * n for t, n in dict(tier_counts).items()) * C.HOURS_PER_OBSERVATION


def policy_comparison(df: pd.DataFrame, asteroids: pd.DataFrame) -> pd.DataFrame:
    """Telescope hours and PHA coverage of four policies, with the same assumptions."""
    rule = crosses_earth_orbit(asteroids)
    h = C.HOURS_PER_OBSERVATION
    active = df["tier"] != "Tier 3"
    policies = pd.DataFrame([
        {"policy": "Monitor everything", "objects followed": len(df), "hours / year": len(df) * 1 * h,
         "official PHAs covered": df["pha"].sum(), "objects beyond the official list": int((~df["pha"]).sum())},
        {"policy": "Rule \"crosses Earth's orbit\"", "objects followed": int(rule.sum()), "hours / year": rule.sum() * 1 * h,
         "official PHAs covered": int(df.loc[rule.to_numpy(), "pha"].sum()),
         "objects beyond the official list": int((rule.to_numpy() & ~df["pha"]).sum())},
        {"policy": "Official PHA list", "objects followed": int(df["pha"].sum()), "hours / year": df["pha"].sum() * 2 * h,
         "official PHAs covered": int(df["pha"].sum()), "objects beyond the official list": 0},
        {"policy": "Our policy", "objects followed": int(active.sum()),
         "hours / year": telescope_hours(df["tier"].value_counts()),
         "official PHAs covered": int(df.loc[active, "pha"].sum()),
         "objects beyond the official list": int((active & ~df["pha"]).sum())},
    ]).set_index("policy")
    policies["annual cost (M$, assumption)"] = policies["hours / year"] * C.COST_PER_HOUR_USD / 1e6
    policies["% of official PHAs"] = policies["official PHAs covered"] / df["pha"].sum() * 100
    return policies


QUEUE_COLUMNS = ["rank", "tier", "pdes", "full_name", "risk_category", "reasons",
                 "diameter_km", "diameter_km_high", "diameter_source", "moid_au",
                 "closest_approach_LD", "closest_approach_date", "impact_energy_Mt_high", "pha_proba", "cluster", "pha"]


def priority_queue(df: pd.DataFrame) -> pd.DataFrame:
    """Whole catalogue ranked: tier, then most imminent approach, then pessimistic impact energy."""
    tier_rank = {"Tier 1": 0, "Tier 2": 1, "Tier 3": 2}
    queue = (df.assign(_tier=df["tier"].map(tier_rank),
                       _date=df["closest_approach_date"].fillna(pd.Timestamp("2100-01-01")))
             .sort_values(["_tier", "_date", "impact_energy_Mt_high"], ascending=[True, True, False])
             .drop(columns=["_tier", "_date"]))
    queue.insert(0, "rank", range(1, len(queue) + 1))
    return queue[QUEUE_COLUMNS]
