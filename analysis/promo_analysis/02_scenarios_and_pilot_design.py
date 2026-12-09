# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 2. Offer scenarios and pilot design
# MAGIC
# MAGIC **What it does:**
# MAGIC 1. Computes how much checks must rise for each offer to pay for itself (break-even).
# MAGIC 2. Estimates the dollars at stake per store if the offer adds no traffic.
# MAGIC 3. Randomly assigns stores to control / offer A / offer B, balanced.
# MAGIC 4. Computes how many stores and weeks are needed, using the baseline model to reduce noise.
# MAGIC
# MAGIC **Assumptions to replace with client data** (marked with `ASSUMPTION`): contribution margin, price and cost of the free
# MAGIC item, minimum purchase, redemption rate.

# COMMAND ----------

import numpy as np, pandas as pd
import sys, os
# model_lib.py must be a FILE (not a notebook) in this same folder. This adds the notebook's folder to the path.
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import model_lib as L

# --- design
TARGET_DAYPART = "3_afternoon"       # chosen in notebook 1: quiet but with volume
TRAIN_START, DATA_END = "2025-05-01", "2026-09-27"
MIN_WEEKLY_CHECKS = 30               # a store with fewer checks in the daypart does not enter the pilot
ARMS = ("control", "A", "B")
SEED = 2026
WRITE_TABLE = True                  # True: saves the assignment to tacobueno.discounting_gold.promo_pilot_assignment

# --- offer A: percent discount in the daypart
A_DISCOUNT = 0.10
# Observed reference (afternoon, Sep 2026): 3% of checks carry a coded coupon and 11.5% carry any discount.
# A 35% or 50% redemption would be far above anything seen today, so the central case is 10%.
A_TAU = (0.05, 0.10, 0.20)           # ASSUMPTION: share of the daypart's checks that redeem the offer
# --- offer B: free item with a minimum purchase
B_MIN_PURCHASE = 8.0                 # ASSUMPTION: minimum purchase in dollars (net check)
B_ITEM_PRICE = 2.0                   # ASSUMPTION: list price of the free item (e.g. a drink or a side)
B_TAU = (0.05, 0.10, 0.20)           # ASSUMPTION: redemption among eligible checks
KAPPA = 0.30                         # ASSUMPTION: share of redeemers who would have bought it anyway
MARGINS = (0.55, 0.65, 0.75)         # ASSUMPTION: contribution margin over list price (no cost data)

# COMMAND ----------

raw = spark.sql(L.panel_sql(TRAIN_START, DATA_END)).toPandas()
panel = L.complete_panel(raw)
opp = L.opportunity_table(panel, weeks=8)
elig = spark.sql(L.eligibility_sql(TARGET_DAYPART, B_MIN_PURCHASE, "2026-07-06", DATA_END)).toPandas().astype(float)
slot = opp[opp["daypart"] == TARGET_DAYPART].merge(elig, on="store_id", how="left")
slot["eligible_share"] = slot["eligible_share"].fillna(slot["eligible_share"].median())
slot = slot[slot["weekly_checks"] >= MIN_WEEKLY_CHECKS].reset_index(drop=True)
print(f"{len(slot)} stores with >= {MIN_WEEKLY_CHECKS} weekly checks in {TARGET_DAYPART}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Break-even (chain)
# MAGIC `u*` = relative increase in checks the offer needs so it does not lose contribution. Lower `u*` = an offer that is easier to justify.
# MAGIC - **A:** `u* = d·τ / (m − d·τ)`  (d = discount, τ = checks that redeem, m = margin).
# MAGIC - **B:** `u* = c / (m·T − c)`, with `c = τ·e·k`: e = eligible checks, k = expected cost per redemption (the item's variable cost, or its price if they would have bought it anyway).

# COMMAND ----------

T = float(slot["avg_ticket"].median()); e_med = float(slot["eligible_share"].median())
rows = []
for d in (0.05, 0.10, 0.15, 0.20):
    for tau in A_TAU:
        for m in MARGINS:
            rows.append({"offer": f"A {int(d*100)}% off", "redeem_rate": tau, "margin": m, "breakeven_uplift": float(L.breakeven_discount(m, d, tau))})
for tau in B_TAU:
    for m in MARGINS:
        rows.append({"offer": "B free item", "redeem_rate": tau, "margin": m,
                     "breakeven_uplift": float(L.breakeven_free_item(m, T, B_ITEM_PRICE, tau, e_med, KAPPA))})
be = pd.DataFrame(rows)
print(f"Median net check in the daypart: ${T:.2f} | checks eligible for B (minimum purchase ${B_MIN_PURCHASE:.0f}): {e_med:.0%}")
display(be.pivot_table(index=["offer", "redeem_rate"], columns="margin", values="breakeven_uplift").round(3).reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) Dollars at stake per store
# MAGIC `cost_if_no_lift_*` = what the offer costs each week if it does **not** add checks (the risk). `profit_at_*` = weekly contribution if checks rise by u.

# COMMAND ----------

m0, tauA, tauB = 0.65, A_TAU[1], B_TAU[1]
slot["be_A"] = L.breakeven_discount(m0, A_DISCOUNT, tauA)
slot["be_B"] = L.breakeven_free_item(m0, slot["avg_ticket"], B_ITEM_PRICE, tauB, slot["eligible_share"], KAPPA)
for u in (0.0, 0.03, 0.06, 0.10):
    slot[f"profit_A_u{int(u*100)}"] = L.profit_per_week_discount(slot["weekly_checks"], slot["avg_ticket"], m0, A_DISCOUNT, tauA, u)
    slot[f"profit_B_u{int(u*100)}"] = L.profit_per_week_free_item(slot["weekly_checks"], slot["avg_ticket"], m0, B_ITEM_PRICE, tauB, slot["eligible_share"], u, KAPPA)
exposure = pd.DataFrame({"offer": ["A", "B"],
    "weekly_cost_if_no_lift_per_store": [-slot["profit_A_u0"].median(), -slot["profit_B_u0"].median()],
    "weekly_cost_if_no_lift_all_stores": [-slot["profit_A_u0"].sum(), -slot["profit_B_u0"].sum()],
    "median_breakeven_uplift": [slot["be_A"].median(), slot["be_B"].median()]}).round(3)
print(f"With margin {m0:.0%} and redemption A {tauA:.0%} / B {tauB:.0%}")
display(exposure)
display(slot[["store_id", "weekly_checks", "avg_ticket", "idle_index", "eligible_share", "be_A", "be_B", "profit_A_u0", "profit_A_u6", "profit_B_u0", "profit_B_u6"]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Random store assignment
# MAGIC The unit is the **store**: the offer runs only in the target daypart and the main outcome is measured there; the store's other dayparts
# MAGIC watch for cannibalization. It is stratified by volume and idleness (`idle_index`), and the draw is repeated until it is well balanced (re-randomization).
# MAGIC Keep the seed: the assignment is reproducible. If your teammates deliver store archetypes (PCA or clustering), add them as `strata`.

# COMMAND ----------

st = slot.copy()
st["vol_t"] = pd.qcut(st["weekly_checks"], 3, labels=False, duplicates="drop")
st["idle_t"] = pd.qcut(st["idle_index"], 3, labels=False, duplicates="drop")
BAL_COLS = ["weekly_checks", "avg_ticket", "idle_index", "weekly_net_sales"]
assigned, used_seed, worst = L.best_assignment(st, ["vol_t", "idle_t"], BAL_COLS, ARMS, n_tries=300, seed=SEED)
print(f"Seed used: {used_seed} | worst |SMD| across arms: {worst:.3f} (below 0.1 is very well balanced)")
display(assigned["arm"].value_counts().rename_axis("arm").reset_index(name="stores"))
display(L.balance_table(assigned, BAL_COLS).round(3))

# COMMAND ----------

if WRITE_TABLE:
    spark.createDataFrame(assigned).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.promo_pilot_assignment")
display(assigned[["store_id", "arm", "vol_t", "idle_t", "weekly_checks", "avg_ticket", "idle_index"]].round(3))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Pilot size (power)
# MAGIC Pilots are simulated on a past period (14 weeks the model did not see): stores are drawn, a known increase in checks is injected, and we test
# MAGIC whether it is detected. **Minimum detectable effect (MDE)** = the smallest increase detected 80% of the time.
# MAGIC `raw` compares against each store's previous 4 weeks; `adjusted` compares against the model forecast (less noise, fewer stores).
# MAGIC Alpha is 0.025 because each offer is compared against control (two comparisons).

# COMMAND ----------

ev = L.evaluate_baseline(panel, holdout_weeks=14, target="checks")
# Fine grid of effects (2% to 10%): with a coarse grid the MDE can only be 3%, 5%, 8%... and the zone where break-even falls is lost.
# 37 = stores per arm with 3 arms (113/3). 56 = stores per arm if only ONE offer is tested against control (113/2).
pt = L.power_table(ev["weekly"], TARGET_DAYPART, windows=(4, 6, 8), n_grid=(25, 37, 56),
                   effects=(0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10), n_sim=400, alpha=0.025)
mde = L.mde_from_power(pt)
display(mde.pivot_table(index=["weeks", "stores_per_arm"], columns="metric", values="mde").reset_index())

# COMMAND ----------

n_arm = int(assigned["arm"].value_counts().min())
print(f"With {n_arm} stores per arm:")
chosen = mde[mde["stores_per_arm"] == min(mde["stores_per_arm"].unique(), key=lambda x: abs(x - n_arm))]
display(chosen)
print(f"Check increase each offer needs (break-even, margin {m0:.0%}): A {slot['be_A'].median():.1%} | B {slot['be_B'].median():.1%}")
print("Rule: if the pilot MDE is LARGER than break-even, the pilot cannot tell an offer that pays for itself from one that does not; "
      "extend it (more weeks) or measure with more stores.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5) Analysis variants to detect smaller increases
# MAGIC Three ways of analyzing the SAME simulated pilot are compared (same grid of effects and same alpha):
# MAGIC - **raw:** compares each store's change against its previous period (what we used above).
# MAGIC - **ancova:** the same, but adjusts with a regression for each store's recent trend.
# MAGIC - **paired:** pairs stores with a similar trend and randomizes the groups within each pair.
# MAGIC If `ancova` or `paired` lower the MDE, use them in the real pilot. `NaN` = no effect in the grid reached 80% power.

# COMMAND ----------

pt2 = L.power_table_methods(panel, TARGET_DAYPART, windows=(4, 6, 8), n_grid=(25, 37, 56),
                            effects=(0.02, 0.03, 0.04, 0.05, 0.06, 0.08), n_sim=300, alpha=0.025)
mde2 = L.mde_from_power(pt2)
display(mde2.pivot_table(index=["weeks", "stores_per_arm"], columns="metric", values="mde").reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6) Offer designer
# MAGIC Compares candidate offers with the same rules. Everything marked `ASSUMPTION` is replaced with client data.
# MAGIC - `breakeven_uplift`: increase in checks needed to not lose money.
# MAGIC - `share_of_redeemers_that_must_be_new`: out of every 100 customers who use the offer, how many must be customers who would NOT have come. Lower = easier to achieve.
# MAGIC - `pilot_cost_if_no_lift`: the most the pilot costs if the offer adds no checks.
# MAGIC - `blind_zone_pp`: increases that already pay off but that the pilot cannot see (percentage points). Smaller = a more conclusive pilot.
# MAGIC A good offer to test: few new customers needed (under ~25%), a maximum cost the client accepts, and a small blind zone.

# COMMAND ----------

MDE_REF = 0.04      # MDE (raw, 6 weeks, ~37 stores per arm) from section 4; change it if your table says otherwise
MIN_PURCHASES = (8.0, 12.0)
e_by_min = {mp: float(spark.sql(L.eligibility_sql(TARGET_DAYPART, mp, "2026-07-06", DATA_END)).toPandas().astype(float)["eligible_share"].median())
            for mp in MIN_PURCHASES}
print("Eligible checks by minimum purchase:", {k: round(v, 2) for k, v in e_by_min.items()})
OFFERS = [
    {"name": "A1  10% off (10% redemption)",             "kind": "pct",  "d": 0.10, "tau": 0.10},
    {"name": "A2  20% off (10% redemption)",             "kind": "pct",  "d": 0.20, "tau": 0.10},
    {"name": "A3  20% off (20% redemption)",             "kind": "pct",  "d": 0.20, "tau": 0.20},
    {"name": f"B1  free taco, min. purchase ${MIN_PURCHASES[0]:.0f}", "kind": "free", "item_price": 2.0, "tau": 0.10, "e": e_by_min[MIN_PURCHASES[0]]},  # ASSUMPTION price
    {"name": f"B2  free taco, min. purchase ${MIN_PURCHASES[1]:.0f}", "kind": "free", "item_price": 2.0, "tau": 0.10, "e": e_by_min[MIN_PURCHASES[1]]},
    {"name": "C1  2-for-1 tacos (40% of checks with 2+ tacos)", "kind": "free", "item_price": 2.5, "tau": 0.10, "e": 0.40},                           # ASSUMPTION
]
cmp_ = pd.DataFrame([L.evaluate_offer(o, T, float(slot["weekly_checks"].median()), m0, mde=MDE_REF, stores=n_arm, weeks=6) for o in OFFERS])
display(cmp_.round(3))