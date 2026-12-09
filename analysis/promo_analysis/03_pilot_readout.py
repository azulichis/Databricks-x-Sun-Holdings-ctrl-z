# Databricks notebook source
# MAGIC %md
# MAGIC # 3. Pilot readout
# MAGIC
# MAGIC **What it does:** when the pilot ends, it compares each offer against control with randomization inference, measures the incremental contribution,
# MAGIC watches for cannibalization of other dayparts, applies the **scale / stop / inconclusive** rule, and suggests which stores respond most
# MAGIC (uplift targeting, Ascarza 2018).
# MAGIC
# MAGIC **DEMO mode (`DEMO = True`):** builds an example pilot to show what the result looks like. **Those numbers are not real and must not be reported.**
# MAGIC With real data: `DEMO = False`, the pilot dates, and the assignment table from notebook 2.

# COMMAND ----------

import numpy as np, pandas as pd
import sys, os
# model_lib.py must be a FILE (not a notebook) in this same folder. This adds the notebook's folder to the path.
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import model_lib as L

DEMO = True                              # True = dry run with MADE-UP data; False = real pilot
DEMO_SCENARIO = "gana"                   # "gana" (wins) | "no_concluyente" (inconclusive) | "pierde" (loses)  (only changes the dry run)
TARGET_DAYPART = "3_afternoon"
PRE = ("2026-09-07", "2026-10-04")      # 4 weeks before the pilot
POST = ("2026-10-05", "2026-11-29")     # pilot weeks
ASSIGNMENT_TABLE = "tacobueno.discounting_gold.promo_pilot_assignment"
MARGINS = (0.55, 0.65, 0.75)            # ASSUMPTION: with no cost data, the decision is shown with three margins
HURDLE = 0.0                            # minimum incremental contribution to scale (dollars per store per week)
STRATA = "vol_t"

# Dry-run worlds: the offer does what the dictionary says (lift u = relative increase in checks). ALL OF IT IS MADE UP.
_A10 = {"kind": "pct", "d": 0.10, "tau": 0.10}
_B = {"kind": "free", "item_price": 2.0, "tau": 0.10, "e": 0.73, "kappa": 0.3}
DEMO_SCENARIOS = {
    "gana":           ({"A": {**_A10, "u": 0.07}, "B": {**_B, "u": 0.05}}, 0.15),                               # both add traffic
    "no_concluyente": ({"A": {**_A10, "u": 0.02}, "B": {**_B, "u": 0.02}}, 0.15),                               # they pay off, but barely
    "pierde":         ({"A": {"kind": "pct", "d": 0.20, "tau": 0.20, "u": 0.01}, "B": {**_B, "u": 0.0}}, 0.30), # deep discount, no traffic
}

# COMMAND ----------

if DEMO:
    try:                                  # if you already saved the assignment from notebook 2, the dry run uses your real stores
        base = spark.table(ASSIGNMENT_TABLE).toPandas()
    except Exception:
        rng = np.random.default_rng(8)
        base = pd.DataFrame({"store_id": range(113), "weekly_checks": rng.uniform(130, 600, 113), "avg_ticket": rng.normal(14.2, 1.1, 113),
                             "idle_index": rng.uniform(0.2, 0.6, 113)})
        base["vol_t"] = pd.qcut(base["weekly_checks"], 3, labels=False)
        base = L.stratified_assignment(base, ["vol_t"], seed=8)
    offers, cannibal = DEMO_SCENARIOS[DEMO_SCENARIO]
    pilot = L.simulate_pilot_offers(base, offers, cannibal=cannibal)
    print(f"*** DRY RUN ('{DEMO_SCENARIO}'): MADE-UP data, NOT real results ***")
else:
    assigned = spark.table(ASSIGNMENT_TABLE).toPandas()
    sales = spark.sql(L.pilot_store_sql(TARGET_DAYPART, PRE, POST)).toPandas().astype(float)
    pilot = assigned.merge(sales, on="store_id", how="inner")
    print(f"{len(pilot)} stores with data | {pilot['arm'].value_counts().to_dict()}")

out = L.store_outcomes(pilot, MARGINS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Results per offer
# MAGIC Each row is the difference between the offer and control (95% bootstrap confidence interval, and p from re-randomization within strata).
# MAGIC - `ln_checks` and `ln_net`: relative change (0.05 ≈ +5%) in checks and in the daypart's net sales.
# MAGIC - `dcontrib_m*`: change in weekly contribution per store (dollars), with each margin. **This is the decision metric.**
# MAGIC - `ln_net_other`: sales in the store's other dayparts; a negative value suggests cannibalization.

# COMMAND ----------

metrics = ["ln_checks", "ln_net"] + [f"dcontrib_m{int(m*100)}" for m in MARGINS] + ["ln_net_other"]
rows = []
for arm in sorted(set(out["arm"]) - {"control"}):
    for y in metrics:
        e = L.did_effect(out, y, treat=arm, strata_col=STRATA if STRATA in out else None, n_perm=3000, n_boot=2000)
        rows.append({"offer": arm, "metric": y, **{k: round(v, 4) for k, v in e.items() if k in ("estimate", "ci_low", "ci_high", "p_value")},
                     "decision": L.decision(e, HURDLE) if y.startswith("dcontrib") else ""})
res = pd.DataFrame(rows)
display(res)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Decision rule
# MAGIC - **SCALE:** the whole interval of the incremental contribution is above 0 with the assumed margin.
# MAGIC - **STOP:** the whole interval is below 0.
# MAGIC - **INCONCLUSIVE:** the interval crosses 0. Extend the pilot or redesign the offer.
# MAGIC
# MAGIC If the decision changes across margins, the offer depends on cost: ask the client for it before scaling.

# COMMAND ----------

summary = res[res["metric"].str.startswith("dcontrib")].pivot(index="offer", columns="metric", values="decision")
display(summary.reset_index())

# COMMAND ----------

# MAGIC %md
# MAGIC ## Which stores respond most? (exploratory)
# MAGIC Each store's effect is predicted from store variables (volume, ticket, idleness) using cross-validation: the effect of the half
# MAGIC "most sensitive" vs. the other half is measured only on stores the model did not see. With ~40 stores per arm power is low:
# MAGIC if `p_value` is high, there is **no** evidence that some stores respond more than others, so scale evenly or repeat the pilot.

# COMMAND ----------

X_COLS = [c for c in ("idle_index", "weekly_checks", "avg_ticket") if c in out]
het = []
for arm in sorted(set(out["arm"]) - {"control"}):
    h = L.uplift_targeting(out, X_COLS, "ln_checks", treat=arm, n_perm=300)
    het.append({"offer": arm, **{k: round(v, 4) for k, v in h.items() if k != "predicted_uplift"}})
display(pd.DataFrame(het))
