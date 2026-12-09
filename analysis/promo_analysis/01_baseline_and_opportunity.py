# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 1. Demand baseline model and opportunity map
# MAGIC
# MAGIC **What it does:** predicts how many checks and how much net sales each store would have in each daypart **without** a new promotion,
# MAGIC and uses that to find where a promotion has room to add traffic (quiet dayparts with enough volume).
# MAGIC
# MAGIC **What it is for:** (1) choosing the pilot's dayparts and stores, (2) knowing how many dollars are at stake, (3) reducing noise when reading the pilot.
# MAGIC
# MAGIC **What it does NOT do:** it does not estimate whether a promotion works. That cannot be identified with this data; the pilot measures it.
# MAGIC
# MAGIC Requires `model_lib.py` in the same folder. Reads `tacobueno.discounting_dim.fact_check` and `dim_date`.

# COMMAND ----------

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import model_lib as L

TRAIN_START, DATA_END = "2025-05-01", "2026-09-27"   # since the promotion rate stabilizes (Apr 2025)
HOLDOUT_WEEKS = 8                                     # final weeks the model does not see, to measure its error
WRITE_TABLE = False                                   # True: saves the map to tacobueno.discounting_gold.promo_opportunity_slots

# COMMAND ----------

raw = spark.sql(L.panel_sql(TRAIN_START, DATA_END)).toPandas()
panel = L.complete_panel(raw)       # adds zeros for dayparts the store normally opens
print(f"{len(raw):,} rows -> {len(panel):,} with zeros | {panel.store_id.nunique()} stores | "
      f"{panel.txn_date.min().date()} a {panel.txn_date.max().date()}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## How good the model is
# MAGIC It is trained without the last weeks and compared against a simple benchmark (the average of the last 4 weeks for the same day, store, and daypart).
# MAGIC **WAPE** = total absolute error / total sales (lower is better). The weekly level per store and daypart is the one that matters for reading a pilot.

# COMMAND ----------

ev_checks = L.evaluate_baseline(panel, HOLDOUT_WEEKS, "checks")
ev_sales = L.evaluate_baseline(panel, HOLDOUT_WEEKS, "net_sales")
summary = pd.DataFrame([{k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k.startswith("wape") or k == "target"}
                        for e in (ev_checks, ev_sales)])
summary["gain_weekly_vs_naive"] = (1 - summary["wape_weekly_model"] / summary["wape_weekly_naive"]).round(3)
display(summary)

# COMMAND ----------

wk = ev_checks["weekly"].groupby("week_idx")[["y", "pred", "naive"]].sum()
wk.index = (L.ORIGIN + pd.to_timedelta(wk.index * 7, unit="D"))
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(wk.index, wk["y"], marker="o", label="Actual"); ax.plot(wk.index, wk["pred"], marker="s", label="Model"); ax.plot(wk.index, wk["naive"], ls="--", label="Benchmark")
ax.set_title("Weekly chain checks in the weeks the model did not see"); ax.legend(); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Opportunity map (store x daypart)
# MAGIC `idle_index` = 1 - (checks per day in the daypart / busiest daypart of the same store). 0 = the store's peak; close to 1 = very quiet.
# MAGIC **Hypothesis (the pilot tests it):** the quieter the daypart, the more room a promotion has to add traffic.
# MAGIC A good target daypart is quiet but has volume: with very few checks, the pilot detects nothing.

# COMMAND ----------

opp = L.opportunity_table(panel, weeks=8)
by_dp = (opp.groupby("daypart").agg(stores=("store_id", "nunique"), weekly_checks_per_store=("weekly_checks", "median"),
                                   avg_ticket=("avg_ticket", "median"), idle_index=("idle_index", "median"),
                                   discount_rate=("discount_rate", "median")).round(3))
display(by_dp.reset_index())

# COMMAND ----------

display(opp.sort_values(["daypart", "weekly_checks"], ascending=[True, False]).round(3))

# COMMAND ----------

if WRITE_TABLE:
    spark.createDataFrame(opp).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.promo_opportunity_slots")

# COMMAND ----------

# MAGIC %md
# MAGIC **How to choose the target daypart for notebook 2:** look for a daypart with a high `idle_index` (median above ~0.5) and
# MAGIC `weekly_checks_per_store` of at least ~30. With typical fast-food numbers, it is usually the afternoon (2 to 5 pm) or late night.

# COMMAND ----------

