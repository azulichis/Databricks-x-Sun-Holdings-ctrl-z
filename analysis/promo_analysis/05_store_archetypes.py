# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 5. Store archetypes (PCA + clustering)
# MAGIC
# MAGIC **What it answers:** are the 119 stores all alike, or are there a few store types? They are grouped by their operating profile:
# MAGIC size, check, basket, hours (morning, lunch, afternoon, dinner, late), weekend, channel, and promotion use.
# MAGIC
# MAGIC **What it is for:** (1) using the archetype as a stratum when assigning stores in the pilot, (2) reading the pilot by store type,
# MAGIC (3) saying in one sentence what types of store the chain has.
# MAGIC
# MAGIC **Method:** variables clipped at the 2nd and 98th percentiles and standardized, **PCA** (keeps 85% of the variance), **K-means** on the components,
# MAGIC `k` chosen by **silhouette** (at most 5 groups, at least 5 stores per group) and **stability** (adjusted Rand index across restarts).
# MAGIC
# MAGIC **What it does NOT do:** it does not say which store responds best to a promotion; the pilot measures that. It is different from the daily sales drivers PCA (Santi): here each row is a store.

# COMMAND ----------

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import sys, os
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import importlib, model_lib as L
importlib.reload(L)

PROFILE_START, PROFILE_END = "2026-02-01", "2026-09-27"   # stable current POS, without the migration (Nov 2025 to Jan 2026)
MIN_CHECKS = 2000                                          # stores with very few checks do not have a reliable profile
MAX_K = 5
ASSIGNMENT_TABLE = "tacobueno.discounting_gold.promo_pilot_assignment"   # from section 3 of notebook 2 (optional)
WRITE_TABLE = False                                        # True: saves to tacobueno.discounting_gold.promo_store_archetypes

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Profile of each store
# MAGIC Same rule as the dashboards: no voids, only analysis-ready rows, and no employee meals.

# COMMAND ----------

raw = spark.sql(L.store_profile_sql(PROFILE_START, PROFILE_END)).toPandas()
feat = L.build_store_features(raw, min_checks=MIN_CHECKS)
print(f"{len(feat)} stores with a profile | channel variables used: {[c for c in feat.columns if c.startswith('share_channel_')]}")
display(feat.describe().T.round(3).reset_index().rename(columns={"index": "variable"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) PCA and choice of groups
# MAGIC For each number of groups, the table shows how separated they are (`silhouette`, higher is better) and how stable the result is (`stability_ari`, close to 1 is stable).
# MAGIC The best `silhouette` with at most 5 groups is chosen so each archetype can be explained in one sentence.

# COMMAND ----------

res = L.fit_archetypes(feat, max_k=MAX_K)
print(f"PCA: {res['n_components']} components explain {res['explained'][:res['n_components']].sum():.0%} of the variance | chosen k = {res['k']}")
display(res["selection"].round(3))
display(res["loadings"].round(3).reset_index().rename(columns={"index": "variable"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) The archetypes
# MAGIC Number 1 is the highest-volume group. The `tag` column sums up in words the two variables that most set the group apart from the chain average.

# COMMAND ----------

prof = L.describe_archetypes(res)
display(prof)
f = res["features"]
fig, ax = plt.subplots(figsize=(7, 5))
for a, g in f.groupby("archetype"):
    ax.scatter(g["pc1"], g["pc2"], s=30, alpha=.8, label=f"Archetype {a} ({len(g)} stores)")
ax.set_xlabel(f"Componente 1 ({res['explained'][0]:.0%})"); ax.set_ylabel(f"Componente 2 ({res['explained'][1]:.0%})")
ax.set_title("Stores on the first two components"); ax.legend(); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Link to the pilot
# MAGIC If you already saved the assignment from notebook 2, this shows how many stores of each archetype ended up in each arm. An archetype heavily concentrated in one arm
# MAGIC is a reason to redraw using `archetype` as an extra stratum.

# COMMAND ----------

try:
    asg = spark.table(ASSIGNMENT_TABLE).toPandas()
    merged = f[["store_id", "archetype"]].merge(asg[["store_id", "arm"]], on="store_id", how="inner")
    display(pd.crosstab(merged["archetype"], merged["arm"]).reset_index())
except Exception as e:
    print("No assignment table yet (run section 3 of notebook 2 with WRITE_TABLE = True):", str(e)[:120])

# COMMAND ----------

if WRITE_TABLE:
    spark.createDataFrame(f[["store_id", "archetype"]]).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.promo_store_archetypes")

# COMMAND ----------

# MAGIC %md
# MAGIC **To use them as strata in notebook 2:** join `promo_store_archetypes` to `st` on `store_id` and change the strata list to `["archetype", "vol_t"]`
# MAGIC (or `["vol_t", "idle_t", "archetype"]` if there are enough stores per cell). With 119 stores and 3 arms, stay at or below ~12 cells.