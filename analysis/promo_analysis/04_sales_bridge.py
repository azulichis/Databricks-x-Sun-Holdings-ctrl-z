# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 4. Sales bridge: traffic, basket, mix, price, and discounts
# MAGIC
# MAGIC **What it answers:** between two comparable periods, where does the change in average check and net sales come from?
# MAGIC It is split into **traffic** (more or fewer checks), **basket** (more or fewer units per check), **mix** (which products sell),
# MAGIC **list price**, **new or retired products**, and **discounts** (coupons, check discounts, other).
# MAGIC
# MAGIC **Why it matters:** the recorded check rises much more than the net check. This bridge shows how much of the increase is list price
# MAGIC (which does not depend on any promotion) and how much is customer behavior.
# MAGIC
# MAGIC **How it reconciles:** all bars add up exactly to the change in `fact_check.net_sales`. Same rule as the dashboards:
# MAGIC no voided checks, only analysis-ready rows, and no employee meals (`promo_program = 'FREE'`).
# MAGIC
# MAGIC **What it does NOT do:** it does not say what caused the price change or whether a promotion worked; it describes where the change comes from.
# MAGIC Requires `model_lib.py` in the same folder (Dec 8 version or later).

# COMMAND ----------

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import sys, os
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import importlib, model_lib as L
importlib.reload(L)

# Windows of 4 full weeks (Monday to Sunday) with the same holiday (Labor Day) in both.
WINDOWS = {
    "Sep 2025 vs Sep 2026": (("2025-09-01", "2025-09-28"), ("2026-08-31", "2026-09-27")),
}
LEVEL = "menu_item"          # "menu_item" (finer) or "report_group" (more robust if product names changed)
WRITE_TABLE = False          # True: saves the bridge to tacobueno.discounting_gold.tb_sales_bridge

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Datos
# MAGIC Two small queries (only the 8 weeks of the windows). Products are identified by **name**, not by POS code, because the code format changed on July 19-20, 2026.

# COMMAND ----------

results = {}
for name, (base, comp) in WINDOWS.items():
    items = spark.sql(L.bridge_items_sql(base, comp)).toPandas()
    checks = spark.sql(L.bridge_checks_sql(base, comp)).toPandas()
    results[name] = L.sales_bridge(items, checks, LEVEL)
    s = results[name]["summary"]
    print(f"{name}: {s['checks_base']:,.0f} -> {s['checks_comp']:,.0f} checks | net check {s['aov_base']:.2f} -> {s['aov_comp']:.2f} ({s['aov_change']:+.1%}) "
          f"| unexplained difference {s['reconciliation_gap']:.6f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) Period summary
# MAGIC Check that the change in net check is similar to the *Comparable Sales* dashboard (+8.5% comparing September 2025 to August 2026; this window is different, so it will not be identical).
# MAGIC `continuing_share_of_comp_gross` is the share of the new period's sales that comes from products that existed in the base period: below ~90%, the mix and price effects become less reliable.

# COMMAND ----------

for name, r in results.items():
    s = pd.Series(r["summary"]).rename(name)
    display(s.to_frame().reset_index().rename(columns={"index": "metric"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Quality checks
# MAGIC - `unnamed_gross_share_*`: share of sales whose product has no name or group in `dim_item` (grouped as "(no name)"). If it is high, the mix and new-product effects become less reliable.
# MAGIC - `reconciliation_gap` must be 0. `item_discount_*` shows the item-level discount of the previous POS (it only exists before the migration).

# COMMAND ----------

for name, r in results.items():
    s = r["summary"]
    print(f"{name}: sales without a product name base {s['unnamed_gross_share_base']:.1%} / new {s['unnamed_gross_share_comp']:.1%} | "
          f"continuing-product coverage {s['continuing_share_of_comp_gross']:.1%} | unexplained difference {s['reconciliation_gap']:.6f}")
n_bad = int((items["units"].astype(float) <= 0).sum())
print(f"Product rows with units <= 0: {n_bad}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Average check bridge (dollars per check)
# MAGIC Each bar is its contribution to the difference between the base period's net check and the new period's.

# COMMAND ----------

for name, r in results.items():
    a = r["aov"]; s = r["summary"]
    display(a.round(4))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    short = ["Basket", "Mix", "List price", "New/retired products", "Coupons", "Check discounts", "Other"]
    L.waterfall(ax, short, a["usd_per_check"].tolist(), "Base check", "New check", s["aov_base"], fmt="{:,.2f}",
                title=f"Average net check bridge: {name}", unit="USD per check")
    plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Total net sales bridge (dollars)
# MAGIC Same as above, but multiplied by the new period's checks, plus the **traffic** effect (more or fewer checks at the base check).

# COMMAND ----------

for name, r in results.items():
    t = r["total"]; s = r["summary"]
    display(t.round(4))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    short = ["Traffic", "Basket", "Mix", "List price", "New/retired products", "Coupons", "Check discounts", "Other"]
    L.waterfall(ax, short, (t["usd"] / 1e3).tolist(), "Base sales", "New sales", s["net_sales_base"] / 1e3, fmt="{:,.0f}",
                title=f"Net sales bridge: {name}", unit="thousands of USD")
    plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5) Which products went up in price
# MAGIC Change in average list price per product (only products sold in both periods), sorted by sales in the new period.

# COMMAND ----------

for name, r in results.items():
    it = r["items"]
    cols = [c for c in ["report_group", "menu_item"] if c in it.columns] + ["units_comp", "gross_comp", "price_base", "price_comp", "price_change"]
    display(it[cols].head(25).round(3))
    print(f"Price change weighted by the new period's units: {r['summary']['price_index']:+.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6) How to read it (and how not to)
# MAGIC - **List price** is how much the check would have risen even if customers bought the same things. There were two chain-wide price increases (Apr 21, 2025 and Jul 6, 2026); the 2026 one falls inside this comparison.
# MAGIC - **Basket and mix** are customer behavior (and combos and offers), but **cannot be attributed to a promotion**: everything changed at once and there are no control stores.
# MAGIC - **Coupons and check discounts** show how much the cost of discounts per check changed; a positive sign means less was discounted than in the base period.
# MAGIC - **Other** is what is left: lines without a price, rounding, and any item-level discount from the previous POS not in the two previous columns. In `summary`, `item_discount_base` and `item_discount_comp` show how much it was.
# MAGIC - If `continuing_share_of_comp_gross` is low, run it again with `LEVEL = "report_group"`.

# COMMAND ----------

if WRITE_TABLE:
    out = pd.concat([r["total"].assign(window=n) for n, r in results.items()], ignore_index=True)
    spark.createDataFrame(out).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.tb_sales_bridge")