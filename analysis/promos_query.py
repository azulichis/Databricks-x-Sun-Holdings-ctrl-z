# Databricks notebook source
# MAGIC %md
# MAGIC # Combos: composition, economics, and price proposal
# MAGIC Analyzes the combos of the current POS: which products and drinks each combo includes ($0 lines on the same check),
# MAGIC how much net revenue each one generates, and the price history of Combo 2 to evaluate a price increase.

# COMMAND ----------

# DBTITLE 1,Picks per combo ($0 lines)
from pyspark.sql import functions as F

# Base: POS lines and parent-child pairing of combos (current POS)
lines = spark.table("tacobueno.discounting_silver.tb_transactions_clean")

# Parent: combos with a real price; only checks with ONE distinct combo
# (avoids assigning picks to the wrong combo when a check has 2+ combos)
combos = (
    lines
    .where((F.col("pos_regime") == "current") & (F.col("report_group") == "(M) Combos")
           & (F.col("menu_price") > 0) & (~F.col("is_coupon_line")))
    .groupBy("store_id", "txn_date", "check_number")
    .agg(F.countDistinct("menu_item").alias("n_combos"), F.first("menu_item").alias("combo"))
    .where(F.col("n_combos") == 1)
    .select("store_id", "txn_date", "check_number", "combo")
)

# Children (current POS): options included in the combo = $0 lines on the same check
# (product choice, drink size, sauces). The '(combo)' suffix and
# is_component_line ONLY exist in legacy; in current the picks are $0 lines without a suffix.
children = lines.where(
    (F.col("menu_price") == 0) & F.col("menu_item").isNotNull()
    & (~F.col("is_coupon_line")) & (~F.col("is_donation"))
).select("store_id", "txn_date", "check_number", "menu_item")

# Pairing: each pick joined to the combo of its check
picks = (children.join(combos, ["store_id", "txn_date", "check_number"])
    .select("combo", "store_id", "txn_date", "check_number",
            F.col("menu_item").alias("pick")))

display(picks.limit(20))

# COMMAND ----------

# DBTITLE 1,Economics per combo (price, revenue, discount)
from pyspark.sql import functions as F

# Economics per combo: units sold, price, gross revenue, discount, and net.
# Note: there is no cost data, so 'net' = revenue minus discounts (not real profit).
combo_sales = (
    lines
    .where((F.col("pos_regime") == "current") & (F.col("report_group") == "(M) Combos")
           & (F.col("menu_price") > 0) & (~F.col("is_coupon_line")))
    .groupBy(F.col("menu_item").alias("combo"))
    .agg(
        F.sum("quantity").alias("units"),
        F.countDistinct("store_id", "txn_date", "check_number").alias("checks"),
        F.round(F.sum("gross_amount"), 2).alias("gross"),
        F.round(F.sum("discount_amount"), 2).alias("discount"),
        F.round(F.sum("gross_amount") - F.sum("discount_amount"), 2).alias("net"),
        F.round(F.avg("menu_price"), 2).alias("avg_price"),
        F.min("txn_date").alias("first_sold"),
        F.max("txn_date").alias("last_sold"),
    )
    .withColumn("avg_net_price", F.round(F.col("net") / F.col("units"), 2))
    .orderBy(F.desc("net"))
)
display(combo_sales)

# COMMAND ----------

# DBTITLE 1,Products sold inside combos (total)
from pyspark.sql import functions as F

# Units of each product sold INSIDE combos (all combos together).
# 'Modifier (NR)' is excluded because it is a generic modifier line, not a product.
productos_en_combo = (
    picks
    .where(F.col("pick") != "Modifier (NR)")
    .groupBy("pick")
    .agg(
        F.count("*").alias("unidades_en_combo"),
        F.countDistinct("store_id", "txn_date", "check_number").alias("cuentas"),
        F.countDistinct("combo").alias("en_combos"),
        F.min("txn_date").alias("first_seen"),
        F.max("txn_date").alias("last_seen"),
    )
    .orderBy(F.desc("unidades_en_combo"))
)
display(productos_en_combo)

# COMMAND ----------

# DBTITLE 1,How to read it, corrected (products in combos)
# MAGIC %md
# MAGIC # How to read "Products sold inside combos" (corrected rules, 2026-12-07)
# MAGIC
# MAGIC * **Units = pieces served, not orders.** Combo 2 includes 3 Beef Crispy Tacos per check; the Party Combo includes ~2.2 Party Burritos + ~2.2 Party Tacos. The table is useful for production/purchasing, NOT as a ranking of customer preference.
# MAGIC * **A single dominant color = fixed content** (menu design, not a choice). E.g.: Beef Mucho Nachos (88,462 units, 100% Combo 3). In Combo 1 the three dishes are fixed, ~1 per check (Muchaco 237,593 / Bean Burrito 231,840 / Crispy Taco 220,949 over 219,053 checks; 91.5% include all three): there is no "most ordered" item inside the combo.
# MAGIC * **Colors spread evenly** = it goes with the whole menu or is content of several combos. E.g.: Original Salsa (no combo exceeds 21% of its units).
# MAGIC * **Shows up where it does not belong = customer choice (substitution).** E.g.: Beef Soft Taco in Combo 6 (546 units) and Party (277) — it is the favorite substitution (18,549 substitutions in Combo 1).
# MAGIC * **Party Burrito / Party Taco: 87-88% of their units come from the Party Combo.** If the LTO is retired, those products lose almost all their volume at once.
# MAGIC * **The real customer choice** lives in the cell "Picks by decision type + drink mix": small drink 53-59% (74% in Party), sides in ~8% of checks, sauces in ~4%.
# MAGIC * Combo revenue is NOT inflated by the picks: the $0 child lines add up to $0; the money comes only from the parent combo line.

# COMMAND ----------

# DBTITLE 1,Composition of each combo (by category)
from pyspark.sql import functions as F

lines = spark.table("tacobueno.discounting_silver.tb_transactions_clean")

# Parent: check with ONE distinct combo (current POS)
combos = (
    lines
    .where((F.col("pos_regime") == "current") & (F.col("report_group") == "(M) Combos")
           & (F.col("menu_price") > 0) & (~F.col("is_coupon_line")))
    .groupBy("store_id", "txn_date", "check_number")
    .agg(F.countDistinct("menu_item").alias("n_combos"), F.first("menu_item").alias("combo"))
    .where(F.col("n_combos") == 1)
    .select("store_id", "txn_date", "check_number", "combo")
)

# Composition of each combo: which options it includes, grouped by category.
# The category (report_group) comes from dim_item through the pick's pos_code.
dim_cat = spark.table("tacobueno.discounting_dim.dim_item").select(
    "pos_code", F.col("report_group").alias("categoria"))

children2 = lines.where(
    (F.col("menu_price") == 0) & F.col("menu_item").isNotNull()
    & (~F.col("is_coupon_line")) & (~F.col("is_donation"))
).select("store_id", "txn_date", "check_number", "menu_item", "pos_code")

picks_full = (
    children2
    .join(combos, ["store_id", "txn_date", "check_number"])
    .join(dim_cat, "pos_code")
    .withColumn("pick", F.regexp_replace("menu_item", r"\s*\(combo\)\s*$", ""))
    .where(F.col("pick") != "Modifier (NR)")
)

composicion = (
    picks_full.groupBy("combo", "categoria", "pick")
    .agg(F.count("*").alias("unidades"),
         F.countDistinct("store_id", "txn_date", "check_number").alias("cuentas"))
)
cat_tot = composicion.groupBy("combo", "categoria").agg(F.sum("unidades").alias("total_cat"))
composicion = (
    composicion.join(cat_tot, ["combo", "categoria"])
    .withColumn("share_opcion", F.round(F.col("unidades") / F.col("total_cat"), 4))
    .orderBy("combo", "categoria", F.desc("unidades"))
)
display(composicion)

# COMMAND ----------

# DBTITLE 1,Picks by decision type + drink mix
from pyspark.sql import functions as F

# Picks classified by the customer's decision type
picks_typed = picks_full.withColumn("tipo",
    F.when(F.col("categoria").isin("(I) Paper", "(M) Beverages"), "Bebida")
     .when(F.col("categoria") == "(M) Condiments", "Salsa/Condimento")
     .when(F.col("categoria") == "(M) Sides", "Side")
     .otherwise("Alimento (base/sustitución)"))

combo_n = picks_full.groupBy("combo").agg(
    F.countDistinct("store_id", "txn_date", "check_number").alias("n_cuentas"))

picks_tipo = (picks_typed.groupBy("combo", "tipo")
    .agg(F.count("*").alias("unidades"),
         F.countDistinct("store_id", "txn_date", "check_number").alias("cuentas"))
    .join(combo_n, "combo")
    .withColumn("por_cuenta", F.round(F.col("unidades") / F.col("n_cuentas"), 2))
    .orderBy("combo", F.desc("unidades")))
display(picks_tipo)

# The real choice: drink mix per combo
beb = picks_typed.where(F.col("tipo") == "Bebida")
beb_mix = (beb.groupBy("combo", "pick").agg(F.count("*").alias("unidades")))
beb_tot = beb.groupBy("combo").agg(F.count("*").alias("total_beb"))
bebida_mix = (beb_mix.join(beb_tot, "combo")
    .withColumn("share_bebida", F.round(F.col("unidades") / F.col("total_beb"), 4))
    .orderBy("combo", F.desc("unidades")))
display(bebida_mix)

# COMMAND ----------

# DBTITLE 1,Combo 2 price increase proposal
from pyspark.sql import functions as F

# Proposal: raise the price of Combo 2 (3 Beef Crispy Tacos + drink, ~$9.07)
# Monthly history: if the price already changed in some month, that shows the real elasticity.
c2 = (lines.where((F.col("pos_regime") == "current") & (F.col("menu_item") == "Combo 2 (NR)")
      & (F.col("menu_price") > 0) & (~F.col("is_coupon_line"))))

mensual = (c2.groupBy("month_year")
    .agg(F.sum("quantity").alias("unidades"),
         F.countDistinct("store_id", "txn_date", "check_number").alias("cuentas"),
         F.round(F.avg("menu_price"), 2).alias("precio_prom"),
         F.round(F.sum("gross_amount") - F.sum("discount_amount"), 0).alias("neto"))
    .orderBy("month_year"))
display(mensual)

# Menu price points (by drink size)
display(c2.groupBy("menu_price").agg(F.count("*").alias("lineas")).orderBy("menu_price"))

# COMMAND ----------

# DBTITLE 1,Conclusion of the findings
# MAGIC %md
# MAGIC # Conclusion of the findings
# MAGIC
# MAGIC * The combo with the highest **net revenue** is **Combo 1** ($2.60M, 25% of total combo revenue).
# MAGIC * That combo sells **Bean Burrito + Beef Crispy Taco + Beef Muchaco** as fixed content: **91.5% of checks include all three dishes** (~1 of each per check, by menu design — not a customer choice).
# MAGIC * For drinks, the **Small Drink Paper** is the favorite (**54%** in Combo 1; 53-59% across all combos), followed by medium (26%) and large (16%); the combo price scales with size ($9.65 / $10.33 / $11.16).
