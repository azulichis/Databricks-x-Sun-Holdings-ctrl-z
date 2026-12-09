# Databricks notebook source
# MAGIC %md
# MAGIC # Exploratory data analysis (EDA): Taco Bueno transactions and discounts
# MAGIC **Author:** Azul
# MAGIC
# MAGIC **Sources:** `tacobueno.discounting_silver.tb_transactions_clean` and the star schema `tacobueno.discounting_dim`.
# MAGIC
# MAGIC **Sections**
# MAGIC 1. Data loading and quality
# MAGIC 2. Sales and discounts by item and store
# MAGIC 3. Seasonality (day, hour, and month)
# MAGIC 4. Best-selling products and their discounts
# MAGIC 5. Discount lines and coupons
# MAGIC 6. Check-level discounts and by channel
# MAGIC 7. POS migration validation (legacy → current)
# MAGIC 8. Anomalies and discount mechanisms of the current POS
# MAGIC
# MAGIC > Some cells use columns from an earlier version of silver and gold. They are marked with **NOTE**.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Data loading and quality

# COMMAND ----------

# DBTITLE 1,Load silver
df = spark.table("tacobueno.discounting_silver.tb_transactions_clean")

# COMMAND ----------

# DBTITLE 1,Preview
display(df)

# COMMAND ----------

# DBTITLE 1,Nulls per column
from pyspark.sql import functions as F

df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).show()

# COMMAND ----------

# DBTITLE 1,Total records
total_records = df.count()
print(f"Total records: {total_records}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Sales and discounts by item and store

# COMMAND ----------

# DBTITLE 1,Gross sales per item
total_sales_per_item = df.groupby("menu_item").sum("menu_price")
display(total_sales_per_item)

# COMMAND ----------

# DBTITLE 1,Average price per item
avg_sales_per_item = df.groupby("menu_item").avg("menu_price")
display(avg_sales_per_item)

# COMMAND ----------

# DBTITLE 1,Sales per store
sales_per_store = df.groupby("store_id").sum("menu_price")
sales_per_store = sales_per_store.orderBy(F.desc("sum(menu_price)"))
display(sales_per_store)

# COMMAND ----------

# DBTITLE 1,Total discount per item
# NOTE: `item_discount` no longer exists in silver (it is now `source_item_discount` or `discount_amount`).
df_total_discount_item = df.groupby("menu_item").sum("item_discount")

# COMMAND ----------

# DBTITLE 1,Discount ranking per item
# NOTE: `item_discount` no longer exists in silver (it is now `source_item_discount` or `discount_amount`).
df_total_discount_item = df_total_discount_item.orderBy(F.desc("sum(item_discount)"))
display(df_total_discount_item)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Seasonality
# MAGIC Sales by day of week, hour of day, and month. The calendar comes from `dim_date`.

# COMMAND ----------

# DBTITLE 1,Load dim_date
df_date = spark.table("tacobueno.discounting_dim.dim_date")

# COMMAND ----------

# DBTITLE 1,Preview of dim_date
display(df_date.head(5))

# COMMAND ----------

# DBTITLE 1,Drop month_year from silver (taken from dim_date)
df = df.drop("month_year")

# COMMAND ----------

# DBTITLE 1,Join transactions with the calendar
joined_data = df.join(df_date, df_date.full_date == df.txn_date, how="left")
display(joined_data)

# COMMAND ----------

# DBTITLE 1,Join sample
joined_data.head(5)

# COMMAND ----------

# DBTITLE 1,Sales per day of week
sales_per_day_of_week = joined_data.groupby("day_of_week_name").sum("menu_price")

# COMMAND ----------

# DBTITLE 1,Day-of-week ranking
sales_per_day_of_week_ordered = sales_per_day_of_week.orderBy(F.desc("sum(menu_price)"))
display(sales_per_day_of_week_ordered)

# COMMAND ----------

# DBTITLE 1,Join schema
joined_data.printSchema()

# COMMAND ----------

# DBTITLE 1,Transactions by day and hour
df_procesado = joined_data.withColumn("tiempo_dt", F.to_timestamp(F.col("begin_time"), "h:mm a"))
df_procesado = df_procesado.withColumn("hora_del_dia", F.hour("tiempo_dt"))

df_agrupado = df_procesado.groupBy("day_of_week_name", "hora_del_dia") \
                          .count() \
                          .orderBy("day_of_week_name", "hora_del_dia")

display(df_agrupado)

# COMMAND ----------

# DBTITLE 1,Sales per hour of day
df_procesado_horas = joined_data.withColumn("tiempo_dt", F.to_timestamp(F.col("begin_time"), "h:mm a"))
df_procesado_horas = df_procesado_horas.withColumn("hora_del_dia", F.hour("tiempo_dt"))

df_agrupado_horas = df_procesado_horas.groupBy("hora_del_dia").sum("menu_price")
df_agrupado_horas_ordered = df_agrupado_horas.orderBy("sum(menu_price)")
df_redondeado = df_agrupado_horas_ordered.withColumn("sum(menu_price)", F.round(F.col("sum(menu_price)"), 2))

display(df_redondeado)

# COMMAND ----------

# DBTITLE 1,Sales per month
sales_per_months = joined_data.groupby("month_year").sum("menu_price")
sales_per_months_ordered = sales_per_months.orderBy(F.desc("sum(menu_price)"))
display(sales_per_months_ordered)

# COMMAND ----------

# DBTITLE 1,Item discount per month
# NOTE: `item_discount` no longer exists in silver (it is now `source_item_discount` or `discount_amount`).
discounts_per_month = joined_data.groupby("month_year").sum("item_discount")
discounts_per_month_ordered = discounts_per_month.orderBy(F.desc("sum(item_discount)"))
display(discounts_per_month_ordered)

# COMMAND ----------

# DBTITLE 1,Discount amount per month
discount_amount_per_month = joined_data.groupby("month_year").sum("discount_amount")
discount_amount_per_month_ordered = discount_amount_per_month.orderBy(F.desc("sum(discount_amount)"))
display(discount_amount_per_month_ordered)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Best-selling products and their discounts

# COMMAND ----------

# DBTITLE 1,Top 10 by sales
# NOTE: `sales_amount` does not exist in silver (use `gross_amount`).
from pyspark.sql.window import Window
top_10_sales = (
    df
    .groupBy("menu_item")
    .agg(
        F.sum("sales_amount").alias("total_sales")
    )
    .orderBy(F.desc("total_sales"))
    .limit(10)
)

# COMMAND ----------

# DBTITLE 1,Top 10 by quantity (SQL)
# MAGIC %sql
# MAGIC WITH top_10 AS (
# MAGIC     SELECT DISTINCT menu_item, SUM(quantity) AS total_quantity
# MAGIC     FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC     GROUP BY menu_item
# MAGIC     ORDER BY total_quantity DESC
# MAGIC     LIMIT 10
# MAGIC ), semifinal AS (
# MAGIC SELECT DISTINCT menu_item, item_discount FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC WHERE menu_item IN (SELECT menu_item FROM top_10) AND item_discount > 0
# MAGIC GROUP BY menu_item, item_discount
# MAGIC )
# MAGIC SELECT * FROM top_10

# COMMAND ----------

# DBTITLE 1,Case: Beef Muchaco with a $38.61 discount
# MAGIC %sql
# MAGIC -- NOTE: `item_discount` no longer exists in silver (it is now `source_item_discount` or `discount_amount`).
# MAGIC SELECT * FROM tacobueno.discounting_silver.tb_transactions_clean WHERE menu_item = 'Beef Muchaco' AND item_discount = 38.61

# COMMAND ----------

# DBTITLE 1,Case: check 268692
# MAGIC %sql
# MAGIC SELECT * FROM tacobueno.discounting_silver.tb_transactions_clean WHERE check_number = 268692

# COMMAND ----------

# DBTITLE 1,Top 10 best-selling products
top_10_sold = (
    df
    .filter(F.col("menu_item").isNotNull())
    .groupBy("menu_item")
    .agg(
        F.sum("quantity").alias("total_sold")
    )
    .orderBy(F.desc("total_sold"))
    .limit(10)
)

display(top_10_sold)

# COMMAND ----------

# DBTITLE 1,Available report groups
# MAGIC %sql
# MAGIC SELECT DISTINCT report_group FROM tacobueno.discounting_silver.tb_transactions_clean

# COMMAND ----------

# DBTITLE 1,Top 10 by quantity (menu categories only)
top_10_sold = spark.sql("""
    WITH top_10 AS (
        SELECT DISTINCT menu_item, SUM(quantity) AS total_quantity
        FROM tacobueno.discounting_silver.tb_transactions_clean
        WHERE menu_item IS NOT NULL AND report_group IN ("(M) Sweets", "(M) Beverages", "(M) Platters", "(I) Meat", "(M) LTO/Promo", "(M) Burritos", "(M) Bueno Under a Buck", "(M) Combos", "(M) Tacos", "(M) Quesadillas", "(M) Salads & Bowls" )
        GROUP BY menu_item
        ORDER BY total_quantity DESC
        LIMIT 10
    ), semifinal AS (
    SELECT DISTINCT menu_item, item_discount FROM tacobueno.discounting_silver.tb_transactions_clean
    WHERE menu_item IN (SELECT menu_item FROM top_10) AND item_discount > 0
    GROUP BY menu_item, item_discount
    )
    SELECT * FROM top_10
""")

display(top_10_sold)

# COMMAND ----------

# DBTITLE 1,Distinct discounts of the top 10
# NOTE: `item_discount` no longer exists in silver (it is now `source_item_discount` or `discount_amount`).
discounts_per_item = (
    df
    .join(top_10_sold.select("menu_item"),
          on="menu_item",
          how="inner"
    )
    .select("menu_item", "item_discount")
    .distinct()
    .orderBy("menu_item", "item_discount")
)

# COMMAND ----------

# DBTITLE 1,Install seaborn
# MAGIC %pip install seaborn

# COMMAND ----------

# DBTITLE 1,Discount distribution of the top 10
import matplotlib.pyplot as plt
import seaborn as sns

pdf = discounts_per_item.toPandas()

plt.figure(figsize=(10, 5))

sns.histplot(
    data=pdf,
    x="item_discount",
    bins=20,
    kde=True
)

plt.title("Distribution of Discounts - Top 10 Products")
plt.xlabel("Item Discount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Discount lines and coupons

# COMMAND ----------

# DBTITLE 1,Discount lines by amount band
# MAGIC %sql
# MAGIC SELECT CASE WHEN f.discount_amount < 0 THEN '1 negative'
# MAGIC             WHEN f.discount_amount = 0 THEN '2 zero'
# MAGIC             WHEN f.discount_amount < 10 THEN '3 (0-10)'
# MAGIC             WHEN f.discount_amount < 50 THEN '4 [10-50)'
# MAGIC             WHEN f.discount_amount < 100 THEN '5 [50-100)'
# MAGIC             ELSE '6 100+' END AS banda,
# MAGIC        COUNT(*) AS lines,
# MAGIC        ROUND(AVG(f.quantity), 1) AS avg_qty,
# MAGIC        ROUND(AVG(f.gross_amount), 2) AS avg_gross,
# MAGIC        ROUND(AVG(f.discount_rate), 2) AS avg_discount_rate
# MAGIC FROM tacobueno.discounting_dim.fact_transaction_line f
# MAGIC JOIN tacobueno.discounting_dim.dim_transaction_type t
# MAGIC      ON f.transaction_type_key = t.transaction_type_key
# MAGIC WHERE NOT f.is_voided AND t.transaction_type = 'Discount'
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Most common discounted effective prices
# MAGIC %sql
# MAGIC WITH disc AS (
# MAGIC   SELECT f.item_key, f.store_key, d.full_date, f.quantity,
# MAGIC          ROUND((f.gross_amount - f.discount_amount) / NULLIF(f.quantity, 0), 2) AS eff_unit_price
# MAGIC   FROM tacobueno.discounting_dim.fact_transaction_line f
# MAGIC   JOIN tacobueno.discounting_dim.dim_date d ON f.date_key = d.date_key
# MAGIC   JOIN tacobueno.discounting_dim.dim_transaction_type t
# MAGIC        ON f.transaction_type_key = t.transaction_type_key
# MAGIC   WHERE NOT f.is_voided AND t.transaction_type = 'Discount'
# MAGIC     AND f.discount_amount > 0 AND f.quantity BETWEEN 1 AND 10
# MAGIC )
# MAGIC SELECT i.menu_item, disc.eff_unit_price,
# MAGIC        COUNT(*) AS lines, SUM(disc.quantity) AS units,
# MAGIC        COUNT(DISTINCT disc.store_key) AS stores,
# MAGIC        MIN(disc.full_date) AS first_day, MAX(disc.full_date) AS last_day,
# MAGIC        COUNT(DISTINCT disc.full_date) AS active_days,
# MAGIC        DATEDIFF(MAX(disc.full_date), MIN(disc.full_date)) + 1 AS span_days
# MAGIC FROM disc
# MAGIC JOIN tacobueno.discounting_dim.dim_item i ON disc.item_key = i.item_key
# MAGIC GROUP BY i.menu_item, disc.eff_unit_price
# MAGIC HAVING COUNT(*) >= 500
# MAGIC ORDER BY units DESC
# MAGIC LIMIT 50;

# COMMAND ----------

# DBTITLE 1,Lines with a discount above the price (2026)
# MAGIC %sql
# MAGIC -- NOTE: `total_discount` is now called `check_discount` in silver.
# MAGIC SELECT * FROM tacobueno.discounting_silver.tb_transactions_clean WHERE txn_date > '2026-02-01'
# MAGIC AND total_discount > menu_price

# COMMAND ----------

# DBTITLE 1,Case: check 97594755784707
# MAGIC %sql
# MAGIC SELECT * fROM tacobueno.discounting_silver.tb_transactions_clean WHERE check_number = 97594755784707

# COMMAND ----------

# DBTITLE 1,Coupon lines
# MAGIC %sql
# MAGIC SELECT * FROM tacobueno.discounting_silver.tb_transactions_clean WHERE pos_code LIKE '%Coupon%'

# COMMAND ----------

# DBTITLE 1,Coupon or promo lines
# MAGIC %sql
# MAGIC SELECT * FROM tacobueno.discounting_silver.tb_transactions_clean WHERE pos_code LIKE '%Coupon%' OR pos_code LIKE '%Promo'
# MAGIC ORDER BY txn_date ASC

# COMMAND ----------

# DBTITLE 1,Coupon line prices
# MAGIC %sql
# MAGIC SELECT DISTINCT menu_price FROM tacobueno.discounting_silver.tb_transactions_clean WHERE pos_code LIKE '%Coupon%'

# COMMAND ----------

# DBTITLE 1,Coupon line items
# MAGIC %sql
# MAGIC SELECT DISTINCT menu_item FROM tacobueno.discounting_silver.tb_transactions_clean WHERE pos_code LIKE '%Coupon%'

# COMMAND ----------

# DBTITLE 1,Products bought together with a coupon
# MAGIC %sql
# MAGIC WITH promo_txns AS (
# MAGIC     SELECT DISTINCT 
# MAGIC         store_id, 
# MAGIC         txn_date, 
# MAGIC         check_number
# MAGIC     FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC     WHERE pos_code LIKE '%Coupon%'
# MAGIC )
# MAGIC
# MAGIC SELECT DISTINCT
# MAGIC     t.menu_item,
# MAGIC     t.menu_price
# MAGIC FROM tacobueno.discounting_silver.tb_transactions_clean t
# MAGIC INNER JOIN promo_txns p
# MAGIC     ON t.store_id = p.store_id
# MAGIC     AND t.txn_date = p.txn_date
# MAGIC     AND t.check_number = p.check_number
# MAGIC WHERE t.menu_price > 0;

# COMMAND ----------

# DBTITLE 1,Lines priced at $2.69
# MAGIC %sql
# MAGIC SELECT * FROM tacobueno.discounting_silver.tb_transactions_clean WHERE menu_price = 2.69
# MAGIC -- transaction_type = discount

# COMMAND ----------

# DBTITLE 1,Lines of type Discount
# MAGIC %sql
# MAGIC SELECT * FROM tacobueno.discounting_silver.tb_transactions_clean WHERE transaction_type = 'Discount'
# MAGIC ORDER BY txn_date DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Check-level discounts and by channel

# COMMAND ----------

# DBTITLE 1,% of checks with a discount per month
# MAGIC %sql
# MAGIC SELECT d.month_year,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(100 * AVG(CAST(c.has_discount_line AS INT)), 2) AS pct_checks_discount_line,
# MAGIC        ROUND(100 * AVG(CAST(c.has_order_discount AS INT)), 2) AS pct_checks_order_discount,
# MAGIC        ROUND(100 * AVG(CAST(c.has_item_discount AS INT)), 2) AS pct_checks_item_discount,
# MAGIC        ROUND(SUM(c.check_discount), 0) AS order_discount_dollars
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,What the (Coupon) lines look like
# MAGIC %sql
# MAGIC -- 1) What do the "(Coupon)" lines look like?
# MAGIC SELECT i.pos_code, i.menu_item, i.report_group, t.transaction_type,
# MAGIC        COUNT(*) AS lines, SUM(f.quantity) AS units,
# MAGIC        ROUND(AVG(f.menu_price), 2) AS avg_price,
# MAGIC        ROUND(SUM(f.gross_amount), 0) AS gross,
# MAGIC        MIN(d.full_date) AS first_day, MAX(d.full_date) AS last_day
# MAGIC FROM tacobueno.discounting_dim.fact_transaction_line f
# MAGIC JOIN tacobueno.discounting_dim.dim_item i ON f.item_key = i.item_key
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON f.date_key = d.date_key
# MAGIC JOIN tacobueno.discounting_dim.dim_transaction_type t
# MAGIC      ON f.transaction_type_key = t.transaction_type_key
# MAGIC WHERE i.pos_code LIKE '%(Coupon)%' AND NOT f.is_voided
# MAGIC GROUP BY 1, 2, 3, 4
# MAGIC ORDER BY lines DESC
# MAGIC LIMIT 30;

# COMMAND ----------

# DBTITLE 1,Do coupon lines explain check discounts?
# MAGIC %sql
# MAGIC -- 2) Do the coupon lines explain the 2026 check discounts?
# MAGIC WITH coupon_checks AS (
# MAGIC   SELECT f.check_key
# MAGIC   FROM tacobueno.discounting_dim.fact_transaction_line f
# MAGIC   JOIN tacobueno.discounting_dim.dim_item i ON f.item_key = i.item_key
# MAGIC   WHERE i.pos_code LIKE '%(Coupon)%'
# MAGIC   GROUP BY f.check_key
# MAGIC )
# MAGIC SELECT d.month_year, COUNT(*) AS checks,
# MAGIC        SUM(CASE WHEN cc.check_key IS NOT NULL THEN 1 ELSE 0 END) AS checks_with_coupon_line,
# MAGIC        SUM(CASE WHEN cc.check_key IS NOT NULL AND c.has_order_discount THEN 1 ELSE 0 END) AS coupon_and_discount,
# MAGIC        SUM(CASE WHEN cc.check_key IS NULL AND c.has_order_discount THEN 1 ELSE 0 END) AS discount_without_coupon_line
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC LEFT JOIN coupon_checks cc ON c.check_key = cc.check_key
# MAGIC WHERE d.full_date >= DATE'2025-11-01'
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Check discount by channel (2026)
# MAGIC %sql
# MAGIC SELECT ch.channel_group,
# MAGIC        ROUND(c.check_discount, 2) AS check_discount,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(AVG(c.check_total), 2) AS avg_total
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC JOIN tacobueno.discounting_dim.dim_channel ch ON c.channel_key = ch.channel_key
# MAGIC WHERE d.full_date >= DATE'2026-02-01' AND c.has_order_discount
# MAGIC GROUP BY 1, 2
# MAGIC ORDER BY checks DESC
# MAGIC LIMIT 30;

# COMMAND ----------

# DBTITLE 1,Discount rate by channel, before and after 2025-12-06
# MAGIC %sql
# MAGIC SELECT CASE WHEN d.full_date < DATE'2025-12-06' THEN 'A: up to 2025-12-05'
# MAGIC             ELSE 'B: from 2025-12-06' END AS periodo,
# MAGIC        ch.channel_group,
# MAGIC        ROUND(c.check_discount / NULLIF(c.gross_amount, 0), 2) AS discount_rate,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(AVG(c.check_total), 2) AS avg_total
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC JOIN tacobueno.discounting_dim.dim_channel ch ON c.channel_key = ch.channel_key
# MAGIC WHERE c.has_order_discount AND NOT c.has_coupon_line
# MAGIC GROUP BY 1, 2, 3
# MAGIC HAVING COUNT(*) >= 2000
# MAGIC ORDER BY periodo, checks DESC
# MAGIC LIMIT 60;

# COMMAND ----------

# DBTITLE 1,pop values per month
# MAGIC %sql
# MAGIC -- 1) How does the `pop` value change month to month?
# MAGIC SELECT date_format(txn_date, 'yyyy-MM') AS month_year, pop, COUNT(*) AS lines
# MAGIC FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC GROUP BY 1, 2
# MAGIC ORDER BY 1, lines DESC;

# COMMAND ----------

# DBTITLE 1,Is the check total net of the discount?
# MAGIC %sql
# MAGIC -- 2) Is the check total net of the discount, month by month?
# MAGIC SELECT d.month_year,
# MAGIC        COUNT(*) AS promo_checks,
# MAGIC        ROUND(100 * AVG(CAST(ABS(c.check_total - (c.gross_amount - c.check_discount + COALESCE(c.tax, 0))) < 0.02 AS INT)), 1) AS pct_total_net_of_discount,
# MAGIC        ROUND(100 * AVG(CAST(ABS(c.check_total - (c.gross_amount + COALESCE(c.tax, 0))) < 0.02 AS INT)), 1) AS pct_total_gross_of_discount
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC WHERE c.has_order_discount AND NOT c.has_coupon_line AND c.check_discount > 0
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. POS migration validation (legacy → current)
# MAGIC Looks for steps between Dec 2025 and Jan 2026: totals, units per check, channel mapping, and rows without a name.

# COMMAND ----------

# DBTITLE 1,Monthly check consistency
# MAGIC %sql
# MAGIC -- NOTE: `item_discount_amount` is now called `item_discount` in fact_check.
# MAGIC -- 1) Consistency per month (looks for a step around Dec 2025 / Jan 2026)
# MAGIC SELECT d.month_year,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(AVG(c.line_count), 2) AS lines_per_check,
# MAGIC        ROUND(AVG(c.items_qty), 2) AS units_per_check,
# MAGIC        ROUND(AVG(c.check_total - COALESCE(c.tax, 0)), 2) AS aov_pre_tax,
# MAGIC        ROUND(100 * AVG(CASE WHEN NOT c.is_promo_check THEN
# MAGIC              CAST(ABS(c.check_total - (c.gross_amount + COALESCE(c.tax, 0))) < 0.02 AS INT) END), 1) AS nonpromo_total_eq_gross_plus_tax,
# MAGIC        ROUND(100 * AVG(CASE WHEN c.has_order_discount THEN
# MAGIC              CAST(ABS(c.check_total - (c.gross_amount - c.check_discount + COALESCE(c.tax, 0))) < 0.02 AS INT) END), 1) AS promo_total_eq_gross_minus_checkdisc,
# MAGIC        ROUND(100 * AVG(CASE WHEN c.has_order_discount THEN
# MAGIC              CAST(ABS(c.check_total - (c.gross_amount - c.item_discount_amount + COALESCE(c.tax, 0))) < 0.02 AS INT) END), 1) AS promo_total_eq_gross_minus_itemdisc
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Old → new channel mapping by store
# MAGIC %sql
# MAGIC -- 2) Does the old -> new channel mapping hold store by store?
# MAGIC WITH s AS (
# MAGIC   SELECT store_id,
# MAGIC     AVG(CASE WHEN txn_date BETWEEN DATE'2025-09-01' AND DATE'2025-10-31' THEN CAST(pop = 'To Go' AS INT) END) AS old_to_go,
# MAGIC     AVG(CASE WHEN txn_date BETWEEN DATE'2025-09-01' AND DATE'2025-10-31' THEN CAST(pop = 'Inside' AS INT) END) AS old_inside,
# MAGIC     AVG(CASE WHEN txn_date BETWEEN DATE'2025-09-01' AND DATE'2025-10-31' THEN CAST(pop = '3' AS INT) END) AS old_3,
# MAGIC     AVG(CASE WHEN txn_date BETWEEN DATE'2026-03-01' AND DATE'2026-04-30' THEN CAST(pop = 'Drive Thru' AS INT) END) AS new_drive,
# MAGIC     AVG(CASE WHEN txn_date BETWEEN DATE'2026-03-01' AND DATE'2026-04-30' THEN CAST(pop IN ('Dine-In', 'Carry Out') AS INT) END) AS new_in_store,
# MAGIC     AVG(CASE WHEN txn_date BETWEEN DATE'2026-03-01' AND DATE'2026-04-30' THEN CAST((pop LIKE 'Online%' OR pop = 'Mobile') AS INT) END) AS new_online
# MAGIC   FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC   GROUP BY store_id
# MAGIC )
# MAGIC SELECT COUNT(*) AS stores,
# MAGIC        ROUND(corr(old_to_go, new_drive), 2) AS corr_togo_drive,
# MAGIC        ROUND(corr(old_inside, new_in_store), 2) AS corr_inside_instore,
# MAGIC        ROUND(corr(old_3, new_online), 2) AS corr_3_online
# MAGIC FROM s;

# COMMAND ----------

# DBTITLE 1,Gap between the total and the sum of lines
# MAGIC %sql
# MAGIC -- 1) How far is the total from the sum of lines, month by month? (checks without promos or voids)
# MAGIC SELECT d.month_year,
# MAGIC        ROUND(AVG(c.gross_amount), 2) AS avg_gross,
# MAGIC        ROUND(AVG(c.check_total - COALESCE(c.tax, 0)), 2) AS avg_total_pre_tax,
# MAGIC        ROUND(AVG(c.check_total - COALESCE(c.tax, 0) - c.gross_amount), 2) AS avg_gap
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC WHERE NOT c.is_promo_check AND NOT c.has_void
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Zero-price lines or quantity > 1
# MAGIC %sql
# MAGIC -- 2) Are there zero-price or quantity >1 lines that explain the step in units?
# MAGIC SELECT d.month_year,
# MAGIC        ROUND(100 * AVG(CASE WHEN f.menu_price = 0 THEN 1.0 ELSE 0.0 END), 2) AS pct_lines_price_zero,
# MAGIC        ROUND(100 * AVG(CASE WHEN f.quantity > 1 THEN 1.0 ELSE 0.0 END), 2) AS pct_lines_qty_gt1,
# MAGIC        ROUND(SUM(CASE WHEN f.menu_price > 0 AND NOT f.is_coupon_line AND NOT f.is_voided
# MAGIC                       THEN f.quantity END) / COUNT(DISTINCT f.check_key), 2) AS priced_units_per_check
# MAGIC FROM tacobueno.discounting_dim.fact_transaction_line f
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON f.date_key = d.date_key
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,How the check total is built
# MAGIC %sql
# MAGIC -- NOTE: `item_discount_amount` is now called `item_discount` in fact_check.
# MAGIC SELECT d.month_year,
# MAGIC        ROUND(AVG(c.check_total), 2) AS avg_total,
# MAGIC        ROUND(AVG(c.gross_amount), 2) AS avg_gross,
# MAGIC        ROUND(AVG(COALESCE(c.tax, 0)), 2) AS avg_tax,
# MAGIC        ROUND(100 * AVG(CASE WHEN NOT c.is_promo_check THEN
# MAGIC              CAST(ABS(c.check_total - c.gross_amount) < 0.02 AS INT) END), 1) AS nonpromo_total_eq_gross,
# MAGIC        ROUND(100 * AVG(CASE WHEN NOT c.is_promo_check THEN
# MAGIC              CAST(ABS(c.check_total - (c.gross_amount + COALESCE(c.tax, 0))) < 0.02 AS INT) END), 1) AS nonpromo_total_eq_gross_plus_tax,
# MAGIC        ROUND(100 * AVG(CASE WHEN c.has_order_discount THEN
# MAGIC              CAST(ABS(c.check_total - (c.gross_amount - c.check_discount)) < 0.02 AS INT) END), 1) AS promo_total_eq_gross_minus_checkdisc,
# MAGIC        ROUND(100 * AVG(CASE WHEN c.has_order_discount THEN
# MAGIC              CAST(ABS(c.check_total - (c.gross_amount - c.item_discount_amount)) < 0.02 AS INT) END), 1) AS promo_total_eq_gross_minus_itemdisc
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC WHERE NOT c.has_void
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Silver vs. fact reconciliation per month
# MAGIC %sql
# MAGIC -- A) Reconciliation per month (the fact table is still the previous one)
# MAGIC WITH s AS (
# MAGIC   SELECT month_year,
# MAGIC          COUNT(*) AS rows_now,
# MAGIC          ROUND(SUM(1.0 / CASE WHEN source_quantity BETWEEN 2 AND 50 THEN source_quantity ELSE 1 END)) AS source_lines_now,
# MAGIC          SUM(CASE WHEN quantity IS NULL THEN 1 ELSE 0 END) AS null_quantity_rows
# MAGIC   FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC   GROUP BY 1
# MAGIC ), f AS (
# MAGIC   SELECT d.month_year, COUNT(*) AS lines_before
# MAGIC   FROM tacobueno.discounting_dim.fact_transaction_line fl
# MAGIC   JOIN tacobueno.discounting_dim.dim_date d ON fl.date_key = d.date_key
# MAGIC   GROUP BY 1
# MAGIC )
# MAGIC SELECT s.month_year, f.lines_before, s.source_lines_now, s.rows_now, s.null_quantity_rows
# MAGIC FROM s LEFT JOIN f ON s.month_year = f.month_year
# MAGIC ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Non-numeric quantities in bronze
# MAGIC %sql
# MAGIC -- B) What text does quantity hold in the rows that do not parse as an integer?
# MAGIC SELECT quantity, COUNT(*) AS rows
# MAGIC FROM tacobueno.discounting_bronze.tb_transactions_raw
# MAGIC WHERE try_cast(quantity AS INT) IS NULL
# MAGIC GROUP BY 1 ORDER BY rows DESC LIMIT 15;

# COMMAND ----------

# DBTITLE 1,Rows without an item name
# MAGIC %sql
# MAGIC -- C) What are the rows without an item name (5%)?
# MAGIC SELECT pos_regime, transaction_type, menu_price = 0 AS price_is_zero, COUNT(*) AS rows_without_name
# MAGIC FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC WHERE menu_item IS NULL
# MAGIC GROUP BY 1, 2, 3 ORDER BY rows_without_name DESC;

# COMMAND ----------

# DBTITLE 1,Codes of sale lines without a name
# MAGIC %sql
# MAGIC -- Codes of sale lines without a name
# MAGIC SELECT pos_code, COUNT(*) AS rows_without_name, ROUND(AVG(menu_price), 2) AS avg_price,
# MAGIC        MIN(txn_date) AS first_day, MAX(txn_date) AS last_day
# MAGIC FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC WHERE menu_item IS NULL AND is_sale_line
# MAGIC GROUP BY 1 ORDER BY rows_without_name DESC LIMIT 15;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Anomalies and discount mechanisms of the current POS

# COMMAND ----------

# DBTITLE 1,Negative prices that are not coupons
# MAGIC %sql
# MAGIC -- What are the negative prices that are not coupons?
# MAGIC SELECT menu_item, pos_code, transaction_type, pos_regime, COUNT(*) AS rows,
# MAGIC        ROUND(AVG(menu_price), 2) AS avg_price, MIN(txn_date) AS first_day, MAX(txn_date) AS last_day
# MAGIC FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC WHERE menu_price < 0 AND NOT is_coupon_line
# MAGIC GROUP BY 1, 2, 3, 4 ORDER BY rows DESC LIMIT 15;

# COMMAND ----------

# DBTITLE 1,Discount lines by promo type and month
# MAGIC %sql
# MAGIC SELECT month_year, promo_type, COUNT(*) AS rows
# MAGIC FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC WHERE is_coupon_line
# MAGIC GROUP BY 1, 2 ORDER BY 1, 2;

# COMMAND ----------

# DBTITLE 1,Is the discount double-counted?
# MAGIC %sql
# MAGIC -- 1) Is the discount double-counted? (current system, since Feb 2026)
# MAGIC WITH c AS (
# MAGIC   SELECT store_id, txn_date, check_number,
# MAGIC          MAX(check_total) AS check_total, MAX(tax) AS tax, MAX(check_discount) AS check_discount,
# MAGIC          SUM(CASE WHEN NOT is_void_line THEN gross_amount END) AS gross_all,
# MAGIC          SUM(CASE WHEN is_coupon_line THEN -gross_amount END) AS disc_lines,
# MAGIC          MAX(CASE WHEN is_coupon_line THEN 1 ELSE 0 END) AS has_disc_line
# MAGIC   FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC   WHERE pos_regime = 'current' AND txn_date >= DATE'2026-02-01'
# MAGIC   GROUP BY 1, 2, 3
# MAGIC )
# MAGIC SELECT has_disc_line, COUNT(*) AS checks,
# MAGIC        ROUND(100 * AVG(CAST(COALESCE(check_discount, 0) > 0 AS INT)), 1) AS pct_with_check_discount,
# MAGIC        ROUND(100 * AVG(CAST(ABS(check_total - (gross_all + COALESCE(tax, 0))) < 0.02 AS INT)), 1) AS pct_total_eq_gross_plus_tax,
# MAGIC        ROUND(100 * AVG(CAST(ABS(check_total - (gross_all - COALESCE(check_discount, 0) + COALESCE(tax, 0))) < 0.02 AS INT)), 1) AS pct_total_eq_gross_minus_checkdisc,
# MAGIC        ROUND(100 * AVG(CASE WHEN has_disc_line = 1 AND COALESCE(check_discount, 0) > 0
# MAGIC                             THEN CAST(ABS(check_discount - disc_lines) < 0.02 AS INT) END), 1) AS pct_checkdisc_eq_disc_lines
# MAGIC FROM c GROUP BY 1;

# COMMAND ----------

# DBTITLE 1,Coverage by month and discount mechanism
# MAGIC %sql
# MAGIC -- 2) Coverage by month and mechanism type (current system)
# MAGIC WITH c AS (
# MAGIC   SELECT month_year, store_id, txn_date, check_number,
# MAGIC          MAX(CASE WHEN COALESCE(check_discount, 0) > 0 THEN 1 ELSE 0 END) AS has_check_discount,
# MAGIC          MAX(CASE WHEN is_coupon_line THEN 1 ELSE 0 END) AS has_disc_line,
# MAGIC          MAX(CASE WHEN promo_type = 'OrderReduction' THEN 1 ELSE 0 END) AS has_order_reduction,
# MAGIC          MAX(CASE WHEN promo_type = 'Bogo' THEN 1 ELSE 0 END) AS has_bogo,
# MAGIC          MAX(CASE WHEN promo_type = 'Coupon' THEN 1 ELSE 0 END) AS has_coupon
# MAGIC   FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC   WHERE pos_regime = 'current'
# MAGIC   GROUP BY 1, 2, 3, 4
# MAGIC )
# MAGIC SELECT month_year, COUNT(*) AS checks,
# MAGIC        ROUND(100 * AVG(has_check_discount), 2) AS pct_check_discount,
# MAGIC        ROUND(100 * AVG(has_disc_line), 2) AS pct_disc_line,
# MAGIC        ROUND(100 * AVG(has_check_discount * has_disc_line), 2) AS pct_both,
# MAGIC        ROUND(100 * AVG(GREATEST(has_check_discount, has_disc_line)), 2) AS pct_either,
# MAGIC        ROUND(100 * AVG(has_order_reduction), 2) AS pct_order_reduction,
# MAGIC        ROUND(100 * AVG(has_bogo), 2) AS pct_bogo,
# MAGIC        ROUND(100 * AVG(has_coupon), 2) AS pct_coupon
# MAGIC FROM c GROUP BY 1 ORDER BY 1;
