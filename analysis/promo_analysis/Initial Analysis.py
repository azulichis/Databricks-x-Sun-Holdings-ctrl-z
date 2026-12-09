# Databricks notebook source
# MAGIC %md
# MAGIC # Initial analysis: discount codes
# MAGIC Checks when coded coupons start to appear in the current POS, in which stores and programs,
# MAGIC which ones are redeemed most, and how many rows are analysis-ready.
# MAGIC
# MAGIC **Sources:** `fact_check`, `fact_transaction_line`, `dim_item`, and `dim_date` (`tacobueno.discounting_dim`), and silver.
# MAGIC
# MAGIC **Sections**
# MAGIC 1. When the codes appear
# MAGIC 2. Coded coupon redemption
# MAGIC 3. Analysis-ready rows

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. When the codes appear

# COMMAND ----------

# DBTITLE 1,Coded checks by month and POS regime
# MAGIC %sql
# MAGIC -- A) When does the code appear? By month and POS regime
# MAGIC SELECT date_trunc('month', to_date(CAST(date_key AS STRING), 'yyyyMMdd')) AS month,
# MAGIC        pos_regime,
# MAGIC        COUNT(*) AS promo_checks,
# MAGIC        ROUND(AVG(CAST(has_coupon_line AS INT)), 3)   AS share_with_coded_line,
# MAGIC        ROUND(AVG(CAST(has_order_discount AS INT)), 3) AS share_with_order_discount,
# MAGIC        ROUND(AVG(CAST(has_item_discount AS INT)), 3)  AS share_with_item_discount
# MAGIC FROM tacobueno.discounting_dim.fact_check
# MAGIC WHERE is_promo_check
# MAGIC GROUP BY 1, 2 ORDER BY 1, 2;

# COMMAND ----------

# DBTITLE 1,Coded checks by program and regime
# MAGIC %sql
# MAGIC -- B) Does it change by store or by promotion type?
# MAGIC SELECT promo_program, pos_regime,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(AVG(CAST(has_coupon_line AS INT)), 3) AS share_with_coded_line
# MAGIC FROM tacobueno.discounting_dim.fact_check
# MAGIC WHERE is_promo_check
# MAGIC GROUP BY 1, 2 ORDER BY 1, 2;

# COMMAND ----------

# DBTITLE 1,Checks by week and program
# MAGIC %sql
# MAGIC SELECT date_trunc('week', to_date(CAST(date_key AS STRING), 'yyyyMMdd')) AS week,
# MAGIC        promo_program, COUNT(*) AS checks
# MAGIC FROM tacobueno.discounting_dim.fact_check
# MAGIC GROUP BY 1, 2 ORDER BY 1, 2;

# COMMAND ----------

# DBTITLE 1,Checks and stores per day
# MAGIC %sql
# MAGIC SELECT d.full_date, COUNT(*) AS checks, COUNT(DISTINCT c.store_key) AS stores
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC WHERE d.full_date >= '2025-01-20'
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Coded coupon redemption

# COMMAND ----------

# DBTITLE 1,Afternoon coupon redemption (2 to 4 pm) per month
# MAGIC %sql
# MAGIC -- A) Actual coded coupon redemption in the afternoon, per month
# MAGIC SELECT date_trunc('month', d.full_date) AS month, COUNT(*) AS checks,
# MAGIC        ROUND(AVG(CAST(c.has_coupon_line AS INT)), 4) AS share_coupon_line,
# MAGIC        ROUND(AVG(CAST(c.is_promo_check AS INT)), 4) AS share_any_promo,
# MAGIC        ROUND(AVG(CASE WHEN c.has_coupon_line THEN c.coupon_amount END), 2) AS avg_coupon_discount,
# MAGIC        ROUND(AVG(CASE WHEN c.has_coupon_line THEN c.net_sales END), 2) AS avg_net_coupon_checks,
# MAGIC        ROUND(AVG(CASE WHEN NOT c.is_promo_check THEN c.net_sales END), 2) AS avg_net_no_promo_checks
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC WHERE c.hour_24 BETWEEN 14 AND 16 AND d.full_date >= '2025-12-01' AND c.store_key <> -1
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Most redeemed codes
# MAGIC %sql
# MAGIC -- B) Which codes are redeemed most
# MAGIC SELECT i.promo_code, i.promo_type, COUNT(DISTINCT l.check_key) AS checks, ROUND(SUM(l.coupon_amount), 0) AS discount_usd
# MAGIC FROM tacobueno.discounting_dim.fact_transaction_line l
# MAGIC JOIN tacobueno.discounting_dim.dim_item i ON l.item_key = i.item_key
# MAGIC WHERE i.is_coupon AND l.coupon_amount IS NOT NULL
# MAGIC GROUP BY 1, 2 ORDER BY checks DESC LIMIT 25;

# COMMAND ----------

# DBTITLE 1,Week of each store's first coupon
# MAGIC %sql
# MAGIC -- C) When did each store see its first coded coupon?
# MAGIC SELECT date_trunc('week', first_day) AS first_week, COUNT(*) AS stores
# MAGIC FROM (SELECT c.store_key, MIN(d.full_date) AS first_day
# MAGIC       FROM tacobueno.discounting_dim.fact_check c
# MAGIC       JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC       WHERE c.has_coupon_line AND c.store_key <> -1 GROUP BY 1)
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# DBTITLE 1,Stores and dates of each code
# MAGIC %sql
# MAGIC -- D) In how many stores and on which dates does each code appear?
# MAGIC SELECT i.promo_code, i.promo_type, COUNT(DISTINCT l.store_key) AS stores,
# MAGIC        MIN(d.full_date) AS first_day, MAX(d.full_date) AS last_day, COUNT(DISTINCT l.check_key) AS checks
# MAGIC FROM tacobueno.discounting_dim.fact_transaction_line l
# MAGIC JOIN tacobueno.discounting_dim.dim_item i ON l.item_key = i.item_key
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON l.date_key = d.date_key
# MAGIC WHERE i.is_coupon AND l.store_key <> -1
# MAGIC GROUP BY 1, 2 ORDER BY checks DESC LIMIT 40;

# COMMAND ----------

# DBTITLE 1,Days between the move to the current POS and the first coupon
# MAGIC %sql
# MAGIC WITH f AS (
# MAGIC   SELECT c.store_key,
# MAGIC          MIN(CASE WHEN c.pos_regime = 'current' THEN d.full_date END) AS first_current_day,
# MAGIC          MIN(CASE WHEN c.has_coupon_line THEN d.full_date END) AS first_coupon_day
# MAGIC   FROM tacobueno.discounting_dim.fact_check c
# MAGIC   JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC   WHERE c.store_key <> -1 GROUP BY 1)
# MAGIC SELECT date_trunc('week', first_current_day) AS first_current_week, COUNT(*) AS stores,
# MAGIC        ROUND(AVG(datediff(first_coupon_day, first_current_day)), 1) AS avg_days_to_first_coupon
# MAGIC FROM f GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Analysis-ready rows

# COMMAND ----------

# DBTITLE 1,Analysis-ready checks in fact_check
# MAGIC %sql
# MAGIC SELECT COUNT(*) AS todos, SUM(CASE WHEN is_analysis_ready THEN 1 ELSE 0 END) AS listos
# MAGIC FROM tacobueno.discounting_dim.fact_check;

# COMMAND ----------

# DBTITLE 1,Date range by has_valid_keys in silver
# MAGIC %sql
# MAGIC SELECT has_valid_keys, MIN(txn_date) AS desde, MAX(txn_date) AS hasta, COUNT(*) AS filas
# MAGIC FROM tacobueno.discounting_silver.tb_transactions_clean
# MAGIC GROUP BY has_valid_keys;
