# Databricks notebook source
# MAGIC %md
# MAGIC # Después del EDA: costo de los programas de promoción
# MAGIC Preguntas de seguimiento al EDA sobre `fact_check`: qué programas cuestan más, cómo evoluciona su costo,
# MAGIC qué tiendas y horas concentran los checks gratis (FREE) y qué pasó con las promociones en agosto de 2025.
# MAGIC
# MAGIC > Algunas consultas usan valores y columnas de una versión anterior del gold. Están marcadas con **NOTA**.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Costo por programa de promoción

# COMMAND ----------

# DBTITLE 1,Resumen por régimen y programa
# MAGIC %sql
# MAGIC -- NOTA: en el gold actual `pos_regime` vale 'legacy' / 'current' (antes 'A_old' / 'B_new'). `net_sales_pre_tax` ahora es `net_sales`.
# MAGIC -- Resumen por régimen y programa
# MAGIC SELECT pos_regime, promo_program,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY pos_regime), 2) AS pct_checks,
# MAGIC        ROUND(SUM(COALESCE(check_discount, 0)), 0) AS discount_dollars,
# MAGIC        ROUND(100 * SUM(COALESCE(check_discount, 0))
# MAGIC              / SUM(SUM(COALESCE(check_discount, 0))) OVER (PARTITION BY pos_regime), 1) AS pct_of_discount_cost,
# MAGIC        ROUND(AVG(discount_rate), 3) AS avg_rate,
# MAGIC        ROUND(AVG(net_sales_pre_tax), 2) AS avg_net_sales,
# MAGIC        ROUND(AVG(priced_units), 2) AS avg_priced_units
# MAGIC FROM tacobueno.discounting_dim.fact_check
# MAGIC WHERE NOT has_void AND pos_regime IN ('A_old', 'B_new')
# MAGIC GROUP BY 1, 2
# MAGIC ORDER BY 1, discount_dollars DESC;

# COMMAND ----------

# DBTITLE 1,Tendencia mensual del costo
# MAGIC %sql
# MAGIC -- Tendencia mensual del costo
# MAGIC SELECT d.month_year, c.promo_program,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(SUM(COALESCE(c.check_discount, 0)), 0) AS discount_dollars
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC WHERE NOT c.has_void AND c.promo_program <> 'NONE'
# MAGIC GROUP BY 1, 2 ORDER BY 1, 2;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Concentración de los checks gratis (FREE)

# COMMAND ----------

# DBTITLE 1,Concentración de checks FREE por tienda (POS actual)
# MAGIC %sql
# MAGIC -- NOTA: en el gold actual `pos_regime` vale 'legacy' / 'current' (antes 'A_old' / 'B_new').
# MAGIC -- Concentración por tienda (sistema nuevo)
# MAGIC SELECT c.store_key,
# MAGIC        COUNT(*) AS checks,
# MAGIC        SUM(CASE WHEN c.promo_program = 'FREE' THEN 1 ELSE 0 END) AS free_checks,
# MAGIC        ROUND(1000.0 * SUM(CASE WHEN c.promo_program = 'FREE' THEN 1 ELSE 0 END) / COUNT(*), 1) AS free_per_1000,
# MAGIC        ROUND(SUM(CASE WHEN c.promo_program = 'FREE' THEN c.check_discount ELSE 0 END), 0) AS free_dollars
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC WHERE NOT c.has_void AND c.pos_regime = 'B_new'
# MAGIC GROUP BY 1
# MAGIC HAVING COUNT(*) > 20000
# MAGIC ORDER BY free_per_1000 DESC
# MAGIC LIMIT 20;

# COMMAND ----------

# DBTITLE 1,Checks FREE por hora del día
# MAGIC %sql
# MAGIC -- NOTA: en el gold actual `pos_regime` vale 'legacy' / 'current' (antes 'A_old' / 'B_new').
# MAGIC -- Por hora del día
# MAGIC SELECT c.hour_24,
# MAGIC        SUM(CASE WHEN c.promo_program = 'FREE' THEN 1 ELSE 0 END) AS free_checks,
# MAGIC        COUNT(*) AS all_checks,
# MAGIC        ROUND(1000.0 * SUM(CASE WHEN c.promo_program = 'FREE' THEN 1 ELSE 0 END) / COUNT(*), 1) AS free_per_1000
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC WHERE NOT c.has_void AND c.pos_regime = 'B_new'
# MAGIC GROUP BY 1 ORDER BY 1;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Intensidad de promociones en agosto de 2025

# COMMAND ----------

# DBTITLE 1,Salto de PARTIAL_OR_OTHER en ago-2025, por tienda
# MAGIC %sql
# MAGIC WITH s AS (
# MAGIC   SELECT c.store_key,
# MAGIC     AVG(CASE WHEN d.month_year = '2025-08' THEN CAST(c.promo_program = 'PARTIAL_OR_OTHER' AS INT) END) AS p_aug,
# MAGIC     AVG(CASE WHEN d.month_year IN ('2025-07', '2025-09') THEN CAST(c.promo_program = 'PARTIAL_OR_OTHER' AS INT) END) AS p_base,
# MAGIC     SUM(CASE WHEN d.month_year = '2025-08' THEN 1 ELSE 0 END) AS n_aug,
# MAGIC     SUM(CASE WHEN d.month_year IN ('2025-07', '2025-09') THEN 1 ELSE 0 END) / 2.0 AS n_base
# MAGIC   FROM tacobueno.discounting_dim.fact_check c
# MAGIC   JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC   WHERE NOT c.has_void AND d.month_year IN ('2025-07', '2025-08', '2025-09')
# MAGIC   GROUP BY c.store_key
# MAGIC   HAVING SUM(CASE WHEN d.month_year = '2025-08' THEN 1 ELSE 0 END) > 1000
# MAGIC )
# MAGIC SELECT COUNT(*) AS stores,
# MAGIC        ROUND(AVG(p_aug - p_base), 4) AS avg_intensity_jump,
# MAGIC        ROUND(stddev(p_aug - p_base), 4) AS sd_intensity_jump,
# MAGIC        ROUND(corr(p_aug - p_base, n_aug / n_base - 1), 2) AS corr_intensity_vs_check_growth
# MAGIC FROM s;

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Productos y patrones de compra con promoción

# COMMAND ----------

# DBTITLE 1,Productos comprados junto con un cupón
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
# MAGIC WHERE t.menu_price > 0
# MAGIC ORDER BY menu_price DESC;

# COMMAND ----------

# DBTITLE 1,% de checks con promo por día y hora
# MAGIC %sql
# MAGIC -- NOTA: en el gold actual `pos_regime` vale 'legacy' / 'current' (antes 'A_old' / 'B_new'). `net_sales_pre_tax` ahora es `net_sales`.
# MAGIC SELECT d.day_of_week_iso, d.day_of_week_short, c.hour_24,
# MAGIC        COUNT(*) AS checks,
# MAGIC        ROUND(100 * AVG(CAST(c.promo_program IN ('P10', 'P20', 'P50', 'COUPON_LINE', 'PARTIAL_OR_OTHER') AS INT)), 2) AS pct_promo,
# MAGIC        ROUND(AVG(c.net_sales_pre_tax), 2) AS avg_net_sales
# MAGIC FROM tacobueno.discounting_dim.fact_check c
# MAGIC JOIN tacobueno.discounting_dim.dim_date d ON c.date_key = d.date_key
# MAGIC WHERE NOT c.has_void AND c.pos_regime = 'B_new' AND c.promo_program <> 'FREE'
# MAGIC GROUP BY 1, 2, 3
# MAGIC ORDER BY 1, 3;

# COMMAND ----------

# DBTITLE 1,Bean Burrito a $2: tiendas con la promo por día
# MAGIC %sql
# MAGIC WITH l AS (
# MAGIC   SELECT f.store_key, d.full_date, f.quantity,
# MAGIC          ROUND((f.gross_amount - f.discount_amount) / NULLIF(f.quantity, 0), 2) AS eff
# MAGIC   FROM tacobueno.discounting_dim.fact_transaction_line f
# MAGIC   JOIN tacobueno.discounting_dim.dim_item i ON f.item_key = i.item_key
# MAGIC   JOIN tacobueno.discounting_dim.dim_date d ON f.date_key = d.date_key
# MAGIC   JOIN tacobueno.discounting_dim.dim_transaction_type t ON f.transaction_type_key = t.transaction_type_key
# MAGIC   WHERE i.menu_item = 'Bean Burrito' AND t.transaction_type = 'Discount'
# MAGIC     AND f.is_sale_line AND NOT f.is_voided
# MAGIC     AND d.full_date BETWEEN DATE'2025-01-27' AND DATE'2025-11-30'
# MAGIC ), s AS (
# MAGIC   SELECT store_key, full_date,
# MAGIC          SUM(CASE WHEN eff BETWEEN 1.95 AND 2.05 THEN quantity ELSE 0 END) AS units_at_2usd
# MAGIC   FROM l GROUP BY 1, 2
# MAGIC )
# MAGIC SELECT full_date,
# MAGIC        COUNT(*) AS stores_with_discount_lines,
# MAGIC        SUM(CASE WHEN units_at_2usd >= 5 THEN 1 ELSE 0 END) AS stores_with_2usd_deal
# MAGIC FROM s GROUP BY 1 ORDER BY 1;
