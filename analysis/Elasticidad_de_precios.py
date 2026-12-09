# Databricks notebook source
# MAGIC %md
# MAGIC # Price elasticity per product (month over month)
# MAGIC Measures how much the **quantity** sold of a product changes when its price changes:
# MAGIC `elasticity = % change in units / % change in price`. It is usually negative, so the ranges are read in **absolute value**.
# MAGIC
# MAGIC ## Elasticity ranges
# MAGIC ### |Elasticity| > 1: elastic
# MAGIC Sales fall by a larger proportion than the price rises. Raising the price **reduces revenue**, so it is not worth it.
# MAGIC
# MAGIC ### |Elasticity| = 1: unit elastic
# MAGIC Sales change in the same proportion as the price. Revenue **does not change**.
# MAGIC
# MAGIC ### |Elasticity| < 1: inelastic
# MAGIC Sales drop, but by a smaller proportion than the price increase. Raising the price **increases revenue**.
# MAGIC
# MAGIC ### Elasticity = 0: perfectly inelastic
# MAGIC Demand does not change regardless of the price. It is an almost theoretical case.
# MAGIC
# MAGIC ### No price change
# MAGIC If the price did not change, the elasticity **cannot be measured** (it is not 0, it is undefined).
# MAGIC
# MAGIC ## Steps
# MAGIC 1. Load silver and check nulls.
# MAGIC 2. Units and average price per product and month.
# MAGIC 3. Monthly change in units and price, with noise filters.
# MAGIC 4. Elasticity per month transition and product classification.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Data and quality

# COMMAND ----------

# DBTITLE 1,Load silver
# Declare df so it can be used in the rest of the notebook. Read the table from the catalog.
df = spark.table("tacobueno.discounting_silver.tb_transactions_clean")

# COMMAND ----------

# DBTITLE 1,Preview
# Show the dataframe
display(df)

# COMMAND ----------

# DBTITLE 1,Nulls per column
from pyspark.sql import functions as F

# Count null values
df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Units and price per product

# COMMAND ----------

# DBTITLE 1,Units and price per product
from pyspark.sql import functions as F

# Drop rows with null menu_price and menu_item
df_filtrado = df.filter(
    (F.col("menu_price") > 0) & F.col("menu_item").isNotNull()
)

# Sum the units sold per menu_item and the average menu_price
total_sales_per_item = (
    df_filtrado.groupBy("menu_item")
      .agg(
          F.sum("quantity").alias("total_ventas"),
          F.round(F.avg("menu_price"), 2).alias("precio_promedio"),
      )
      .orderBy(F.desc("total_ventas"))
)
display(total_sales_per_item)

# COMMAND ----------

# DBTITLE 1,Units and price per product and month
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Drop rows with null menu_price and menu_item
df_filtrado = df.filter(
    (F.col("menu_price") > 0) & F.col("menu_item").isNotNull()
)

# Sum the units sold per menu_item and the average menu_price, grouped by month
sales_per_month = (
  df_filtrado.groupBy("menu_item", "month_year")
    .agg(
      F.sum("quantity").alias("total_ventas"), 
      F.round(F.avg("menu_price"), 2).alias("precio"))
).orderBy(
    "menu_item",  
    "month_year"       
)



display(sales_per_month)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Monthly change and filters

# COMMAND ----------

# DBTITLE 1,Monthly change in units and price
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Window to get the next month's data
w = Window.partitionBy("menu_item").orderBy("month_year")

# Compute the % change in demand and in price, ordered by product and date
elasticidad = (
    sales_per_month
        .withColumn("elasticidad_demanda", F.try_divide((F.lead(F.col("total_ventas")).over(w) - F.col("total_ventas"))*100, F.col("total_ventas")))
        .withColumn("elasticidad_precio", F.try_divide((F.lead(F.col("precio")).over(w) - F.col("precio"))*100, F.col("precio")))
        .orderBy(  "menu_item", "month_year")
)


# Filter out the noise from large numbers
limpio = (
    elasticidad
        .withColumn("Next_month", F.lead("month_year").over(w))  
        .withColumn("q_next", F.lead("total_ventas").over(w))
        .filter(
            (F.col("total_ventas") >= 30) &
            (F.col("q_next") >= 30) &
            (F.abs("elasticidad_precio") >= 5) &       
            (F.col("elasticidad_precio") * F.col("elasticidad_demanda") < 0) 
        )
)
display(limpio)



# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Elasticity and product classification

# COMMAND ----------

# DBTITLE 1,Elasticity per month transition
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Window to look at the following months.
w = Window.partitionBy("menu_item").orderBy("month_year")

# Compute the price elasticity.
elasticidad_total = (
    limpio
        .withColumn("elasticidad", F.round(F.try_divide(F.col("elasticidad_demanda"), F.col("elasticidad_precio")), 2))
        .filter(
            (F.abs("elasticidad_precio") >= 1) &
            (F.col("month_year").isNotNull())             ) 
        .select("menu_item", "month_year", "Next_month", "elasticidad")
        .orderBy("menu_item", "month_year")
)

display(elasticidad_total)


# COMMAND ----------

# DBTITLE 1,Months of the price increases (Apr 2025 and Jul 2026)
from pyspark.sql import functions as F

# Transitions around the list-price increases
filtrado_fecha_especifica = (
    elasticidad_total
    .filter(
            (F.col("month_year") == "2025-03") |
            (F.col("month_year") == "2025-04") |
            (F.col("Next_month") == "2025-05") |
            (F.col("month_year") == "2026-06") |
            (F.col("month_year") == "2026-07") |
            (F.col("Next_month") == "2026-08")
        )
)

display(filtrado_fecha_especifica)

# COMMAND ----------

# DBTITLE 1,Average and maximum elasticity per product
from pyspark.sql import functions as F

# Average and largest elasticity per product
elasticidad_total_filtrado = elasticidad_total.filter(F.col("elasticidad") > -20)

producto_mayor_elasticidad = (
    elasticidad_total_filtrado
        .groupBy("menu_item")
        .agg(
            F.round(F.avg(F.abs("elasticidad")), 2).alias("avg_elasticidad"),
            F.round(F.max(F.abs("elasticidad")), 2).alias("max_elasticidad"),
            F.count("*").alias("n_transiciones")
            )
        .filter(
            (F.col("n_transiciones") >= 2) &
            (F.col("menu_item") != "Tip") &
            (F.col("menu_item") != "(NR)")
            )
        .orderBy(F.desc("avg_elasticidad"))
)

display(producto_mayor_elasticidad)

# COMMAND ----------

# DBTITLE 1,Inelastic products
# Keep inelastic products
productos_inelasticos = producto_mayor_elasticidad.filter(F.col("avg_elasticidad") <= 1)
display(productos_inelasticos)

# COMMAND ----------

# DBTITLE 1,Elastic products
# Keep elastic products
productos_elasticos = producto_mayor_elasticidad.filter(F.col("avg_elasticidad") >= 1.05)
display(productos_elasticos)

# COMMAND ----------

# DBTITLE 1,Moderately elastic products
# Keep moderately elastic products
productos_moderadamente_elasticos = producto_mayor_elasticidad.filter(F.col("avg_elasticidad").between(1, 1.05))

display(productos_moderadamente_elasticos)
