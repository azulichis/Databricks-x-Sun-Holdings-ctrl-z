# Databricks notebook source
# MAGIC %md
# MAGIC # Elasticidad de precio por producto (mes contra mes)
# MAGIC Mide cuánto cambia la **cantidad** vendida de un producto cuando cambia su precio:
# MAGIC `elasticidad = % de cambio en unidades / % de cambio en precio`. Normalmente es negativa, así que los rangos se leen en **valor absoluto**.
# MAGIC
# MAGIC ## Los rangos de elasticidad
# MAGIC ### |Elasticidad| > 1: elástico
# MAGIC Las ventas caen en mayor proporción de lo que sube el precio. Subir el precio **reduce el ingreso**, así que no conviene.
# MAGIC
# MAGIC ### |Elasticidad| = 1: unitario
# MAGIC Las ventas cambian en la misma proporción que el precio. El ingreso **no cambia**.
# MAGIC
# MAGIC ### |Elasticidad| < 1: inelástico
# MAGIC Las ventas bajan, pero en menor proporción que el aumento de precio. Subir el precio **aumenta el ingreso**.
# MAGIC
# MAGIC ### Elasticidad = 0: perfectamente inelástico
# MAGIC La demanda no cambia sin importar el precio. Es un caso casi teórico.
# MAGIC
# MAGIC ### Sin cambio de precio
# MAGIC Si el precio no cambió, la elasticidad **no se puede medir** (no es 0, es indefinida).
# MAGIC
# MAGIC ## Pasos
# MAGIC 1. Cargar silver y revisar nulos.
# MAGIC 2. Unidades y precio promedio por producto y mes.
# MAGIC 3. Variación mensual de unidades y precio, con filtros contra el ruido.
# MAGIC 4. Elasticidad por transición de mes y clasificación de productos.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Datos y calidad

# COMMAND ----------

# DBTITLE 1,Cargar silver
# Declarar la variable df para poder usarla en el resto del notebook. Extraer la tabla de la base de datos.
df = spark.table("tacobueno.discounting_silver.tb_transactions_clean")

# COMMAND ----------

# DBTITLE 1,Vista previa
# Mostrar el dataframe
display(df)

# COMMAND ----------

# DBTITLE 1,Nulos por columna
from pyspark.sql import functions as F

# Contar los valores nulos
df.select([F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns]).show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Unidades y precio por producto

# COMMAND ----------

# DBTITLE 1,Unidades y precio por producto
from pyspark.sql import functions as F

# Eliminar filas con valores nulos en menu_price y menu_item
df_filtrado = df.filter(
    (F.col("menu_price") > 0) & F.col("menu_item").isNotNull()
)

# Sumar la cantidad de productos vendidos por menu_item y el promedio de menu_price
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

# DBTITLE 1,Unidades y precio por producto y mes
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# Eliminar filas con valores nulos en menu_price y menu_item
df_filtrado = df.filter(
    (F.col("menu_price") > 0) & F.col("menu_item").isNotNull()
)

# Sumar la cantidad de productos vendidos por menu_item y el promedio de menu_price y agrupar por mes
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
# MAGIC ## 3. Variación mensual y filtros

# COMMAND ----------

# DBTITLE 1,Variación mensual de unidades y precio
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Ventana para extraer datos del mes siguiente
w = Window.partitionBy("menu_item").orderBy("month_year")

# Calcular la elasticidad de la demanda y del cambio de precio y ordenarlo por producto y fecha
elasticidad = (
    sales_per_month
        .withColumn("elasticidad_demanda", F.try_divide((F.lead(F.col("total_ventas")).over(w) - F.col("total_ventas"))*100, F.col("total_ventas")))
        .withColumn("elasticidad_precio", F.try_divide((F.lead(F.col("precio")).over(w) - F.col("precio"))*100, F.col("precio")))
        .orderBy(  "menu_item", "month_year")
)


# Filtro para eliminar el ruido de números grandes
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
# MAGIC ## 4. Elasticidad y clasificación de productos

# COMMAND ----------

# DBTITLE 1,Elasticidad por transición de mes
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Ventana para visualizar los siguientes meses.
w = Window.partitionBy("menu_item").orderBy("month_year")

# Calcular la elasticidad del los precios.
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

# DBTITLE 1,Meses de los aumentos de precio (abr-2025 y jul-2026)
from pyspark.sql import functions as F

# Transiciones alrededor de los aumentos de lista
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

# DBTITLE 1,Elasticidad promedio y máxima por producto
from pyspark.sql import functions as F

# Obtenemos el promedio y mayor elasticidad por producto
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

# DBTITLE 1,Productos inelásticos
# Filtrar inelásticos
productos_inelasticos = producto_mayor_elasticidad.filter(F.col("avg_elasticidad") <= 1)
display(productos_inelasticos)

# COMMAND ----------

# DBTITLE 1,Productos elásticos
# Filtrar elásticos
productos_elasticos = producto_mayor_elasticidad.filter(F.col("avg_elasticidad") >= 1.05)
display(productos_elasticos)

# COMMAND ----------

# DBTITLE 1,Productos moderadamente elásticos
# Filtrar moderadamente elásticos
productos_moderadamente_elasticos = producto_mayor_elasticidad.filter(F.col("avg_elasticidad").between(1, 1.05))

display(productos_moderadamente_elasticos)
