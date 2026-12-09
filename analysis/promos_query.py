# Databricks notebook source
# MAGIC %md
# MAGIC # Combos: composición, economía y propuesta de precio
# MAGIC Analiza los combos del POS actual: qué productos y bebidas trae cada combo (líneas a $0 de la misma cuenta),
# MAGIC cuánto ingreso neto genera cada uno y el historial de precio del Combo 2 para evaluar una subida.

# COMMAND ----------

# DBTITLE 1,Base de picks por combo (líneas a $0)
from pyspark.sql import functions as F

# Base: líneas POS y pareo padre-hijo de combos (POS actual)
lines = spark.table("tacobueno.discounting_silver.tb_transactions_clean")

# Padre: combos con precio real; solo cuentas con UN solo combo distinto
# (evita atribuir picks al combo equivocado cuando hay 2+ combos en la cuenta)
combos = (
    lines
    .where((F.col("pos_regime") == "current") & (F.col("report_group") == "(M) Combos")
           & (F.col("menu_price") > 0) & (~F.col("is_coupon_line")))
    .groupBy("store_id", "txn_date", "check_number")
    .agg(F.countDistinct("menu_item").alias("n_combos"), F.first("menu_item").alias("combo"))
    .where(F.col("n_combos") == 1)
    .select("store_id", "txn_date", "check_number", "combo")
)

# Hijos (POS actual): opciones incluidas en el combo = líneas a $0 en la misma cuenta
# (elección de producto, tamaño de bebida, salsas). El sufijo '(combo)' y
# is_component_line SOLO existen en legacy; en current los picks van a $0 sin sufijo.
children = lines.where(
    (F.col("menu_price") == 0) & F.col("menu_item").isNotNull()
    & (~F.col("is_coupon_line")) & (~F.col("is_donation"))
).select("store_id", "txn_date", "check_number", "menu_item")

# Pareo: cada pick unido al combo de su cuenta
picks = (children.join(combos, ["store_id", "txn_date", "check_number"])
    .select("combo", "store_id", "txn_date", "check_number",
            F.col("menu_item").alias("pick")))

display(picks.limit(20))

# COMMAND ----------

# DBTITLE 1,Economía por combo (precio, ingreso, descuento)
from pyspark.sql import functions as F

# Economía por combo: unidades vendidas, precio, ingreso bruto, descuento y neto.
# Nota: no hay datos de costo, así que 'neto' = ingreso menos descuentos (no ganancia real).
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

# DBTITLE 1,Productos vendidos dentro de combos (total)
from pyspark.sql import functions as F

# Unidades de cada producto vendidas DENTRO de combos (todos los combos juntos).
# Excluyo 'Modifier (NR)' porque es línea genérica de modificadores, no un producto.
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

# DBTITLE 1,Reglas de lectura corregidas (Productos en combos)
# MAGIC %md
# MAGIC # Cómo leer "Productos vendidos dentro de combos" (reglas corregidas, 2026-12-07)
# MAGIC
# MAGIC * **Unidades = piezas servidas, no pedidos.** El Combo 2 trae 3 Beef Crispy Tacos por cuenta; el Party Combo trae ~2.2 Party Burritos + ~2.2 Party Tacos. La tabla sirve para producción/compras, NO como ranking de preferencia del cliente.
# MAGIC * **Un solo color dominante = contenido fijo** (diseño del menú, no elección). Ej.: Beef Mucho Nachos (88,462 uds, 100% Combo 3). En el Combo 1 los tres platos vienen fijos ~1 por cuenta (Muchaco 237,593 / Bean Burrito 231,840 / Crispy Taco 220,949 sobre 219,053 cuentas; 91.5% trae los tres juntos): no existe "el más pedido" dentro del combo.
# MAGIC * **Colores repartidos parejo** = acompaña a todo el menú o es contenido de varios combos. Ej.: Original Salsa (ningún combo supera el 21% de sus unidades).
# MAGIC * **Aparece donde no le toca = elección del cliente (sustitución).** Ej.: Beef Soft Taco en Combo 6 (546 uds) y Party (277) — es la sustitución favorita (18,549 sustituciones en Combo 1).
# MAGIC * **Party Burrito / Party Taco: 87-88% de sus unidades vienen del Party Combo.** Si el LTO se retira, esos productos pierden casi todo su volumen de golpe.
# MAGIC * **La elección real del cliente** vive en la celda "Picks por tipo de decisión + mezcla de bebida": bebida chica 53-59% (74% en Party), sides en ~8% de cuentas, salsas en ~4%.
# MAGIC * El ingreso de combos NO se infla con los picks: las líneas hijo a $0 suman $0; el dinero viene solo de la línea del combo padre.

# COMMAND ----------

# DBTITLE 1,Composición de cada combo (por categoría)
from pyspark.sql import functions as F

lines = spark.table("tacobueno.discounting_silver.tb_transactions_clean")

# Padre: cuenta con UN solo combo distinto (POS actual)
combos = (
    lines
    .where((F.col("pos_regime") == "current") & (F.col("report_group") == "(M) Combos")
           & (F.col("menu_price") > 0) & (~F.col("is_coupon_line")))
    .groupBy("store_id", "txn_date", "check_number")
    .agg(F.countDistinct("menu_item").alias("n_combos"), F.first("menu_item").alias("combo"))
    .where(F.col("n_combos") == 1)
    .select("store_id", "txn_date", "check_number", "combo")
)

# Composición de cada combo: qué opciones trae, agrupadas por categoría.
# La categoría (report_group) viene de dim_item vía pos_code del pick.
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

# DBTITLE 1,Picks por tipo de decisión + mezcla de bebida
from pyspark.sql import functions as F

# Picks clasificados por tipo de decisión del cliente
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

# La elección real: mezcla de bebida por combo
beb = picks_typed.where(F.col("tipo") == "Bebida")
beb_mix = (beb.groupBy("combo", "pick").agg(F.count("*").alias("unidades")))
beb_tot = beb.groupBy("combo").agg(F.count("*").alias("total_beb"))
bebida_mix = (beb_mix.join(beb_tot, "combo")
    .withColumn("share_bebida", F.round(F.col("unidades") / F.col("total_beb"), 4))
    .orderBy("combo", F.desc("unidades")))
display(bebida_mix)

# COMMAND ----------

# DBTITLE 1,Propuesta de subida de precio Combo 2
from pyspark.sql import functions as F

# Propuesta: subir precio del Combo 2 (3 Beef Crispy Tacos + bebida, ~$9.07)
# Historial mensual: si el precio ya cambió en algún mes, ahí se ve la elasticidad real.
c2 = (lines.where((F.col("pos_regime") == "current") & (F.col("menu_item") == "Combo 2 (NR)")
      & (F.col("menu_price") > 0) & (~F.col("is_coupon_line"))))

mensual = (c2.groupBy("month_year")
    .agg(F.sum("quantity").alias("unidades"),
         F.countDistinct("store_id", "txn_date", "check_number").alias("cuentas"),
         F.round(F.avg("menu_price"), 2).alias("precio_prom"),
         F.round(F.sum("gross_amount") - F.sum("discount_amount"), 0).alias("neto"))
    .orderBy("month_year"))
display(mensual)

# Puntos de precio del menú (por tamaño de bebida)
display(c2.groupBy("menu_price").agg(F.count("*").alias("lineas")).orderBy("menu_price"))

# COMMAND ----------

# DBTITLE 1,Conclusión de los hallazgos
# MAGIC %md
# MAGIC # Conclusión de los hallazgos
# MAGIC
# MAGIC * El combo que más **ingreso neto** da es el **Combo 1** ($2.60M, 25% del ingreso total de combos).
# MAGIC * Dentro de ese combo se venden **Bean Burrito + Beef Crispy Taco + Beef Muchaco** como contenido fijo: **91.5% de las cuentas traen los tres platos juntos** (~1 por cuenta de cada uno, por diseño del menú — no es elección del cliente).
# MAGIC * De bebida, la **Small Drink Paper** es la preferida (**54%** en Combo 1; 53-59% en todos los combos), seguida de la mediana (26%) y la grande (16%); el precio del combo escala con el tamaño ($9.65 / $10.33 / $11.16).
