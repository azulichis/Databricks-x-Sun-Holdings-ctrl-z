# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 5. Arquetipos de tienda (PCA + clustering)
# MAGIC
# MAGIC **Qué responde:** ¿las 119 tiendas son todas iguales o hay unos pocos tipos de tienda? Se agrupan por su perfil de operación:
# MAGIC tamaño, ticket, canasta, horario (mañana, comida, tarde, cena, noche), fin de semana, canal y uso de promociones.
# MAGIC
# MAGIC **Para qué sirve:** (1) usar el arquetipo como estrato al repartir tiendas en el piloto, (2) leer el piloto por tipo de tienda,
# MAGIC (3) decir en una frase qué tipos de tienda tiene la cadena.
# MAGIC
# MAGIC **Método:** variables recortadas en percentiles 2 y 98 y estandarizadas, **PCA** (conserva 85% de la varianza), **K-means** sobre los componentes,
# MAGIC `k` elegido por **silhouette** (máximo 5 grupos, mínimo 5 tiendas por grupo) y **estabilidad** (índice de Rand ajustado entre reinicios).
# MAGIC
# MAGIC **Qué NO hace:** no dice qué tienda responde mejor a una promoción; eso lo mide el piloto. Es distinto del PCA de drivers de ventas diarias (Santi): aquí cada fila es una tienda.

# COMMAND ----------

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import sys, os
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import importlib, model_lib as L
importlib.reload(L)

PROFILE_START, PROFILE_END = "2026-02-01", "2026-09-27"   # POS actual estable, sin la migración (nov 2025 a ene 2026)
MIN_CHECKS = 2000                                          # tiendas con muy pocos tickets no tienen perfil confiable
MAX_K = 5
ASSIGNMENT_TABLE = "tacobueno.discounting_gold.promo_pilot_assignment"   # de la sección 3 del notebook 2 (opcional)
WRITE_TABLE = False                                        # True: guarda en tacobueno.discounting_gold.promo_store_archetypes

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Perfil de cada tienda
# MAGIC Misma regla que los dashboards: sin anulados, solo filas listas y sin comidas de empleados.

# COMMAND ----------

raw = spark.sql(L.store_profile_sql(PROFILE_START, PROFILE_END)).toPandas()
feat = L.build_store_features(raw, min_checks=MIN_CHECKS)
print(f"{len(feat)} tiendas con perfil | variables de canal usadas: {[c for c in feat.columns if c.startswith('share_channel_')]}")
display(feat.describe().T.round(3).reset_index().rename(columns={"index": "variable"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) PCA y elección de grupos
# MAGIC La tabla muestra, por cada número de grupos, qué tan separados están (`silhouette`, mayor es mejor) y qué tan estable es el resultado (`stability_ari`, cerca de 1 es estable).
# MAGIC Se elige el mejor `silhouette` con máximo 5 grupos para que cada arquetipo se pueda explicar en una frase.

# COMMAND ----------

res = L.fit_archetypes(feat, max_k=MAX_K)
print(f"PCA: {res['n_components']} componentes explican {res['explained'][:res['n_components']].sum():.0%} de la varianza | k elegido = {res['k']}")
display(res["selection"].round(3))
display(res["loadings"].round(3).reset_index().rename(columns={"index": "variable"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Los arquetipos
# MAGIC El número 1 es el grupo de mayor volumen. La columna `tag` resume en palabras las dos variables que más distinguen al grupo del promedio de la cadena.

# COMMAND ----------

prof = L.describe_archetypes(res)
display(prof)
f = res["features"]
fig, ax = plt.subplots(figsize=(7, 5))
for a, g in f.groupby("archetype"):
    ax.scatter(g["pc1"], g["pc2"], s=30, alpha=.8, label=f"Arquetipo {a} ({len(g)} tiendas)")
ax.set_xlabel(f"Componente 1 ({res['explained'][0]:.0%})"); ax.set_ylabel(f"Componente 2 ({res['explained'][1]:.0%})")
ax.set_title("Tiendas en los dos primeros componentes"); ax.legend(); plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Conexión con el piloto
# MAGIC Si ya guardaste la asignación del notebook 2, aquí se ve cuántas tiendas de cada arquetipo quedaron en cada brazo. Un arquetipo muy concentrado en un solo brazo
# MAGIC es una razón para volver a sortear usando `archetype` como estrato adicional.

# COMMAND ----------

try:
    asg = spark.table(ASSIGNMENT_TABLE).toPandas()
    merged = f[["store_id", "archetype"]].merge(asg[["store_id", "arm"]], on="store_id", how="inner")
    display(pd.crosstab(merged["archetype"], merged["arm"]).reset_index())
except Exception as e:
    print("Sin tabla de asignación todavía (corre la sección 3 del notebook 2 con WRITE_TABLE = True):", str(e)[:120])

# COMMAND ----------

if WRITE_TABLE:
    spark.createDataFrame(f[["store_id", "archetype"]]).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.promo_store_archetypes")

# COMMAND ----------

# MAGIC %md
# MAGIC **Para usarlos como estrato en el notebook 2:** une `promo_store_archetypes` a `st` por `store_id` y cambia la lista de estratos a `["archetype", "vol_t"]`
# MAGIC (o `["vol_t", "idle_t", "archetype"]` si hay suficientes tiendas por celda). Con 119 tiendas y 3 brazos conviene no pasar de ~12 celdas.