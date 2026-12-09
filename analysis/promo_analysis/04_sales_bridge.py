# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 4. Puente de ventas: tráfico, canasta, mezcla, precio y descuentos
# MAGIC
# MAGIC **Qué responde:** entre dos periodos comparables, ¿de dónde viene el cambio del ticket promedio y de la venta neta?
# MAGIC Se separa en **tráfico** (más o menos tickets), **canasta** (más o menos unidades por ticket), **mezcla** (qué productos se venden),
# MAGIC **precio de lista**, **productos nuevos o retirados** y **descuentos** (cupones, descuentos de ticket, otros).
# MAGIC
# MAGIC **Por qué importa:** el ticket registrado sube mucho más que el ticket neto. Este puente muestra cuánto del aumento es precio de lista
# MAGIC (que no depende de ninguna promoción) y cuánto es comportamiento del cliente.
# MAGIC
# MAGIC **Cómo cuadra:** todas las barras suman exactamente la diferencia de `fact_check.net_sales`. Misma regla que los dashboards:
# MAGIC sin tickets anulados, solo filas listas para análisis y sin comidas de empleados (`promo_program = 'FREE'`).
# MAGIC
# MAGIC **Qué NO hace:** no dice qué causó el cambio de precio ni si una promoción funcionó; describe de dónde sale el cambio.
# MAGIC Requiere `model_lib.py` en la misma carpeta (versión del 8 dic o posterior).

# COMMAND ----------

import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import sys, os
_nb_dir = os.path.dirname(dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get())
for _p in (os.getcwd(), "/Workspace" + _nb_dir):
    if _p not in sys.path: sys.path.insert(0, _p)
import importlib, model_lib as L
importlib.reload(L)

# Ventanas de 4 semanas completas (lunes a domingo) y con el mismo festivo (Labor Day) en ambas.
WINDOWS = {
    "Sep 2025 vs Sep 2026": (("2025-09-01", "2025-09-28"), ("2026-08-31", "2026-09-27")),
}
LEVEL = "menu_item"          # "menu_item" (más fino) o "report_group" (más robusto si cambiaron nombres de productos)
WRITE_TABLE = False          # True: guarda el puente en tacobueno.discounting_gold.tb_sales_bridge

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1) Datos
# MAGIC Dos consultas pequeñas (solo las 8 semanas de las ventanas). Los productos se identifican por **nombre**, no por código POS, porque el formato del código cambió el 19-20 de julio de 2026.

# COMMAND ----------

results = {}
for name, (base, comp) in WINDOWS.items():
    items = spark.sql(L.bridge_items_sql(base, comp)).toPandas()
    checks = spark.sql(L.bridge_checks_sql(base, comp)).toPandas()
    results[name] = L.sales_bridge(items, checks, LEVEL)
    s = results[name]["summary"]
    print(f"{name}: {s['checks_base']:,.0f} -> {s['checks_comp']:,.0f} tickets | ticket neto {s['aov_base']:.2f} -> {s['aov_comp']:.2f} ({s['aov_change']:+.1%}) "
          f"| diferencia sin explicar {s['reconciliation_gap']:.6f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2) Resumen del periodo
# MAGIC Revisa que el cambio de ticket neto sea parecido al del dashboard *Comparable Sales* (+8.5% en la comparación septiembre 2025 a agosto 2026; esta ventana es otra, así que no será idéntico).
# MAGIC `continuing_share_of_comp_gross` es la parte de la venta del periodo nuevo que viene de productos que existían en el periodo base: si es menor a ~90%, el efecto de mezcla y precio pierde confiabilidad.

# COMMAND ----------

for name, r in results.items():
    s = pd.Series(r["summary"]).rename(name)
    display(s.to_frame().reset_index().rename(columns={"index": "metric"}))

# COMMAND ----------

# MAGIC %md
# MAGIC ### Revisiones de calidad
# MAGIC - `unnamed_gross_share_*`: parte de la venta cuyo producto no tiene nombre o grupo en `dim_item` (se agrupan como "(no name)"). Si es alta, el efecto de mezcla y de productos nuevos pierde confiabilidad.
# MAGIC - `reconciliation_gap` debe ser 0. `item_discount_*` muestra el descuento por artículo del POS anterior (solo existe antes de la migración).

# COMMAND ----------

for name, r in results.items():
    s = r["summary"]
    print(f"{name}: venta sin nombre de producto base {s['unnamed_gross_share_base']:.1%} / nueva {s['unnamed_gross_share_comp']:.1%} | "
          f"cobertura de productos continuos {s['continuing_share_of_comp_gross']:.1%} | diferencia sin explicar {s['reconciliation_gap']:.6f}")
n_bad = int((items["units"].astype(float) <= 0).sum())
print(f"Filas de producto con unidades <= 0: {n_bad}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3) Puente del ticket promedio (dólares por ticket)
# MAGIC Cada barra es lo que aporta a la diferencia entre el ticket neto del periodo base y el del periodo nuevo.

# COMMAND ----------

for name, r in results.items():
    a = r["aov"]; s = r["summary"]
    display(a.round(4))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    short = ["Canasta", "Mezcla", "Precio de lista", "Productos nuevos/retirados", "Cupones", "Descuentos de ticket", "Otros"]
    L.waterfall(ax, short, a["usd_per_check"].tolist(), "Ticket base", "Ticket nuevo", s["aov_base"], fmt="{:,.2f}",
                title=f"Puente del ticket neto promedio: {name}", unit="USD por ticket")
    plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4) Puente de la venta neta total (dólares)
# MAGIC Igual que el anterior, pero multiplicado por los tickets del periodo nuevo, más el efecto de **tráfico** (más o menos tickets al ticket base).

# COMMAND ----------

for name, r in results.items():
    t = r["total"]; s = r["summary"]
    display(t.round(4))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    short = ["Tráfico", "Canasta", "Mezcla", "Precio de lista", "Productos nuevos/retirados", "Cupones", "Descuentos de ticket", "Otros"]
    L.waterfall(ax, short, (t["usd"] / 1e3).tolist(), "Venta base", "Venta nueva", s["net_sales_base"] / 1e3, fmt="{:,.0f}",
                title=f"Puente de la venta neta: {name}", unit="miles de USD")
    plt.tight_layout(); plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5) Qué productos subieron de precio
# MAGIC Cambio del precio de lista promedio por producto (solo productos que se vendieron en ambos periodos), ordenados por venta del periodo nuevo.

# COMMAND ----------

for name, r in results.items():
    it = r["items"]
    cols = [c for c in ["report_group", "menu_item"] if c in it.columns] + ["units_comp", "gross_comp", "price_base", "price_comp", "price_change"]
    display(it[cols].head(25).round(3))
    print(f"Cambio de precio ponderado por las unidades del periodo nuevo: {r['summary']['price_index']:+.1%}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6) Cómo leerlo (y cómo no)
# MAGIC - **Precio de lista** es lo que habría subido el ticket aunque los clientes compraran lo mismo. Hubo dos alzas de precio en toda la cadena (21 abr 2025 y 6 jul 2026); la de 2026 está dentro de esta comparación.
# MAGIC - **Canasta y mezcla** son comportamiento del cliente (y de combos y ofertas), pero **no se pueden atribuir a una promoción**: todo cambió a la vez y no hay tiendas de control.
# MAGIC - **Cupones y descuentos de ticket** muestran cuánto cambió el costo de los descuentos por ticket; un signo positivo significa que se descontó menos que en el periodo base.
# MAGIC - **Otros** es lo que queda: líneas sin precio, redondeos, y cualquier descuento por artículo del POS anterior que no esté en las dos columnas anteriores. En `summary`, `item_discount_base` y `item_discount_comp` muestran cuánto fue.
# MAGIC - Si `continuing_share_of_comp_gross` es baja, vuelve a correr con `LEVEL = "report_group"`.

# COMMAND ----------

if WRITE_TABLE:
    out = pd.concat([r["total"].assign(window=n) for n, r in results.items()], ignore_index=True)
    spark.createDataFrame(out).write.mode("overwrite").saveAsTable("tacobueno.discounting_gold.tb_sales_bridge")