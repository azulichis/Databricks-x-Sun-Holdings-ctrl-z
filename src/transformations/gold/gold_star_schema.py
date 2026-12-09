"""
Gold layer - star schema (dimensions and facts).

Reads the HARMONIZED silver table (tb_transactions_clean): one row per unit, current channel
taxonomy, business flags and the Total restated, so this file only models (keys, grains,
aggregations). All data-quality expectations live in silver, and silver never drops a record.
Gold does not drop records either. Every row of silver is modeled; rows that cannot be used for analysis
(missing date, store or check number, or dated before the analysis window) carry is_analysis_ready = FALSE
in fact_transaction_line and fact_check. The reporting tables and the promo model filter on that flag, and
dq_gold_exclusions counts the flagged rows, so nothing disappears silently.

Referential integrity holds by construction: every key in a fact is built with the same helper
as the matching dimension, from the same silver table, and nulls map to an explicit "Unknown"
member. The facts carry no expectations on purpose: a materialized view with expectations is
always fully refreshed, which would recompute ~90M rows on every run.
"""
from pyspark import pipelines as dp
from pyspark.sql import functions as F

CATALOG = "tacobueno"
STAR_SCHEMA = "discounting_dim"            # whole star in one schema for Power BI
SILVER = "tacobueno.discounting_silver.tb_transactions_clean"
CALENDAR_START = "2025-01-01"              # first day the calendar must cover
ANALYSIS_START_DATE = "2025-01-01"         # rows dated before this are flagged is_analysis_ready = FALSE (never dropped)
FUTURE_MONTHS = 12                         # calendar always extends this far ahead

MONTHS_ES = ["Enero", "Febrero", "Marzo", "Abril", "Mayo", "Junio", "Julio",
             "Agosto", "Septiembre", "Octubre", "Noviembre", "Diciembre"]


def _fq(table: str) -> str:
    return f"{CATALOG}.{STAR_SCHEMA}.{table}"


# ── No rows are removed: unusable ones are flagged ─────────────────────────
def analysis_ready():
    """TRUE when date, store and check number are present and the date is inside the analysis window."""
    return F.coalesce(F.col("has_valid_keys") & (F.col("txn_date") >= F.to_date(F.lit(ANALYSIS_START_DATE))), F.lit(False))


def silver_valid():
    """All of silver (name kept so every dimension and fact still reads one common source)."""
    return spark.read.table(SILVER)


# ── Key expressions ───────────────────────────────────────────────────────
# Dimensions and facts both build their keys from these helpers, so the two sides cannot drift
# apart. Nulls map to an explicit "Unknown" member.
def date_key():
    return F.coalesce(F.date_format("txn_date", "yyyyMMdd").cast("int"), F.lit(-1))   # -1 = Unknown date


def store_key():
    return F.coalesce(F.col("store_id"), F.lit(-1))


def item_key():
    return F.xxhash64(F.coalesce(F.col("pos_code"), F.lit("Unknown")))


def channel_key():
    return F.xxhash64(F.coalesce(F.col("pop"), F.lit("Unknown")))


def txn_type_key():
    return F.xxhash64(F.coalesce(F.col("transaction_type"), F.lit("Unknown")))


def check_key():
    # A check = store + business date + check number (same rule as the EDA deck).
    return F.xxhash64(store_key(), F.col("txn_date"), F.col("check_number"))


def _flag(col):
    """Boolean column -> 1/0 integer for MAX aggregations."""
    return F.col(col).cast("int")


# ══════════════════════════ DIMENSIONS ════════════════════════════════════

# Stateless + idempotent: the full range is recomputed on every run, so the
# calendar grows by itself and can never have gaps.
@dp.materialized_view(
    name=_fq("dim_date"),
    comment="Calendar dimension, one row per day, from CALENDAR_START to the end "
            "of the month FUTURE_MONTHS ahead of today. PK: date_key (yyyymmdd).",
)
def dim_date():
    # The calendar starts at CALENDAR_START or at the earliest date found in silver, so every dated row has a day.
    first = spark.read.table(SILVER).agg(F.min("txn_date")).first()[0]
    start = min(str(first), CALENDAR_START) if first is not None else CALENDAR_START
    days = spark.sql(f"""
        SELECT explode(sequence(
            DATE'{start}',
            last_day(add_months(current_date(), {FUTURE_MONTHS})),
            INTERVAL 1 DAY)) AS full_date
    """).unionByName(spark.sql("SELECT CAST(NULL AS DATE) AS full_date"))     # Unknown member for rows without a date
    es = F.array(*[F.lit(m) for m in MONTHS_ES])
    tercio = (F.floor((F.month("full_date") - 1) / 4) + 1).cast("int")
    return days.select(
        F.coalesce(F.date_format("full_date", "yyyyMMdd").cast("int"), F.lit(-1)).alias("date_key"),
        "full_date",
        F.year("full_date").alias("year"),
        F.quarter("full_date").alias("quarter"),
        F.concat(F.lit("Q"), F.quarter("full_date")).alias("quarter_name"),
        F.month("full_date").alias("month_number"),
        F.date_format("full_date", "MMMM").alias("month_name"),
        F.date_format("full_date", "MMM").alias("month_name_short"),
        F.element_at(es, F.month("full_date")).alias("month_name_es"),
        F.date_format("full_date", "yyyy-MM").alias("month_year"),
        F.dayofmonth("full_date").alias("day_of_month"),
        F.expr("weekday(full_date) + 1").alias("day_of_week_iso"),  # 1 = Monday
        F.date_format("full_date", "EEEE").alias("day_of_week_name"),
        F.date_format("full_date", "E").alias("day_of_week_short"),
        F.dayofyear("full_date").alias("day_of_year"),
        F.weekofyear("full_date").alias("week_of_year"),
        F.dayofweek("full_date").isin(1, 7).alias("is_weekend"),
        tercio.alias("tercio"),
        F.concat(F.lit("T"), tercio).alias("tercio_name"),
    )


@dp.materialized_view(
    name=_fq("dim_month"),
    comment="Month dimension derived from dim_date. PK: month_year (YYYY-MM).",
)
def dim_month():
    return (
        spark.read.table(_fq("dim_date"))
        .groupBy("month_year", "year", "month_number", "month_name",
                 "month_name_short", "month_name_es", "quarter",
                 "quarter_name", "tercio", "tercio_name")
        .agg(F.count("*").alias("days_in_month"))
    )


@dp.materialized_view(
    name=_fq("dim_store"),
    comment="Store dimension. PK: store_key (= POS store id). -1 = Unknown.",
)
def dim_store():
    stores = (
        silver_valid()
        .where(F.col("store_id").isNotNull())
        .select(store_key().alias("store_key"))
        .distinct()
        .withColumn("store_name", F.concat(F.lit("Store #"), F.col("store_key")))
    )
    unknown = spark.createDataFrame([(-1, "Unknown")], "store_key INT, store_name STRING")
    return stores.unionByName(unknown)


# `pop` (Drive Thru, DoorDash, ...) describes the ORDER, not the item. The channel_group
# classification comes from silver (single place for the mapping).
@dp.materialized_view(
    name=_fq("dim_channel"),
    comment="Order channel (point of purchase) and its group, classified in silver. "
            "PK: channel_key (hash of pop; NULL pop = 'Unknown').",
)
def dim_channel():
    return (
        silver_valid()
        .select(F.coalesce(F.col("pop"), F.lit("Unknown")).alias("pop"), "channel_group")
        .distinct()
        .withColumn("channel_key", F.xxhash64("pop"))
        .select("channel_key", "pop", "channel_group")
    )


# Grain: one row per POS code (NULL pos_code -> 'Unknown').
@dp.materialized_view(
    name=_fq("dim_item"),
    comment="Menu item dimension. Grain: pos_code. PK: item_key (hash of pos_code). "
            "is_coupon (any discount line: Coupon, OrderReduction, Bogo), is_donation, is_addon, promo_type and promo_code come from silver.",
)
def dim_item():
    s = silver_valid().withColumn(
        "pos_code", F.coalesce(F.col("pos_code"), F.lit("Unknown"))
    )
    return (
        s.groupBy("pos_code")
        .agg(
            F.max("menu_item").alias("menu_item"),
            F.max("report_group").alias("report_group"),
            F.countDistinct("menu_item").alias("n_names_seen"),  # >1 => renamed item, review (SCD?)
            (F.max(_flag("is_coupon_line")) == 1).alias("is_coupon"),
            (F.max(_flag("is_donation")) == 1).alias("is_donation"),
            (F.max(_flag("is_addon_line")) == 1).alias("is_addon"),
            F.max("promo_type").alias("promo_type"),       # Coupon / OrderReduction / Bogo
            F.max("promo_code").alias("promo_code"),       # promotion identifier parsed from pos_code
        )
        .withColumn("item_key", F.xxhash64("pos_code"))
        .select("item_key", "pos_code", "menu_item", "report_group", "n_names_seen",
                "is_coupon", "is_donation", "is_addon", "promo_type", "promo_code")
    )


# POS labels seen in silver: 'Regular Sale', 'Discount', 'Void'. Anything new
# falls into 'Other' so it is visible instead of silently ignored.
@dp.materialized_view(
    name=_fq("dim_transaction_type"),
    comment="POS transaction type with grouping flags (is_discount, is_void). "
            "PK: transaction_type_key (hash of the label).",
)
def dim_transaction_type():
    t = F.col("transaction_type")
    return (
        silver_valid()
        .select(F.coalesce(F.col("transaction_type"), F.lit("Unknown")).alias("transaction_type"))
        .distinct()
        .withColumn("transaction_type_key", F.xxhash64("transaction_type"))
        .withColumn(
            "transaction_group",
            F.when(t == "Regular Sale", "Sale")
             .when(t == "Discount", "Discount")
             .when(t == "Void", "Void")
             .otherwise("Other"),
        )
        .withColumn("is_discount", t == "Discount")
        .withColumn("is_void", t == "Void")
        .select("transaction_type_key", "transaction_type", "transaction_group",
                "is_discount", "is_void")
    )


# ══════════════════════════ FACTS ═════════════════════════════════════════

# Grain: one row per unit sold (the current POS structure; legacy lines were expanded in silver).
# Narrow on purpose (keys + numbers + flags, no strings) so the Power BI model stays small.
# Voided lines are KEPT with a flag (audit trail, fraud analysis).
@dp.materialized_view(
    name=_fq("fact_transaction_line"),
    comment="Fact, grain = one row per unit sold (bulk orders above the silver threshold keep their "
            "quantity, is_bulk_line). FKs: date_key, store_key, item_key, channel_key, "
            "transaction_type_key, check_key (-> fact_check). Units sold = SUM(quantity) WHERE "
            "is_sale_line (price > 0, no coupon, void or donation). Check-level amounts (total, "
            "total_discount) live in fact_check and must not be summed here.",
    cluster_by=["date_key", "store_key"],
)
def fact_transaction_line():
    return silver_valid().select(
        date_key().alias("date_key"),
        store_key().alias("store_key"),
        item_key().alias("item_key"),
        channel_key().alias("channel_key"),
        txn_type_key().alias("transaction_type_key"),
        check_key().alias("check_key"),
        F.col("check_number"),                       # degenerate dimension
        F.col("quantity"),
        F.col("menu_price"),                         # per unit
        F.col("gross_amount"),                       # menu_price * quantity
        F.col("discount_amount"),                    # line-level total, split per unit in silver
        (F.col("gross_amount") - F.col("discount_amount")).alias("net_amount"),
        F.col("discount_rate"),
        F.col("is_void_line").alias("is_voided"),
        F.col("is_sale_line"),
        F.col("is_coupon_line"),
        F.col("is_donation"),
        F.col("is_bulk_line"),
        F.col("is_component_line"),                  # combo component / modifier: one unit, gross_amount 0
        F.col("is_addon_line"),                      # extras / add-ons identified only by pos_code
        F.when(F.col("is_coupon_line"), -F.col("gross_amount")).alias("coupon_amount"),  # positive $ discounted
        F.col("hour_24"),
        F.col("pos_regime"),
        analysis_ready().alias("is_analysis_ready"),  # FALSE = kept, but not for analysis (see dq_gold_exclusions)
    )


# Grain: one row per check (store + business date + check number). Check-level fields repeat on
# every line in the source, so they are collapsed with MAX, never summed. AOV, coupon share and
# basket size are computed from this table.
@dp.materialized_view(
    name=_fq("fact_check"),
    comment="Fact, grain = check (store + date + check number). PK: check_key. "
            "FKs: date_key, store_key, channel_key. hour_24 = hour of day (0-23). "
            "Use net_sales for AOV: pre-tax, after discounts, without donations, comparable across "
            "POS regimes. promo_program buckets the discount.",
    cluster_by=["date_key", "store_key"],
)
def fact_check():
    s = silver_valid()
    sellable = ~F.col("is_coupon_line") & ~F.col("is_donation")
    agg = (
        s.groupBy("store_id", "txn_date", "check_number")
        .agg(
            F.max("check_total").alias("check_total"),
            F.min("check_total").alias("_total_min"),
            F.max("check_discount").alias("check_discount"),
            F.max("tax").alias("tax"),
            F.max("total_rounding").alias("total_rounding"),
            F.sum(F.when(sellable, F.col("quantity"))).alias("items_qty"),            # excludes coupon and donation lines
            F.sum(F.when(F.col("is_sale_line"), F.col("quantity"))).alias("priced_units"),
            F.sum(F.when(sellable, F.lit(1)).otherwise(F.lit(0))).alias("line_count"),
            F.sum(F.when(~F.col("is_void_line"), F.col("gross_amount"))).alias("gross_amount"),   # non-void lines
            F.sum(F.when(F.col("is_donation") & ~F.col("is_void_line"), F.col("gross_amount"))).alias("donation_amount"),
            F.sum("discount_amount").alias("item_discount"),
            F.sum(F.when(F.col("is_coupon_line"), -F.col("gross_amount"))).alias("coupon_amount"),
            F.max(_flag("is_coupon_line")).alias("_coupon_line"),
            F.max(_flag("is_void_line")).alias("_any_void"),
            F.max((F.col("transaction_type") == "Discount").cast("int")).alias("_disc_line"),
            F.max((F.col("transaction_type") == "Void").cast("int")).alias("_void_line"),
            F.max("pop").alias("pop"),
            F.max("pos_regime").alias("pos_regime"),
            F.max("tender_type").alias("tender_type"),
            F.max("begin_time").alias("begin_time"),
            F.max("end_time").alias("end_time"),
            F.max("hour_24").alias("hour_24"),
            F.min(analysis_ready().cast("int")).alias("_ready"),
        )
    )

    # Merchandise gross = valid (non-void) lines minus donations, which are pass-through money.
    disc = F.coalesce(F.col("check_discount"), F.lit(0.0))
    merch_gross = F.col("gross_amount") - F.coalesce(F.col("donation_amount"), F.lit(0.0))
    rate = F.when(merch_gross > 0, disc / merch_gross)
    # Check-level discount and discount lines are independent and ADD UP (Total = gross - check_discount
    # + tax holds in 99.9% of 2026 checks, with the negative lines already inside gross): no double count.
    discount_total = disc + F.coalesce(F.col("coupon_amount"), F.lit(0.0))
    has_disc = disc > 0
    coupon = F.coalesce(F.col("_coupon_line") == 1, F.lit(False))
    promo = has_disc | (F.coalesce(F.col("item_discount"), F.lit(0.0)) > 0) | coupon
    # Anchors seen in both POS regimes: 10%, 20%, 50% and 100% (free). Tolerance +-1 point.
    program = (
        F.when(has_disc & (rate >= 0.99), "FREE")
         .when(has_disc & (F.abs(rate - 0.10) <= 0.01), "P10")
         .when(has_disc & (F.abs(rate - 0.20) <= 0.01), "P20")
         .when(has_disc & (F.abs(rate - 0.50) <= 0.01), "P50")
         .when(coupon, "COUPON_LINE")
         .when(promo, "PARTIAL_OR_OTHER")
         .otherwise("NONE")
    )

    return agg.select(
        check_key().alias("check_key"),
        date_key().alias("date_key"),
        store_key().alias("store_key"),
        channel_key().alias("channel_key"),
        F.col("check_number"),
        # check_total is the POS Total restated in silver to the current basis (gross - discount + tax).
        "check_total", "check_discount", "tax", "total_rounding",
        F.col("pos_regime"),
        F.col("gross_amount"),                       # non-void lines, includes coupons (negative) and donations
        F.col("donation_amount"),
        # Comparable across regimes; excludes voided lines and donations. Use it for AOV.
        (merch_gross - disc).alias("net_sales"),
        rate.alias("discount_rate"),
        program.alias("promo_program"),
        "items_qty", "priced_units", "line_count", "item_discount", "coupon_amount",
        discount_total.alias("discount_total"),      # check discount + discount lines (promo cost at list price)
        # TRUE when lines of the same check carry different totals (~71 checks, mostly store 5262).
        F.coalesce(F.col("_total_min") != F.col("check_total"), F.lit(False)).alias("has_inconsistent_total"),
        (disc > 0).alias("has_order_discount"),
        (F.coalesce(F.col("item_discount"), F.lit(0.0)) > 0).alias("has_item_discount"),
        promo.alias("is_promo_check"),
        coupon.alias("has_coupon_line"),
        F.coalesce(F.col("_disc_line") == 1, F.lit(False)).alias("has_discount_line"),
        F.coalesce(F.col("_any_void") == 1, F.lit(False)).alias("has_void"),
        F.coalesce(F.col("_void_line") == 1, F.lit(False)).alias("has_void_line"),
        "tender_type", "begin_time", "end_time", "hour_24",
        F.coalesce(F.col("_ready") == 1, F.lit(False)).alias("is_analysis_ready"),  # FALSE = kept, not for analysis
    )


# ══════════════════════════ AUDIT ═════════════════════════════════════════

# Silver and gold keep every row; the unusable ones are flagged (is_analysis_ready = FALSE). This table says how
# many and why, so silver and gold reconcile and the flagged rows stay visible. It is a report, not an expectation.
@dp.materialized_view(
    name="tacobueno.discounting_gold.dq_gold_exclusions",
    comment="Rows kept in silver and gold but flagged is_analysis_ready = FALSE, by reason. One row per reason; reasons overlap, so do not add them up.",
)
def dq_gold_exclusions():
    s = spark.read.table(SILVER)
    reasons = {
        "missing_date": F.col("txn_date").isNull(),
        "missing_store_id": F.col("store_id").isNull(),
        "missing_check_number": F.col("check_number").isNull(),
        "before_analysis_window": F.col("txn_date") < F.to_date(F.lit(ANALYSIS_START_DATE)),
    }
    parts = [
        s.where(cond).agg(F.count("*").alias("rows")).select(F.lit(name).alias("reason"), "rows")
        for name, cond in reasons.items()
    ]
    total = s.where(~analysis_ready()).agg(F.count("*").alias("rows")).select(F.lit("any_reason").alias("reason"), "rows")
    out = total
    for part in parts:
        out = out.unionByName(part)
    return out
