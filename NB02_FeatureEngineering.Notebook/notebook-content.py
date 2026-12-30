# Fabric notebook source

# METADATA ********************

# META {
# META   "kernel_info": {
# META     "name": "synapse_pyspark"
# META   },
# META   "dependencies": {
# META     "lakehouse": {
# META       "default_lakehouse": "f22d6334-e65d-4fee-919c-d50bcc70f716",
# META       "default_lakehouse_name": "LH_AutoQuant",
# META       "default_lakehouse_workspace_id": "ff0f03bc-0ac2-49c7-99e8-07a987b42cb0",
# META       "known_lakehouses": [
# META         {
# META           "id": "f22d6334-e65d-4fee-919c-d50bcc70f716"
# META         }
# META       ]
# META     },
# META     "environment": {
# META       "environmentId": "d4fec34c-3aba-8640-40dc-9bb6bb60ede5",
# META       "workspaceId": "00000000-0000-0000-0000-000000000000"
# META     }
# META   }
# META }

# CELL ********************

from importlib.metadata import version

import pandas as pd
import numpy as np
import pandas_market_calendars as mcal

from pyspark.sql import functions as F
from pyspark.sql import types as T

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import uuid
import json
import notebookutils

spark.conf.set(
    "spark.sql.session.timeZone",
    "UTC"
)

print("=" * 60)
print("AUTOQUANT AI - PHASE 3")
print("=" * 60)

for package in [
    "pandas",
    "numpy",
    "yfinance",
    "pandas_market_calendars"
]:
    print(f"{package}: {version(package)}")

print("Spark version:", spark.version)

print("UTC time:", datetime.now(timezone.utc))

print("NSE calendar:", "NSE" in mcal.get_calendar_names())

print(
    "NASDAQ calendar:",
    "NASDAQ" in mcal.get_calendar_names()
)

assert "NSE" in mcal.get_calendar_names()

assert "NASDAQ" in mcal.get_calendar_names()

print("=" * 60)
print("PHASE 3 ENVIRONMENT VALIDATION PASSED")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ==================================================
# Cell 2 - Feature Engineering Configuration
# ==================================================

FEATURE_VERSION = "1.0.0"

HISTORY_START = "2016-01-01"

PREDICTION_HORIZON = 5

TARGET_NET_RETURN = 0.01

ROUND_TRIP_COST = {
    "IN": 0.004,
    "US": 0.004
}

BENCHMARKS = {
    "IN": "^NSEI",
    "US": "^GSPC"
}

CALENDAR_NAMES = {
    "IN": "NSE",
    "US": "NASDAQ"
}

TIMEZONES = {
    "IN": "Asia/Kolkata",
    "US": "America/New_York"
}

MAX_INPUT_ROWS = 500000

STRICT_CALENDAR = True

RUN_ID = str(uuid.uuid4())

RUN_STARTED = datetime.now(timezone.utc)

print("Run ID:", RUN_ID)
print("Feature version:", FEATURE_VERSION)
print("Historical start:", HISTORY_START)
print("Prediction horizon:", PREDICTION_HORIZON)
print("Configuration initialized")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ==================================================
# Cell 3 - Bronze Data Readiness
# ==================================================

required_tables = [
    "bronze_stock_prices",
    "bronze_market_indices",
    "bronze_corporate_actions",
    "config_instruments",
    "ops_ingestion_log"
]

for table in required_tables:

    full_name = f"dbo.{table}"

    assert spark.catalog.tableExists(
        full_name
    ), f"Missing table: {full_name}"

    count = spark.table(full_name).count()

    print(f"{full_name}: {count:,} rows")


stocks = (
    spark.table("dbo.bronze_stock_prices")
    .filter(F.col("source") == "yfinance")
    .filter(F.col("trade_date") >= HISTORY_START)
)

indices = (
    spark.table("dbo.bronze_market_indices")
    .filter(F.col("source") == "yfinance")
    .filter(F.col("trade_date") >= HISTORY_START)
)

assert 0 < stocks.count() <= MAX_INPUT_ROWS

assert 0 < indices.count() <= MAX_INPUT_ROWS

print("STOCK DATA COVERAGE")

display(
    stocks.groupBy(
        "market",
        "symbol"
    )
    .agg(
        F.count("*").alias("records"),

        F.min("trade_date").alias(
            "first_date"
        ),

        F.max("trade_date").alias(
            "last_date"
        )
    )
    .orderBy("market", "symbol")
)

print("INDEX DATA COVERAGE")

display(
    indices.groupBy(
        "market",
        "symbol"
    )
    .agg(
        F.count("*").alias("records"),

        F.min("trade_date").alias(
            "first_date"
        ),

        F.max("trade_date").alias(
            "last_date"
        )
    )
    .orderBy("market", "symbol")
)

print("BRONZE DATA READINESS PASSED")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ==================================================
# Cell 4 - Exchange Calendar Validation
# ==================================================

market_schedules = {}

for market, calendar_name in CALENDAR_NAMES.items():

    calendar = mcal.get_calendar(
        calendar_name
    )

    local_today = datetime.now(
        ZoneInfo(TIMEZONES[market])
    ).date()

    schedule = calendar.schedule(
        start_date=HISTORY_START,
        end_date=local_today
    )

    # Match Phase 2 ingestion behavior.
    schedule = schedule[
        schedule.index.date < local_today
    ].copy()

    schedule.index = (
        pd.DatetimeIndex(schedule.index)
        .tz_localize(None)
        .normalize()
    )

    market_schedules[market] = schedule

    print(
        f"{market}: {len(schedule)} "
        "expected trading sessions"
    )


stock_pdf = stocks.toPandas()

index_pdf = indices.toPandas()

all_prices = pd.concat(
    [stock_pdf, index_pdf],
    ignore_index=True
)

all_prices["trade_date"] = pd.to_datetime(
    all_prices["trade_date"]
).dt.normalize()

results = []

for (market, symbol), group in all_prices.groupby(
    ["market", "symbol"]
):

    observed = pd.DatetimeIndex(
        group["trade_date"].unique()
    ).sort_values()

    expected = market_schedules[
        market
    ].index

    expected = expected[
        expected >= observed.min()
    ]

    missing = expected.difference(observed)

    unexpected = observed.difference(expected)

    results.append({

        "market": market,

        "symbol": symbol,

        "observed_sessions": len(observed),

        "missing_sessions": len(missing),

        "unexpected_sessions": len(unexpected),

        "latest_observed": str(
            observed.max().date()
        ),

        "latest_expected": str(
            expected.max().date()
        ),

        "missing_dates": ", ".join(
            d.strftime("%Y-%m-%d")
            for d in missing
        ),

        "unexpected_dates": ", ".join(
            d.strftime("%Y-%m-%d")
            for d in unexpected
        )
    })

calendar_report = pd.DataFrame(results)

display(calendar_report)

calendar_errors = calendar_report[
    (calendar_report["missing_sessions"] > 0)
    | (calendar_report["unexpected_sessions"] > 0)
]

if calendar_errors.empty:

    print("EXCHANGE CALENDAR VALIDATION PASSED")

else:

    print("EXCHANGE CALENDAR DISCREPANCIES FOUND")

    display(calendar_errors)

    if STRICT_CALENDAR:

        raise RuntimeError(
            "Calendar discrepancies require reconciliation."
        )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# Cell 4A - Calendar discrepancy diagnostics

print("=" * 70)
print("AUTOQUANT AI - CALENDAR DIAGNOSTICS")
print("=" * 70)

for _, row in calendar_errors.iterrows():

    print("\nMarket:", row["market"])
    print("Symbol:", row["symbol"])

    print("Observed sessions:", row["observed_sessions"])
    print("Missing sessions:", row["missing_sessions"])
    print("Unexpected sessions:", row["unexpected_sessions"])

    print("Latest observed:", row["latest_observed"])
    print("Latest expected:", row["latest_expected"])

    print("Missing dates:", row["missing_dates"])
    print("Unexpected dates:", row["unexpected_dates"])

    print("-" * 70)


# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

# ============================================================
# AUTOQUANT AI
# Phase 3 - Feature Engineering
# Cell 4 - Final Exchange Calendar Reconciliation
# ============================================================

import pandas as pd
import numpy as np
import pandas_market_calendars as mcal

from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pyspark.sql import functions as F

import json
import notebookutils

print("=" * 70)
print("AUTOQUANT AI - EXCHANGE CALENDAR RECONCILIATION")
print("=" * 70)


# ============================================================
# 1. CONFIGURATION
# ============================================================

STRICT_CALENDAR = True

MIN_CONTINUOUS_SESSIONS = 500

CALENDAR_POLICY_VERSION = "1.1.0"

CALENDAR_NAMES = {
    "IN": "NSE",
    "US": "NASDAQ"
}

TIMEZONES = {
    "IN": "Asia/Kolkata",
    "US": "America/New_York"
}

# Verified NSE special trading sessions.
# All times are IST.

SPECIAL_SESSIONS = {
    "IN": {
        "2019-10-27": ("18:15", "19:15"),
        "2020-11-14": ("18:15", "19:15"),
        "2025-02-01": ("09:15", "15:30")
    },
    "US": {}
}

# Confirmed exchange holidays.

CLOSED_SESSIONS = {
    "IN": ["2026-01-15"],
    "US": []
}

# Previously identified historical data gaps.
# These are NOT exchange holidays.
# Missing prices will never be synthesized.

KNOWN_HISTORICAL_GAPS = {
    "IN": {
        "^NSEI": [
            "2016-08-12",
            "2018-01-01",
            "2019-01-01",
            "2019-02-13",
            "2019-03-29",
            "2019-10-27",
            "2020-11-14"
        ]
    },
    "US": {}
}

for symbol in [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS"
]:

    KNOWN_HISTORICAL_GAPS["IN"][symbol] = [
        "2019-02-13",
        "2019-03-29"
    ]

print("Calendar policy:", CALENDAR_POLICY_VERSION)
print("Strict validation:", STRICT_CALENDAR)


# ============================================================
# 2. LOAD ORIGINAL BRONZE DATA
# ============================================================

def load_price_data(table_name):

    sdf = (
        spark.table(f"dbo.{table_name}")
        .filter(F.col("source") == "yfinance")
        .filter(F.col("trade_date") >= HISTORY_START)
    )

    count = sdf.count()

    if count == 0:
        raise RuntimeError(
            f"Empty source table: {table_name}"
        )

    if count > MAX_INPUT_ROWS:
        raise RuntimeError(
            f"Input exceeds safety limit: {table_name}"
        )

    pdf = sdf.toPandas()

    pdf["trade_date"] = pd.to_datetime(
        pdf["trade_date"]
    ).dt.normalize()

    print(f"Loaded {table_name}: {count:,} rows")

    return pdf


stock_pdf = load_price_data(
    "bronze_stock_prices"
)

index_pdf = load_price_data(
    "bronze_market_indices"
)

original_stock_count = len(stock_pdf)

original_index_count = len(index_pdf)


# ============================================================
# 3. VALIDATE DATA INTEGRITY
# ============================================================

KEY_COLUMNS = [
    "market",
    "symbol",
    "trade_date",
    "source"
]

PRICE_COLUMNS = [
    "open",
    "high",
    "low",
    "close",
    "adjusted_close"
]

for name, pdf in [
    ("Stocks", stock_pdf),
    ("Indices", index_pdf)
]:

    assert not pdf[KEY_COLUMNS].isna().any().any(), (
        f"{name}: Missing identity fields"
    )

    assert not pdf.duplicated(KEY_COLUMNS).any(), (
        f"{name}: Duplicate historical records"
    )

    prices = pdf[PRICE_COLUMNS].to_numpy(
        dtype=float
    )

    assert np.isfinite(prices).all(), (
        f"{name}: Non-finite prices"
    )

    assert (prices > 0).all(), (
        f"{name}: Invalid non-positive prices"
    )

    assert (
        pdf["high"] >=
        pdf[["open", "close", "low"]].max(axis=1)
    ).all(), f"{name}: Invalid high price"

    assert (
        pdf["low"] <=
        pdf[["open", "close", "high"]].min(axis=1)
    ).all(), f"{name}: Invalid low price"

    print(f"PASS: {name} integrity")


# Validate the configured instrument universe.

configured = (
    spark.table("dbo.config_instruments")
    .filter("enabled = true AND source = 'yfinance'")
    .select("market", "symbol", "instrument_type")
    .toPandas()
)

for instrument_type, pdf in [
    ("EQUITY", stock_pdf),
    ("INDEX", index_pdf)
]:

    expected_symbols = set(

        configured.loc[
            configured["instrument_type"]
            == instrument_type,
            ["market", "symbol"]
        ].itertuples(index=False, name=None)

    )

    observed_symbols = set(

        pdf[
            ["market", "symbol"]
        ].itertuples(index=False, name=None)

    )

    missing_symbols = (
        expected_symbols - observed_symbols
    )

    if missing_symbols:

        raise RuntimeError(
            f"Missing configured instruments: "
            f"{missing_symbols}"
        )

    # Restrict processing to enabled instruments.

    enabled_mask = [
        (market, symbol) in expected_symbols
        for market, symbol in zip(
            pdf["market"],
            pdf["symbol"]
        )
    ]

    if instrument_type == "EQUITY":
        stock_pdf = pdf.loc[enabled_mask].copy()
    else:
        index_pdf = pdf.loc[enabled_mask].copy()

print("PASS: Configured instrument coverage")


# ============================================================
# 4. BUILD RECONCILED MARKET CALENDARS
# ============================================================

def ist_to_utc(trade_date, trade_time):

    timestamp = pd.Timestamp(
        f"{trade_date} {trade_time}"
    )

    return (
        timestamp
        .tz_localize("Asia/Kolkata")
        .tz_convert("UTC")
    )


market_schedules = {}

for market, calendar_name in CALENDAR_NAMES.items():

    calendar = mcal.get_calendar(
        calendar_name
    )

    local_today = datetime.now(
        ZoneInfo(TIMEZONES[market])
    ).date()

    schedule = calendar.schedule(
        start_date=HISTORY_START,
        end_date=local_today
    )

    schedule = schedule[
        ["market_open", "market_close"]
    ].copy()

    schedule.index = (
        pd.DatetimeIndex(schedule.index)
        .tz_localize(None)
        .normalize()
    )

    # Ensure consistent UTC timestamps.

    schedule["market_open"] = pd.to_datetime(
        schedule["market_open"],
        utc=True
    )

    schedule["market_close"] = pd.to_datetime(
        schedule["market_close"],
        utc=True
    )

    # Add verified special trading sessions.

    for trade_date, timings in (
        SPECIAL_SESSIONS.get(market, {}).items()
    ):

        open_time, close_time = timings

        session_date = pd.Timestamp(trade_date)

        schedule.loc[
            session_date,
            "market_open"
        ] = ist_to_utc(
            trade_date,
            open_time
        )

        schedule.loc[
            session_date,
            "market_close"
        ] = ist_to_utc(
            trade_date,
            close_time
        )

    # Remove confirmed exchange holidays.

    for trade_date in CLOSED_SESSIONS.get(
        market, []
    ):

        schedule = schedule.drop(
            pd.Timestamp(trade_date),
            errors="ignore"
        )

    # Match Phase 2 ingestion behavior:
    # exclude current exchange-local date.

    schedule = schedule[
        (schedule.index >= pd.Timestamp(HISTORY_START))
        & (schedule.index.date < local_today)
    ]

    schedule = schedule.sort_index()

    assert not schedule.empty

    assert schedule.index.is_unique

    assert schedule[
        ["market_open", "market_close"]
    ].notna().all().all()

    assert (
        schedule["market_open"]
        < schedule["market_close"]
    ).all()

    market_schedules[market] = schedule

    print(
        f"{market}: {len(schedule):,} "
        "reconciled trading sessions"
    )


# ============================================================
# 5. QUARANTINE CONFIRMED HOLIDAY OBSERVATIONS
# ============================================================

quarantined_frames = []

def remove_closed_session_prices(pdf):

    invalid_mask = pd.Series(
        False,
        index=pdf.index
    )

    for market, closed_dates in (
        CLOSED_SESSIONS.items()
    ):

        invalid_mask |= (

            (pdf["market"] == market)

            & pdf["trade_date"].isin(
                pd.to_datetime(closed_dates)
            )
        )

    invalid_rows = pdf.loc[
        invalid_mask
    ].copy()

    if not invalid_rows.empty:

        invalid_rows["quarantine_reason"] = (
            "CONFIRMED_EXCHANGE_HOLIDAY"
        )

        quarantined_frames.append(
            invalid_rows
        )

    valid_rows = pdf.loc[
        ~invalid_mask
    ].copy()

    return valid_rows


stock_pdf = remove_closed_session_prices(
    stock_pdf
)

index_pdf = remove_closed_session_prices(
    index_pdf
)

if quarantined_frames:

    quarantined_prices = pd.concat(
        quarantined_frames,
        ignore_index=True
    )

else:

    quarantined_prices = pd.DataFrame()

print(
    "Quarantined holiday observations:",
    len(quarantined_prices)
)

if not quarantined_prices.empty:

    display(
        quarantined_prices[[
            "market",
            "symbol",
            "trade_date",
            "close",
            "quarantine_reason"
        ]]
    )


# ============================================================
# 6. IDENTIFY MISSING AND UNEXPECTED SESSIONS
# ============================================================

all_prices = pd.concat(
    [stock_pdf, index_pdf],
    ignore_index=True
)

calendar_results = []

unresolved_errors = []

historical_gap_dates = {
    market: []
    for market in CALENDAR_NAMES
}

market_first_dates = {
    market: []
    for market in CALENDAR_NAMES
}

for (market, symbol), group in all_prices.groupby(
    ["market", "symbol"]
):

    if market not in market_schedules:

        raise RuntimeError(
            f"Unsupported market: {market}"
        )

    observed = pd.DatetimeIndex(
        group["trade_date"].unique()
    ).sort_values()

    expected_all = (
        market_schedules[market].index
    )

    # Start from the instrument's first observation.

    expected = expected_all[
        expected_all >= observed.min()
    ]

    if expected.empty:

        raise RuntimeError(
            f"No expected sessions for {symbol}"
        )

    missing = expected.difference(
        observed
    )

    unexpected = observed.difference(
        expected_all
    )

    known_gaps = pd.DatetimeIndex(

        pd.to_datetime(

            KNOWN_HISTORICAL_GAPS
            .get(market, {})
            .get(symbol, [])

        )

    )

    recognized_missing = missing.intersection(
        known_gaps
    )

    unknown_missing = missing.difference(
        known_gaps
    )

    historical_gap_dates[market].extend(
        recognized_missing.tolist()
    )

    market_first_dates[market].append(
        observed.min()
    )

    # Fail closed when recent market data is stale.

    stale = observed.max() != expected_all.max()

    if stale:

        unresolved_errors.append({
            "market": market,
            "symbol": symbol,
            "issue": "STALE_DATA",
            "details": (
                f"Observed: {observed.max().date()}, "
                f"Expected: {expected_all.max().date()}"
            )
        })

    # Do not silently accept newly discovered gaps.

    if len(unknown_missing) > 0:

        unresolved_errors.append({
            "market": market,
            "symbol": symbol,
            "issue": "UNKNOWN_MISSING_SESSIONS",
            "details": ", ".join(
                d.strftime("%Y-%m-%d")
                for d in unknown_missing
            )
        })

    if len(unexpected) > 0:

        unresolved_errors.append({
            "market": market,
            "symbol": symbol,
            "issue": "UNEXPECTED_SESSIONS",
            "details": ", ".join(
                d.strftime("%Y-%m-%d")
                for d in unexpected
            )
        })

    calendar_results.append({

        "market": market,

        "symbol": symbol,

        "observed_sessions": len(observed),

        "missing_sessions": len(missing),

        "known_historical_gaps": len(
            recognized_missing
        ),

        "unknown_missing_sessions": len(
            unknown_missing
        ),

        "unexpected_sessions": len(
            unexpected
        ),

        "first_observed": str(
            observed.min().date()
        ),

        "latest_observed": str(
            observed.max().date()
        ),

        "latest_expected": str(
            expected_all.max().date()
        ),

        "missing_dates": ", ".join(
            d.strftime("%Y-%m-%d")
            for d in missing
        ),

        "unexpected_dates": ", ".join(
            d.strftime("%Y-%m-%d")
            for d in unexpected
        )
    })


calendar_report = pd.DataFrame(
    calendar_results
)

print("\nCALENDAR RECONCILIATION REPORT")

display(calendar_report)

calendar_errors = pd.DataFrame(
    unresolved_errors
)

if not calendar_errors.empty:

    print("\nUNRESOLVED CALENDAR ERRORS")

    print(
        calendar_errors.to_string(index=False)
    )

    raise RuntimeError(
        "Unresolved calendar or freshness issues "
        "detected. Feature engineering suspended."
    )


# ============================================================
# 7. DETERMINE CONTINUOUS RESEARCH PERIOD
# ============================================================

market_start_dates = {}

for market in CALENDAR_NAMES:

    schedule = market_schedules[market]

    if not market_first_dates[market]:

        raise RuntimeError(
            f"No historical data for market: {market}"
        )

    # All instruments must have observations.

    common_start = max(
        market_first_dates[market]
    )

    gaps = historical_gap_dates[market]

    # Start after the last known missing candle,
    # rather than connecting indicators across gaps.

    if gaps:

        last_gap = max(gaps)

        remaining_sessions = schedule.index[
            schedule.index > last_gap
        ]

        if len(remaining_sessions) == 0:

            raise RuntimeError(
                f"No sessions after latest gap: {market}"
            )

        common_start = max(
            common_start,
            remaining_sessions.min()
        )

    market_start_dates[market] = common_start

    # Restrict the calendar to the continuous period.

    market_schedules[market] = schedule.loc[
        schedule.index >= common_start
    ].copy()

    continuous_sessions = len(
        market_schedules[market]
    )

    if continuous_sessions < MIN_CONTINUOUS_SESSIONS:

        raise RuntimeError(
            f"Insufficient continuous history for {market}: "
            f"{continuous_sessions} sessions"
        )

    print(
        f"{market} research start: "
        f"{common_start.date()}"
    )

    print(
        f"{market} continuous sessions: "
        f"{continuous_sessions:,}"
    )


# ============================================================
# 8. FILTER PRICES TO CONTINUOUS RESEARCH PERIOD
# ============================================================

def filter_research_period(pdf):

    frames = []

    for market, start_date in (
        market_start_dates.items()
    ):

        subset = pdf.loc[

            (pdf["market"] == market)

            & (pdf["trade_date"] >= start_date)

        ].copy()

        frames.append(subset)

    return (

        pd.concat(
            frames,
            ignore_index=True
        )

        .sort_values([
            "market",
            "symbol",
            "trade_date"
        ])

        .reset_index(drop=True)

    )


stock_pdf = filter_research_period(
    stock_pdf
)

index_pdf = filter_research_period(
    index_pdf
)


# ============================================================
# 9. FINAL STRICT CALENDAR VALIDATION
# ============================================================

final_results = []

validated_prices = pd.concat(
    [stock_pdf, index_pdf],
    ignore_index=True
)

for (market, symbol), group in (
    validated_prices.groupby(
        ["market", "symbol"]
    )
):

    expected = (
        market_schedules[market].index
    )

    observed = pd.DatetimeIndex(
        group["trade_date"].unique()
    ).sort_values()

    missing = expected.difference(
        observed
    )

    unexpected = observed.difference(
        expected
    )

    final_results.append({

        "market": market,

        "symbol": symbol,

        "records": len(group),

        "first_date": str(
            observed.min().date()
        ),

        "last_date": str(
            observed.max().date()
        ),

        "missing_sessions": len(missing),

        "unexpected_sessions": len(unexpected),

        "status": (
            "PASS"
            if len(missing) == 0
            and len(unexpected) == 0
            and len(group) == len(expected)
            else "FAIL"
        )
    })


final_calendar_report = pd.DataFrame(
    final_results
)

print("\nFINAL CALENDAR VALIDATION")

display(final_calendar_report)

assert (
    final_calendar_report["status"] == "PASS"
).all(), "Final calendar validation failed"

assert len(stock_pdf) > 0

assert len(index_pdf) > 0

assert not stock_pdf.duplicated(
    KEY_COLUMNS
).any()

assert not index_pdf.duplicated(
    KEY_COLUMNS
).any()


# ============================================================
# 10. SAVE AUDIT REPORTS TO ONELAKE
# ============================================================

audit_folder = (
    f"Files/research/calendar/{RUN_ID}"
)

notebookutils.fs.mkdirs(
    audit_folder
)

notebookutils.fs.put(

    f"{audit_folder}/calendar_reconciliation.csv",

    calendar_report.to_csv(index=False),

    True
)

notebookutils.fs.put(

    f"{audit_folder}/final_calendar_report.csv",

    final_calendar_report.to_csv(index=False),

    True
)

if not quarantined_prices.empty:

    notebookutils.fs.put(

        f"{audit_folder}/quarantined_prices.csv",

        quarantined_prices.to_csv(index=False),

        True
    )


calendar_metadata = {

    "run_id": RUN_ID,

    "calendar_policy_version":
        CALENDAR_POLICY_VERSION,

    "processed_at":
        datetime.now(timezone.utc).isoformat(),

    "strict_calendar": STRICT_CALENDAR,

    "original_stock_records":
        int(original_stock_count),

    "original_index_records":
        int(original_index_count),

    "validated_stock_records":
        int(len(stock_pdf)),

    "validated_index_records":
        int(len(index_pdf)),

    "quarantined_records":
        int(len(quarantined_prices)),

    "research_start_dates": {

        market: str(start_date.date())

        for market, start_date
        in market_start_dates.items()
    },

    "special_sessions":
        SPECIAL_SESSIONS,

    "closed_sessions":
        CLOSED_SESSIONS,

    "known_historical_gaps":
        KNOWN_HISTORICAL_GAPS,

    "calendar_sources": {

        "2019-10-27":
            "https://zerodha.com/marketintel/bulletin/234057/",

        "2020-11-14":
            "https://zerodha.com/marketintel/bulletin/273089/muhurat-trading-session-on-account-of-diwali-4",

        "2025-02-01":
            "https://nsearchives.nseindia.com/content/circulars/CMTR65729.pdf",

        "2026-01-15":
            "https://nsearchives.nseindia.com/content/circulars/CMTR72260.pdf"
    }
}


notebookutils.fs.put(

    f"{audit_folder}/metadata.json",

    json.dumps(
        calendar_metadata,
        indent=4
    ),

    True
)


# ============================================================
# 11. PREPARE OUTPUTS FOR NEXT FEATURE ENGINEERING CELLS
# ============================================================

# Pandas DataFrames for technical indicator calculations.

stocks = stock_pdf.copy()

indices = index_pdf.copy()

# Preserve original reconciliation diagnostics.
# calendar_report contains the historical discrepancies.
# final_calendar_report contains the validated research data.


# ============================================================
# 12. EXECUTION SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("AUTOQUANT AI - CALENDAR VALIDATION PASSED")
print("=" * 70)

print(
    "Original stock records:",
    f"{original_stock_count:,}"
)

print(
    "Validated stock records:",
    f"{len(stocks):,}"
)

print(
    "Original index records:",
    f"{original_index_count:,}"
)

print(
    "Validated index records:",
    f"{len(indices):,}"
)

print(
    "Quarantined holiday observations:",
    len(quarantined_prices)
)

print(
    "Original stock records excluded:",
    f"{original_stock_count - len(stocks):,}"
)

print(
    "Original index records excluded:",
    f"{original_index_count - len(indices):,}"
)

print(
    "India research start:",
    market_start_dates["IN"].date()
)

print(
    "US research start:",
    market_start_dates["US"].date()
)

print("Remaining missing sessions: 0")
print("Remaining unexpected sessions: 0")

print("Bronze data modified: NO")

print("Audit folder:", audit_folder)

print("=" * 70)
print("CELL 4 COMPLETED SUCCESSFULLY")
print("READY FOR TECHNICAL INDICATOR GENERATION")
print("=" * 70)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
