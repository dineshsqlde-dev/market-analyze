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

# AutoQuant AI - Environment validation

from importlib.metadata import version, PackageNotFoundError

required_packages = [
    "yfinance",
    "pandas",
    "numpy"
]

missing_packages = []

for package in required_packages:

    try:
        installed_version = version(package)

        print(
            f"PASS: {package} "
            f"version {installed_version}"
        )

    except PackageNotFoundError:

        missing_packages.append(package)

        print(f"FAILED: {package} is missing")

if missing_packages:

    raise RuntimeError(
        "Required packages missing: "
        + ", ".join(missing_packages)
        + ". Verify the ENV_AutoQuant environment."
    )

print("ENVIRONMENT VALIDATION PASSED")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

import yfinance as yf
import pandas as pd
import numpy as np

import json
import uuid
import time
import math

from datetime import datetime, timedelta, date, timezone
from zoneinfo import ZoneInfo

from pyspark.sql import functions as F
from delta.tables import DeltaTable

import notebookutils

spark.conf.set("spark.sql.session.timeZone", "UTC")

print("yfinance:", yf.__version__)
print("pandas:", pd.__version__)
print("Spark:", spark.version)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# PARAMETERS CELL ********************

# Pipeline-overridable parameters

MARKET_FILTER = "ALL"

FULL_REFRESH = False

HISTORY_START = "2016-01-01"

LOOKBACK_DAYS = 30

MAX_RETRIES = 3

RETRY_SECONDS = 10

FAIL_ON_ERROR = True

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

RUN_ID = str(uuid.uuid4())

RUN_STARTED = datetime.now(timezone.utc)

MARKET_FILTER = MARKET_FILTER.upper()

assert MARKET_FILTER in ("ALL", "IN", "US")
assert LOOKBACK_DAYS > 0
assert MAX_RETRIES >= 1

date.fromisoformat(HISTORY_START)

INSTRUMENTS = (
    spark.table("dbo.config_instruments")
    .filter(F.col("enabled") == True)
    .filter(F.col("source") == "yfinance")
)

if MARKET_FILTER != "ALL":

    INSTRUMENTS = INSTRUMENTS.filter(
        F.col("market") == MARKET_FILTER
    )

instruments = [
    row.asDict()
    for row in INSTRUMENTS.collect()
]

assert instruments, "No enabled instruments found."

print("Run ID:", RUN_ID)
print("Market:", MARKET_FILTER)
print("Instrument count:", len(instruments))
print("Full refresh:", FULL_REFRESH)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def get_target_table(instrument):

    if instrument["instrument_type"] == "INDEX":
        return "dbo.bronze_market_indices"

    return "dbo.bronze_stock_prices"


def get_date_range(instrument):

    local_today = datetime.now(
        ZoneInfo(instrument["exchange_timezone"])
    ).date()

    # Yahoo's end date is exclusive.
    # Exclude the current local trading date.
    end_date = local_today

    history_start = date.fromisoformat(
        HISTORY_START
    )

    table_name = get_target_table(instrument)

    if FULL_REFRESH:
        return history_start, end_date

    result = (
        spark.table(table_name)
        .filter(
            (F.col("symbol") == instrument["symbol"])
            & (F.col("market") == instrument["market"])
            & (F.col("source") == instrument["source"])
        )
        .agg(
            F.max("trade_date").alias("last_date")
        )
        .first()
    )

    last_date = result["last_date"]

    if last_date is None:
        return history_start, end_date

    start_date = max(
        history_start,
        last_date - timedelta(days=LOOKBACK_DAYS)
    )

    return start_date, end_date

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def download_history(instrument, start_date, end_date):

    symbol = instrument["symbol"]

    if start_date >= end_date:
        raise ValueError(
            f"Invalid date range for {symbol}"
        )

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            data = yf.download(
                tickers=symbol,
                start=start_date.isoformat(),
                end=end_date.isoformat(),
                interval="1d",
                auto_adjust=False,
                actions=True,
                multi_level_index=False,
                progress=False,
                threads=False,
                timeout=30
            )

            if data is None or data.empty:
                raise ValueError(
                    f"No data returned for {symbol}"
                )

            if isinstance(data.columns, pd.MultiIndex):

                raise ValueError(
                    "Unexpected MultiIndex response"
                )

            required_columns = {
                "Open",
                "High",
                "Low",
                "Close",
                "Adj Close",
                "Volume"
            }

            missing = required_columns - set(
                data.columns
            )

            if missing:
                raise ValueError(
                    f"Missing columns: {missing}"
                )

            return data

        except Exception as exc:

            last_error = exc

            print(
                f"{symbol}: attempt {attempt} failed: {exc}"
            )

            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SECONDS * attempt)

    raise RuntimeError(
        f"Download failed for {symbol}: {last_error}"
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def save_raw_snapshot(data, instrument):

    market = instrument["market"]

    symbol = instrument["symbol"].replace(
        "^", "INDEX_"
    )

    folder = (
        f"Files/raw/market_data/"
        f"{market}/{symbol}/{RUN_ID}"
    )

    notebookutils.fs.mkdirs(folder)

    path = f"{folder}/daily.csv"

    notebookutils.fs.put(
        path,
        data.to_csv(index=True),
        True
    )

    return path

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def normalize_prices(
    data,
    instrument,
    start_date,
    end_date
):

    pdf = data.copy().reset_index()

    if "Date" not in pdf.columns:

        raise ValueError(
            "Expected Date column missing"
        )

    pdf["trade_date"] = pd.to_datetime(
        pdf["Date"]
    ).dt.date

    numeric_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume"
    ]

    for column in numeric_columns:

        pdf[column] = pd.to_numeric(
            pdf[column],
            errors="coerce"
        )

    ohlc = ["Open", "High", "Low", "Close"]

    invalid = (
        pdf[ohlc].isna().any(axis=1)
        | (~np.isfinite(pdf[ohlc])).any(axis=1)
        | (pdf[ohlc] <= 0).any(axis=1)
        | (pdf["High"] < pdf["Low"])
        | (pdf["High"] < pdf["Open"])
        | (pdf["High"] < pdf["Close"])
        | (pdf["Low"] > pdf["Open"])
        | (pdf["Low"] > pdf["Close"])
        | (~np.isfinite(pdf["Adj Close"]))
        | (pdf["Adj Close"] <= 0)
        | pdf["trade_date"].isna()
        | (pdf["trade_date"] < start_date)
        | (pdf["trade_date"] >= end_date)
        | pdf["trade_date"].duplicated(keep=False)
    )

    if instrument["instrument_type"] == "EQUITY":

        invalid = (
            invalid
            | (~np.isfinite(pdf["Volume"]))
            | (pdf["Volume"] < 0)
            | ((pdf["Volume"] % 1) != 0)
        )

    rejected = pdf.loc[invalid]

    if not rejected.empty:

        folder = (
            f"Files/quarantine/{RUN_ID}/"
            f"{instrument['market']}"
        )

        notebookutils.fs.mkdirs(folder)

        path = (
            f"{folder}/"
            f"{instrument['symbol']}.csv"
        )

        notebookutils.fs.put(
            path,
            rejected.to_csv(index=False),
            True
        )

        raise ValueError(
            f"{len(rejected)} invalid rows quarantined"
        )

    if pdf.empty:

        raise ValueError(
            "No valid price records found"
        )

    records = []

    ingested_at = datetime.now(timezone.utc)

    for _, row in pdf.iterrows():

        volume = row["Volume"]

        volume = (
            int(volume)
            if pd.notna(volume)
            and math.isfinite(float(volume))
            and volume >= 0
            else None
        )

        records.append((
            instrument["symbol"],
            instrument["market"],
            instrument["exchange"],
            instrument["currency"],
            row["trade_date"],
            float(row["Open"]),
            float(row["High"]),
            float(row["Low"]),
            float(row["Close"]),
            float(row["Adj Close"]),
            volume,
            instrument["source"],
            ingested_at,
            RUN_ID
        ))

    schema = spark.table(
        get_target_table(instrument)
    ).schema

    return spark.createDataFrame(
        records,
        schema=schema
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def extract_corporate_actions(data, instrument):

    records = []

    action_columns = {
        "Dividends": "DIVIDEND",
        "Stock Splits": "SPLIT",
        "Capital Gains": "CAPITAL_GAIN"
    }

    for column, action_type in action_columns.items():

        if column not in data.columns:
            continue

        values = pd.to_numeric(
            data[column],
            errors="coerce"
        )

        events = values[
            values.notna() & (values != 0)
        ]

        for event_date, value in events.items():

            if not math.isfinite(float(value)):
                raise ValueError(
                    "Invalid corporate action value"
                )

            records.append((
                instrument["symbol"],
                instrument["market"],
                pd.Timestamp(event_date).date(),
                action_type,
                float(value),
                (
                    None
                    if action_type == "SPLIT"
                    else instrument["currency"]
                ),
                instrument["source"],
                datetime.now(timezone.utc),
                RUN_ID
            ))

    schema = spark.table(
        "dbo.bronze_corporate_actions"
    ).schema

    return spark.createDataFrame(
        records,
        schema=schema
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def merge_delta(
    dataframe,
    table_name,
    key_columns
):

    if dataframe.isEmpty():
        return

    duplicate_keys = (
        dataframe.groupBy(*key_columns)
        .count()
        .filter(F.col("count") > 1)
    )

    if not duplicate_keys.isEmpty():

        raise ValueError(
            f"Duplicate source keys: {table_name}"
        )

    condition = " AND ".join(
        f"t.{column} = s.{column}"
        for column in key_columns
    )

    business_columns = [
        column
        for column in dataframe.columns
        if column not in (
            "ingested_at",
            "run_id"
        )
    ]

    change_condition = " OR ".join(
        f"NOT (t.{column} <=> s.{column})"
        for column in business_columns
    )

    target = DeltaTable.forName(
        spark,
        table_name
    )

    (
        target.alias("t")
        .merge(
            dataframe.alias("s"),
            condition
        )
        .whenMatchedUpdateAll(
            condition=change_condition
        )
        .whenNotMatchedInsertAll()
        .execute()
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

def write_ingestion_log(
    instrument,
    started_at,
    status,
    rows_received=0,
    error_message=None
):

    records = [(
        RUN_ID,
        instrument["symbol"],
        instrument["market"],
        started_at,
        datetime.now(timezone.utc),
        status,
        int(rows_received),
        (
            str(error_message)[:2000]
            if error_message
            else None
        )
    )]

    schema = spark.table(
        "dbo.ops_ingestion_log"
    ).schema

    log_df = spark.createDataFrame(
        records,
        schema=schema
    )

    (
        log_df.write
        .format("delta")
        .mode("append")
        .saveAsTable("dbo.ops_ingestion_log")
    )

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

results = []

for instrument in instruments:

    symbol = instrument["symbol"]

    started_at = datetime.now(timezone.utc)

    rows_received = 0

    try:

        print(f"\nProcessing: {symbol}")

        start_date, end_date = get_date_range(
            instrument
        )

        print(f"Range: {start_date} to {end_date}")

        # Download source data
        raw_data = download_history(
            instrument,
            start_date,
            end_date
        )

        rows_received = len(raw_data)

        # Save the original response
        raw_path = save_raw_snapshot(
            raw_data,
            instrument
        )

        # Validate and normalize
        price_df = normalize_prices(
            raw_data,
            instrument,
            start_date,
            end_date
        )

        # Extract actions before writing
        actions_df = extract_corporate_actions(
            raw_data,
            instrument
        )

        # Merge price data
        merge_delta(
            price_df,
            get_target_table(instrument),
            [
                "symbol",
                "market",
                "trade_date",
                "source"
            ]
        )

        # Merge corporate actions
        merge_delta(
            actions_df,
            "dbo.bronze_corporate_actions",
            [
                "symbol",
                "market",
                "action_date",
                "action_type",
                "source"
            ]
        )

        write_ingestion_log(
            instrument,
            started_at,
            "SUCCESS",
            rows_received
        )

        results.append({
            "symbol": symbol,
            "market": instrument["market"],
            "status": "SUCCESS",
            "rows": rows_received
        })

        print(
            f"SUCCESS: {symbol}, "
            f"{rows_received} rows"
        )

    except Exception as exc:

        write_ingestion_log(
            instrument,
            started_at,
            "FAILED",
            rows_received,
            error_message=str(exc)
        )

        results.append({
            "symbol": symbol,
            "market": instrument["market"],
            "status": "FAILED",
            "rows": rows_received
        })

        print(f"FAILED: {symbol}: {exc}")

    # Moderate request frequency
    time.sleep(1)

result_df = spark.createDataFrame(results)

display(result_df)

failed = [
    row for row in results
    if row["status"] == "FAILED"
]

print("Run ID:", RUN_ID)
print("Processed:", len(results))
print("Successful:", len(results) - len(failed))
print("Failed:", len(failed))

if failed and FAIL_ON_ERROR:

    raise RuntimeError(
        "Ingestion failed for: "
        + ", ".join(
            row["symbol"] for row in failed
        )
    )

print("Market data ingestion completed.")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

coverage = (
    spark.table("dbo.bronze_stock_prices")
    .groupBy(
        "market",
        "symbol",
        "currency"
    )
    .agg(
        F.count("*").alias("total_records"),
        F.min("trade_date").alias("first_date"),
        F.max("trade_date").alias("last_date")
    )
    .orderBy("market", "symbol")
)

display(coverage)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

for table_name in [
    "dbo.bronze_stock_prices",
    "dbo.bronze_market_indices"
]:

    df = spark.table(table_name)

    duplicates = (
        df.groupBy(
            "symbol",
            "market",
            "trade_date",
            "source"
        )
        .count()
        .filter(F.col("count") > 1)
        .count()
    )

    invalid_prices = (
        df.filter("""
            open IS NULL OR
            high IS NULL OR
            low IS NULL OR
            close IS NULL OR
            adjusted_close IS NULL OR
            open <= 0 OR
            high <= 0 OR
            low <= 0 OR
            close <= 0 OR
            adjusted_close <= 0 OR
            high < low OR
            high < open OR
            high < close OR
            low > open OR
            low > close
        """)
        .count()
    )

    assert duplicates == 0, (
        f"Duplicate records: {table_name}"
    )

    assert invalid_prices == 0, (
        f"Invalid prices: {table_name}"
    )

    print(f"PASS: {table_name}")
    print("Duplicates:", duplicates)
    print("Invalid prices:", invalid_prices)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

price_symbols = (
    spark.table("dbo.bronze_stock_prices")
    .select("symbol", "market", "source")
    .distinct()
)

index_symbols = (
    spark.table("dbo.bronze_market_indices")
    .select("symbol", "market", "source")
    .distinct()
)

available = price_symbols.union(
    index_symbols
).distinct()

expected = (
    spark.table("dbo.config_instruments")
    .filter("enabled = true AND source = 'yfinance'")
    .select("symbol", "market", "source")
)

if MARKET_FILTER != "ALL":

    expected = expected.filter(
        F.col("market") == MARKET_FILTER
    )

missing = expected.join(
    available,
    ["symbol", "market", "source"],
    "left_anti"
)

display(missing)

assert missing.isEmpty(), (
    "Missing historical data for configured instruments"
)

print("PASS: All expected instruments have data")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

display(
    spark.table("dbo.bronze_corporate_actions")
    .groupBy("market", "action_type")
    .count()
)

display(
    spark.table("dbo.ops_ingestion_log")
    .filter(F.col("run_id") == RUN_ID)
    .orderBy("market", "symbol")
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

FULL_REFRESH = False

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
