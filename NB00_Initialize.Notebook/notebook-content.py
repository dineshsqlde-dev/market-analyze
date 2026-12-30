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
# META     }
# META   }
# META }

# CELL ********************

from pyspark.sql import functions as F
from pyspark.sql import types as T

from delta.tables import DeltaTable
from datetime import datetime, timezone

import notebookutils

spark.conf.set("spark.sql.session.timeZone", "UTC")

print("AutoQuant AI initialization")
print("Spark version:", spark.version)
print("Current database:", spark.catalog.currentDatabase())
print("UTC time:", datetime.now(timezone.utc))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

folders = [
    "Files/raw",
    "Files/raw/market_data",
    "Files/config",
    "Files/quarantine",
    "Files/reports",
    "Files/research"
]

for folder in folders:
    notebookutils.fs.mkdirs(folder)
    print(f"Folder ready: {folder}")

print("OneLake folder initialization completed.")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

table_definitions = {

    "bronze_stock_prices": """
        symbol STRING NOT NULL,
        market STRING NOT NULL,
        exchange STRING NOT NULL,
        currency STRING NOT NULL,
        trade_date DATE NOT NULL,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        adjusted_close DOUBLE,
        volume BIGINT,
        source STRING NOT NULL,
        ingested_at TIMESTAMP,
        run_id STRING
    """,

    "bronze_market_indices": """
        symbol STRING NOT NULL,
        market STRING NOT NULL,
        exchange STRING NOT NULL,
        currency STRING NOT NULL,
        trade_date DATE NOT NULL,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        adjusted_close DOUBLE,
        volume BIGINT,
        source STRING NOT NULL,
        ingested_at TIMESTAMP,
        run_id STRING
    """,

    "bronze_corporate_actions": """
        symbol STRING NOT NULL,
        market STRING NOT NULL,
        action_date DATE NOT NULL,
        action_type STRING NOT NULL,
        action_value DOUBLE,
        currency STRING,
        source STRING NOT NULL,
        ingested_at TIMESTAMP,
        run_id STRING
    """,

    "config_instruments": """
        symbol STRING NOT NULL,
        market STRING NOT NULL,
        exchange STRING NOT NULL,
        currency STRING NOT NULL,
        instrument_type STRING NOT NULL,
        exchange_timezone STRING NOT NULL,
        enabled BOOLEAN,
        source STRING
    """,

    "config_system": """
        config_key STRING NOT NULL,
        config_value STRING,
        description STRING,
        updated_at TIMESTAMP
    """,

    "ops_ingestion_log": """
        run_id STRING NOT NULL,
        symbol STRING,
        market STRING,
        started_at TIMESTAMP,
        completed_at TIMESTAMP,
        status STRING,
        rows_received BIGINT,
        error_message STRING
    """
}

for table_name, columns in table_definitions.items():

    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS dbo.{table_name}
        (
            {columns}
        )
        USING DELTA
    """)

    print(f"Table ready: dbo.{table_name}")

print("All initial Delta tables created.")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

instruments = [
    # Indian stocks
    ("RELIANCE.NS", "IN", "NSE", "INR",
     "EQUITY", "Asia/Kolkata", True, "yfinance"),

    ("TCS.NS", "IN", "NSE", "INR",
     "EQUITY", "Asia/Kolkata", True, "yfinance"),

    ("INFY.NS", "IN", "NSE", "INR",
     "EQUITY", "Asia/Kolkata", True, "yfinance"),

    ("HDFCBANK.NS", "IN", "NSE", "INR",
     "EQUITY", "Asia/Kolkata", True, "yfinance"),

    ("ICICIBANK.NS", "IN", "NSE", "INR",
     "EQUITY", "Asia/Kolkata", True, "yfinance"),

    ("SBIN.NS", "IN", "NSE", "INR",
     "EQUITY", "Asia/Kolkata", True, "yfinance"),

    # US stocks
    ("AAPL", "US", "NASDAQ", "USD",
     "EQUITY", "America/New_York", True, "yfinance"),

    ("MSFT", "US", "NASDAQ", "USD",
     "EQUITY", "America/New_York", True, "yfinance"),

    ("GOOGL", "US", "NASDAQ", "USD",
     "EQUITY", "America/New_York", True, "yfinance"),

    ("AMZN", "US", "NASDAQ", "USD",
     "EQUITY", "America/New_York", True, "yfinance"),

    ("NVDA", "US", "NASDAQ", "USD",
     "EQUITY", "America/New_York", True, "yfinance"),

    ("META", "US", "NASDAQ", "USD",
     "EQUITY", "America/New_York", True, "yfinance"),

    # Market benchmarks
    ("^NSEI", "IN", "NSE", "INR",
     "INDEX", "Asia/Kolkata", True, "yfinance"),

    ("^GSPC", "US", "INDEX", "USD",
     "INDEX", "America/New_York", True, "yfinance"),

    ("^IXIC", "US", "INDEX", "USD",
     "INDEX", "America/New_York", True, "yfinance")
]

schema = spark.table(
    "dbo.config_instruments"
).schema

instrument_df = spark.createDataFrame(
    instruments,
    schema=schema
)

target = DeltaTable.forName(
    spark,
    "dbo.config_instruments"
)

(
    target.alias("t")
    .merge(
        instrument_df.alias("s"),
        """
        t.symbol = s.symbol
        AND t.market = s.market
        AND t.source = s.source
        """
    )
    .whenNotMatchedInsertAll()
    .execute()
)

display(
    spark.table("dbo.config_instruments")
    .orderBy("market", "instrument_type", "symbol")
)

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

settings = [
    ("TRADING_MODE", "PAPER",
     "Paper trading only"),

    ("LIVE_TRADING_ENABLED", "false",
     "Live broker execution disabled"),

    ("ALLOW_LEVERAGE", "false",
     "Leverage prohibited"),

    ("ALLOW_SHORT_SELLING", "false",
     "Short selling prohibited"),

    ("ALLOW_AVERAGING_DOWN", "false",
     "Averaging down prohibited"),

    ("KILL_SWITCH", "true",
     "Emergency suspension active"),

    ("MAX_RISK_PER_TRADE", "0.005",
     "Maximum planned risk fraction"),

    ("MAX_DAILY_LOSS", "0.01",
     "Daily loss suspension threshold"),

    ("MAX_WEEKLY_LOSS", "0.03",
     "Weekly loss suspension threshold"),

    ("MAX_DRAWDOWN", "0.08",
     "Maximum drawdown suspension threshold"),

    ("MAX_SINGLE_STOCK_EXPOSURE", "0.20",
     "Maximum individual stock allocation"),

    ("MAX_OPEN_POSITIONS", "5",
     "Maximum simultaneous positions")
]

settings_df = spark.createDataFrame(
    settings,
    ["config_key", "config_value", "description"]
).withColumn(
    "updated_at",
    F.current_timestamp()
)

(
    DeltaTable.forName(spark, "dbo.config_system")
    .alias("t")
    .merge(
        settings_df.alias("s"),
        "t.config_key = s.config_key"
    )
    .whenNotMatchedInsertAll()
    .execute()
)

display(spark.table("dbo.config_system"))

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }

# CELL ********************

required_tables = [
    "bronze_stock_prices",
    "bronze_market_indices",
    "bronze_corporate_actions",
    "config_instruments",
    "config_system",
    "ops_ingestion_log"
]

for table in required_tables:

    assert spark.catalog.tableExists(
        f"dbo.{table}"
    ), f"Missing table: {table}"

    print(f"PASS: {table}")

equities = (
    spark.table("dbo.config_instruments")
    .filter("instrument_type = 'EQUITY' AND enabled = true")
    .count()
)

indices = (
    spark.table("dbo.config_instruments")
    .filter("instrument_type = 'INDEX' AND enabled = true")
    .count()
)

assert equities == 12, f"Unexpected equity count: {equities}"
assert indices == 3, f"Unexpected index count: {indices}"

print("Equities:", equities)
print("Indices:", indices)

print("PHASE 1 VALIDATION PASSED")

# METADATA ********************

# META {
# META   "language": "python",
# META   "language_group": "synapse_pyspark"
# META }
