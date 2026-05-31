"""
NOAA Climate Data Online (CDO) API Client
Fetches weather data for Texas stations and uploads to S3.
"""

import os
import json
import time
import logging
import argparse
from datetime import datetime, timedelta
from typing import Optional

import requests
import pandas as pd
import boto3
from dotenv import load_dotenv

from utils.config import Config
from utils.logger import get_logger

load_dotenv()
logger = get_logger(__name__)

# Major Texas weather stations (GHCND IDs)
TEXAS_STATIONS = {
    "houston":     "GHCND:USW00012960",
    "dallas":      "GHCND:USW00003927",
    "austin":      "GHCND:USW00013904",
    "san_antonio": "GHCND:USW00012921",
    "el_paso":     "GHCND:USW00023044",
    "lubbock":     "GHCND:USW00023042",
    "amarillo":    "GHCND:USW00023047",
    "corpus_christi": "GHCND:USW00012924",
    "brownsville": "GHCND:USW00012919",
    "waco":        "GHCND:USW00013958",
}

DATATYPES = ["TMAX", "TMIN", "PRCP", "SNOW", "AWND", "TAVG"]


class NOAAClient:
    """Client for NOAA CDO API with rate limiting and retry logic."""

    BASE_URL = "https://www.ncdc.noaa.gov/cdo-web/api/v2"

    def __init__(self, token: Optional[str] = None):
        self.token = token or os.environ["NOAA_API_TOKEN"]
        self.session = requests.Session()
        self.session.headers.update({"token": self.token})
        self._request_count = 0

    def _get(self, endpoint: str, params: dict) -> dict:
        """Make a GET request with rate limiting (5 req/sec NOAA limit)."""
        url = f"{self.BASE_URL}/{endpoint}"
        self._request_count += 1
        if self._request_count % 5 == 0:
            time.sleep(1)

        for attempt in range(3):
            try:
                resp = self.session.get(url, params=params, timeout=30)
                resp.raise_for_status()
                return resp.json()
            except requests.exceptions.HTTPError as e:
                if resp.status_code == 429:
                    logger.warning("Rate limited, sleeping 60s...")
                    time.sleep(60)
                elif attempt == 2:
                    raise
            except requests.exceptions.RequestException as e:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

        return {}

    def fetch_daily_data(
        self,
        station_id: str,
        start_date: str,
        end_date: str,
        datatypes: list = None,
    ) -> pd.DataFrame:
        """
        Fetch daily weather observations for a station.

        Args:
            station_id: GHCND station identifier
            start_date: 'YYYY-MM-DD'
            end_date:   'YYYY-MM-DD'
            datatypes:  list of NOAA datatype codes

        Returns:
            DataFrame with columns: date, datatype, value, station
        """
        datatypes = datatypes or DATATYPES
        all_results = []
        limit = 1000
        offset = 1

        logger.info(f"Fetching {station_id} from {start_date} to {end_date}")

        while True:
            params = {
                "datasetid": "GHCND",
                "stationid": station_id,
                "startdate": start_date,
                "enddate": end_date,
                "datatypeid": ",".join(datatypes),
                "units": "standard",
                "limit": limit,
                "offset": offset,
            }

            data = self._get("data", params)
            results = data.get("results", [])

            if not results:
                break

            all_results.extend(results)

            metadata = data.get("metadata", {}).get("resultset", {})
            total = metadata.get("count", 0)
            if offset + limit > total:
                break
            offset += limit

        if not all_results:
            logger.warning(f"No data returned for {station_id}")
            return pd.DataFrame()

        df = pd.DataFrame(all_results)
        df["date"] = pd.to_datetime(df["date"])
        df["station"] = station_id

        # Pivot to wide format: one row per date
        df_wide = df.pivot_table(
            index=["station", "date"],
            columns="datatype",
            values="value",
            aggfunc="mean",
        ).reset_index()

        df_wide.columns.name = None
        logger.info(f"Fetched {len(df_wide)} records for {station_id}")
        return df_wide

    def fetch_all_stations(
        self,
        stations: dict,
        start_date: str,
        end_date: str,
    ) -> pd.DataFrame:
        """Fetch data for all stations and concatenate."""
        frames = []
        for city, station_id in stations.items():
            try:
                df = self.fetch_daily_data(station_id, start_date, end_date)
                df["city"] = city
                frames.append(df)
            except Exception as e:
                logger.error(f"Failed to fetch {city}: {e}")
                continue

        if not frames:
            return pd.DataFrame()

        combined = pd.concat(frames, ignore_index=True)
        logger.info(f"Total records fetched: {len(combined)}")
        return combined


class S3Uploader:
    """Uploads DataFrames to S3 as JSON or Parquet."""

    def __init__(self, bucket: str):
        self.bucket = bucket
        self.s3 = boto3.client("s3")

    def upload_dataframe(
        self,
        df: pd.DataFrame,
        prefix: str,
        file_format: str = "parquet",
    ) -> str:
        """Upload DataFrame to S3. Returns S3 URI."""
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}/{timestamp}.{file_format}"

        import io
        buffer = io.BytesIO()

        if file_format == "parquet":
            df.to_parquet(buffer, index=False, engine="pyarrow")
            content_type = "application/octet-stream"
        elif file_format == "json":
            content = df.to_json(orient="records", date_format="iso")
            buffer.write(content.encode())
            content_type = "application/json"
        else:
            raise ValueError(f"Unsupported format: {file_format}")

        buffer.seek(0)
        self.s3.put_object(
            Bucket=self.bucket,
            Key=filename,
            Body=buffer.read(),
            ContentType=content_type,
        )

        s3_uri = f"s3://{self.bucket}/{filename}"
        logger.info(f"Uploaded {len(df)} rows to {s3_uri}")
        return s3_uri


def parse_args():
    parser = argparse.ArgumentParser(description="Ingest NOAA Texas weather data")
    parser.add_argument("--stations", default="all", help="'all' or comma-separated city names")
    parser.add_argument("--days", type=int, default=30, help="Number of days back from today")
    parser.add_argument("--format", default="parquet", choices=["parquet", "json"])
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config()

    end_date = datetime.utcnow().strftime("%Y-%m-%d")
    start_date = (datetime.utcnow() - timedelta(days=args.days)).strftime("%Y-%m-%d")

    stations = TEXAS_STATIONS
    if args.stations != "all":
        requested = args.stations.split(",")
        stations = {k: v for k, v in TEXAS_STATIONS.items() if k in requested}

    client = NOAAClient()
    uploader = S3Uploader(bucket=config.S3_RAW_BUCKET)

    df = client.fetch_all_stations(stations, start_date, end_date)

    if df.empty:
        logger.error("No data fetched. Exiting.")
        return

    s3_uri = uploader.upload_dataframe(
        df,
        prefix=f"weather/raw/date={end_date}",
        file_format=args.format,
    )
    logger.info(f"Pipeline complete. Data at: {s3_uri}")


if __name__ == "__main__":
    main()
