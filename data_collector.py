import krakenex
import pandas as pd
import time
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class KrakenDataCollector:
    """Collects historical OHLC data from Kraken exchange"""

    def __init__(self, pair='XXBTZEUR', interval=60):
        """
        Initialize Kraken data collector

        Args:
            pair: Trading pair (default: XXBTZEUR for BTC/EUR)
            interval: Time interval in minutes (1, 5, 15, 30, 60, 240, 1440, 10080, 21600)
        """
        self.kraken = krakenex.API()
        self.pair = pair
        self.interval = interval

    def fetch_ohlc_data(self, since=None):
        """
        Fetch OHLC (Open, High, Low, Close) data from Kraken

        Args:
            since: Unix timestamp to fetch data from

        Returns:
            DataFrame with OHLC data
        """
        try:
            params = {'pair': self.pair, 'interval': self.interval}
            if since:
                params['since'] = since

            response = self.kraken.query_public('OHLC', params)

            if response['error']:
                logger.error(f"Kraken API error: {response['error']}")
                return None

            data = response['result'][self.pair]

            # Convert to DataFrame
            df = pd.DataFrame(data, columns=[
                'timestamp', 'open', 'high', 'low', 'close', 'vwap', 'volume', 'count'
            ])

            # Convert types
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
            for col in ['open', 'high', 'low', 'close', 'vwap', 'volume']:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            df['count'] = pd.to_numeric(df['count'], errors='coerce').astype(int)

            return df

        except Exception as e:
            logger.error(f"Error fetching OHLC data: {str(e)}")
            return None

    def collect_historical_data(self, days=30, output_file='bitcoin_data.csv'):
        """
        Collect historical data for specified number of days

        Args:
            days: Number of days of historical data to collect
            output_file: Output CSV file path
        """
        logger.info(f"Starting data collection for {days} days...")

        # Calculate starting timestamp
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)
        since = int(start_time.timestamp())

        all_data = []

        while True:
            df = self.fetch_ohlc_data(since=since)

            if df is None or len(df) == 0:
                break

            all_data.append(df)
            logger.info(f"Fetched {len(df)} records. Last timestamp: {df['timestamp'].iloc[-1]}")

            # Get the last timestamp for next request
            last_timestamp = int(df['timestamp'].iloc[-1].timestamp())

            # Check if we've reached current time
            if last_timestamp >= int(end_time.timestamp()):
                break

            since = last_timestamp
            time.sleep(1)  # Rate limiting

        if not all_data:
            logger.error("No data collected")
            return None

        # Combine all data
        final_df = pd.concat(all_data, ignore_index=True)
        final_df = final_df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')

        # Save to CSV
        final_df.to_csv(output_file, index=False)
        logger.info(f"Saved {len(final_df)} records to {output_file}")

        return final_df


if __name__ == '__main__':
    collector = KrakenDataCollector(pair='XXBTZEUR', interval=60)
    df = collector.collect_historical_data(days=30, output_file='bitcoin_data.csv')

    if df is not None:
        print(f"\nData collection complete!")
        print(f"Total records: {len(df)}")
        print(f"\nFirst few records:")
        print(df.head())
        print(f"\nData summary:")
        print(df.describe())
