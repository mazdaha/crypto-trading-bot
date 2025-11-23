import pandas as pd
import numpy as np


class TechnicalIndicators:
    """Calculate technical indicators for cryptocurrency price data"""

    @staticmethod
    def calculate_sma(df, column='close', window=20):
        """Simple Moving Average"""
        return df[column].rolling(window=window).mean()

    @staticmethod
    def calculate_ema(df, column='close', span=20):
        """Exponential Moving Average"""
        return df[column].ewm(span=span, adjust=False).mean()

    @staticmethod
    def calculate_rsi(df, column='close', period=14):
        """Relative Strength Index"""
        delta = df[column].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()

        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    @staticmethod
    def calculate_macd(df, column='close', fast=12, slow=26, signal=9):
        """Moving Average Convergence Divergence"""
        ema_fast = df[column].ewm(span=fast, adjust=False).mean()
        ema_slow = df[column].ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        macd_hist = macd - macd_signal

        return macd, macd_signal, macd_hist

    @staticmethod
    def calculate_bollinger_bands(df, column='close', window=20, num_std=2):
        """Bollinger Bands"""
        sma = df[column].rolling(window=window).mean()
        std = df[column].rolling(window=window).std()

        upper_band = sma + (std * num_std)
        lower_band = sma - (std * num_std)

        return upper_band, sma, lower_band

    @staticmethod
    def calculate_atr(df, period=14):
        """Average True Range"""
        high_low = df['high'] - df['low']
        high_close = np.abs(df['high'] - df['close'].shift())
        low_close = np.abs(df['low'] - df['close'].shift())

        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        atr = true_range.rolling(window=period).mean()

        return atr

    @staticmethod
    def calculate_obv(df):
        """On-Balance Volume"""
        obv = (np.sign(df['close'].diff()) * df['volume']).fillna(0).cumsum()
        return obv

    @staticmethod
    def add_all_indicators(df):
        """
        Add all technical indicators to the dataframe

        Args:
            df: DataFrame with OHLC data

        Returns:
            DataFrame with added technical indicators
        """
        df = df.copy()

        # Moving Averages
        df['sma_20'] = TechnicalIndicators.calculate_sma(df, window=20)
        df['sma_50'] = TechnicalIndicators.calculate_sma(df, window=50)
        df['ema_12'] = TechnicalIndicators.calculate_ema(df, span=12)
        df['ema_26'] = TechnicalIndicators.calculate_ema(df, span=26)

        # RSI
        df['rsi'] = TechnicalIndicators.calculate_rsi(df)

        # MACD
        df['macd'], df['macd_signal'], df['macd_hist'] = TechnicalIndicators.calculate_macd(df)

        # Bollinger Bands
        df['bb_upper'], df['bb_middle'], df['bb_lower'] = TechnicalIndicators.calculate_bollinger_bands(df)

        # ATR
        df['atr'] = TechnicalIndicators.calculate_atr(df)

        # OBV
        df['obv'] = TechnicalIndicators.calculate_obv(df)

        # Price momentum
        df['price_change'] = df['close'].pct_change()
        df['price_change_5'] = df['close'].pct_change(periods=5)
        df['price_change_10'] = df['close'].pct_change(periods=10)

        # Volume indicators
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']

        # Volatility
        df['volatility'] = df['close'].rolling(window=20).std()

        return df
