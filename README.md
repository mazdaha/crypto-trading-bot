# Crypto Trading Bot

An enhanced cryptocurrency trading bot that uses machine learning to predict Bitcoin prices using data from the Kraken exchange.

## Features

### Core Functionality
- **Dual ML Models**: Uses both LightGBM (gradient boosting) and Neural Networks for price prediction
- **Technical Indicators**: Automatically calculates 20+ technical indicators including:
  - Moving Averages (SMA, EMA)
  - RSI (Relative Strength Index)
  - MACD (Moving Average Convergence Divergence)
  - Bollinger Bands
  - ATR (Average True Range)
  - OBV (On-Balance Volume)
  - Price momentum and volatility metrics

### Enhanced Features
- **Automated Data Collection**: Fetches historical OHLC data from Kraken API
- **Model Persistence**: Save and load trained models for reuse
- **Comprehensive Logging**: Detailed logging to both file and console
- **Configuration Management**: JSON-based configuration for easy customization
- **Model Evaluation**: Multiple metrics (RMSE, MAE, R²) for performance assessment
- **Error Handling**: Robust error handling throughout the codebase

## Project Structure

```
crypto-trading-bot/
├── bot.py                   # Original bot implementation
├── bot_refactored.py        # Enhanced bot with all improvements
├── data_collector.py        # Kraken data collection module
├── indicators.py            # Technical indicators calculation
├── config.example.json      # Configuration template
├── requirements.txt         # Python dependencies
├── models/                  # Saved models directory (auto-created)
└── README.md               # This file
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/crypto-trading-bot.git
cd crypto-trading-bot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure the bot:
```bash
cp config.example.json config.json
# Edit config.json with your settings
```

## Configuration

Edit `config.json` to customize the bot:

- **Kraken API**: Set your API credentials and trading pair
- **Data Settings**: Configure historical data collection
- **Model Parameters**: Adjust LightGBM and Neural Network hyperparameters
- **Trading Settings**: Enable/disable trading, risk management (not yet implemented)
- **Logging**: Set log level and output file

## Usage

### Collect Historical Data

```bash
python data_collector.py
```

This will fetch 30 days of hourly Bitcoin/EUR data from Kraken and save it to `bitcoin_data.csv`.

### Train and Run the Bot

Using the enhanced version:
```bash
python bot_refactored.py
```

Using the original version:
```bash
python bot.py
```

### What the Bot Does

1. **Data Collection**: Fetches historical OHLC data from Kraken
2. **Feature Engineering**: Calculates technical indicators
3. **Model Training**: Trains LightGBM and Neural Network models
4. **Evaluation**: Compares model performance on test data
5. **Prediction**: Makes price predictions on latest data
6. **Model Saving**: Saves trained models for future use

## Model Performance

The bot evaluates models using:
- **RMSE** (Root Mean Square Error): Lower is better
- **MAE** (Mean Absolute Error): Average prediction error
- **R²** (R-squared): Proportion of variance explained (closer to 1 is better)

## Technical Indicators Explained

- **SMA/EMA**: Trend identification and support/resistance levels
- **RSI**: Overbought/oversold conditions (0-100 scale)
- **MACD**: Momentum and trend direction
- **Bollinger Bands**: Volatility and price extremes
- **ATR**: Market volatility measurement
- **OBV**: Volume-based momentum indicator

## Safety Features

- Test mode enabled by default (no actual trading)
- Comprehensive error handling and logging
- Model validation before making predictions
- Configuration validation

## Limitations & Future Enhancements

### Current Limitations
- No actual trading execution (predictions only)
- No real-time prediction updates
- Limited to single trading pair
- No backtesting framework

### Planned Enhancements
- Real-time trading execution with Kraken API
- Advanced risk management (stop-loss, take-profit)
- Backtesting framework
- Multi-pair trading support
- Web dashboard for monitoring
- Alert system for trading signals
- Portfolio management

## Requirements

- Python 3.7+
- Active internet connection (for Kraken API)
- Sufficient disk space for model storage

## Disclaimer

This bot is for educational and research purposes only. Cryptocurrency trading involves substantial risk of loss. Always do your own research and never invest more than you can afford to lose. The authors are not responsible for any financial losses incurred from using this software.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

See LICENSE file for details.

## Acknowledgments

- [Kraken API](https://www.kraken.com/features/api) for market data
- [LightGBM](https://lightgbm.readthedocs.io/) for gradient boosting
- [TensorFlow/Keras](https://www.tensorflow.org/) for neural networks
