import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from keras.models import Sequential, load_model
from keras.layers import Dense
import json
import logging
import os
import pickle
from datetime import datetime
from indicators import TechnicalIndicators
from data_collector import KrakenDataCollector


class CryptoTradingBot:
    """Enhanced cryptocurrency trading bot with ML predictions"""

    def __init__(self, config_path='config.json'):
        """Initialize the trading bot with configuration"""
        self.config = self.load_config(config_path)
        self.setup_logging()
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.data_collector = KrakenDataCollector(
            pair=self.config['kraken']['trading_pair'],
            interval=self.config['kraken']['interval']
        )

        self.lgb_model = None
        self.nn_model = None
        self.feature_columns = None

        # Create models directory
        os.makedirs(self.config['models']['save_path'], exist_ok=True)

    def load_config(self, config_path):
        """Load configuration from JSON file"""
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"Config file not found: {config_path}")
            print("Using config.example.json as template...")
            with open('config.example.json', 'r') as f:
                config = json.load(f)
            # Save as config.json
            with open('config.json', 'w') as f:
                json.dump(config, f, indent=2)
            return config

    def setup_logging(self):
        """Setup logging configuration"""
        log_level = getattr(logging, self.config['logging']['level'])
        log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

        logging.basicConfig(
            level=log_level,
            format=log_format,
            handlers=[
                logging.FileHandler(self.config['logging']['file']),
                logging.StreamHandler()
            ]
        )

    def collect_data(self):
        """Collect historical data if not available"""
        csv_file = self.config['data']['csv_file']

        if not os.path.exists(csv_file):
            self.logger.info(f"Data file not found. Collecting historical data...")
            df = self.data_collector.collect_historical_data(
                days=self.config['data']['historical_days'],
                output_file=csv_file
            )
            return df
        else:
            self.logger.info(f"Loading data from {csv_file}")
            return pd.read_csv(csv_file)

    def prepare_features(self, df):
        """Prepare features with technical indicators"""
        self.logger.info("Preparing features with technical indicators...")

        # Add technical indicators
        df = TechnicalIndicators.add_all_indicators(df)

        # Drop rows with NaN values (from indicator calculations)
        df = df.dropna()

        # Define feature columns (exclude timestamp and target)
        self.feature_columns = [col for col in df.columns
                                if col not in ['timestamp', 'close']]

        self.logger.info(f"Total features: {len(self.feature_columns)}")
        return df

    def train_models(self, X_train, y_train, X_test, y_test):
        """Train both LightGBM and Neural Network models"""
        self.logger.info("Training LightGBM model...")

        # Train LightGBM
        lgb_train = lgb.Dataset(X_train, y_train)
        lgb_test = lgb.Dataset(X_test, y_test, reference=lgb_train)

        params = self.config['models']['lightgbm']
        params_copy = params.copy()
        num_boost_round = params_copy.pop('num_boost_round')
        early_stopping_rounds = params_copy.pop('early_stopping_rounds')

        self.lgb_model = lgb.train(
            params_copy,
            lgb_train,
            num_boost_round=num_boost_round,
            valid_sets=[lgb_train, lgb_test],
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping_rounds),
                lgb.log_evaluation(100)
            ]
        )

        # Train Neural Network
        self.logger.info("Training Neural Network model...")
        nn_config = self.config['models']['neural_network']

        self.nn_model = Sequential()
        self.nn_model.add(Dense(
            nn_config['layers'][0],
            input_dim=X_train.shape[1],
            activation=nn_config['activation']
        ))
        self.nn_model.add(Dense(
            nn_config['layers'][1],
            activation=nn_config['activation']
        ))
        self.nn_model.add(Dense(1))

        self.nn_model.compile(
            loss=nn_config['loss'],
            optimizer=nn_config['optimizer']
        )

        self.nn_model.fit(
            X_train, y_train,
            epochs=nn_config['epochs'],
            batch_size=nn_config['batch_size'],
            verbose=1,
            validation_data=(X_test, y_test)
        )

    def evaluate_models(self, X_test, y_test):
        """Evaluate both models and return metrics"""
        self.logger.info("Evaluating models...")

        # LightGBM predictions
        y_pred_lgb = self.lgb_model.predict(X_test, num_iteration=self.lgb_model.best_iteration)

        # Neural Network predictions
        y_pred_nn = self.nn_model.predict(X_test).flatten()

        # Calculate metrics for LightGBM
        lgb_metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_lgb)),
            'mae': mean_absolute_error(y_test, y_pred_lgb),
            'r2': r2_score(y_test, y_pred_lgb)
        }

        # Calculate metrics for Neural Network
        nn_metrics = {
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred_nn)),
            'mae': mean_absolute_error(y_test, y_pred_nn),
            'r2': r2_score(y_test, y_pred_nn)
        }

        self.logger.info(f"LightGBM - RMSE: {lgb_metrics['rmse']:.2f}, MAE: {lgb_metrics['mae']:.2f}, R²: {lgb_metrics['r2']:.4f}")
        self.logger.info(f"Neural Network - RMSE: {nn_metrics['rmse']:.2f}, MAE: {nn_metrics['mae']:.2f}, R²: {nn_metrics['r2']:.4f}")

        return lgb_metrics, nn_metrics, y_pred_lgb, y_pred_nn

    def save_models(self):
        """Save trained models to disk"""
        self.logger.info("Saving models...")

        save_path = self.config['models']['save_path']
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Save LightGBM model
        lgb_path = os.path.join(save_path, f'lgb_model_{timestamp}.txt')
        self.lgb_model.save_model(lgb_path)

        # Save Neural Network model
        nn_path = os.path.join(save_path, f'nn_model_{timestamp}.h5')
        self.nn_model.save(nn_path)

        # Save feature columns
        features_path = os.path.join(save_path, f'features_{timestamp}.pkl')
        with open(features_path, 'wb') as f:
            pickle.dump(self.feature_columns, f)

        self.logger.info(f"Models saved to {save_path}")
        return lgb_path, nn_path, features_path

    def load_models(self, lgb_path, nn_path, features_path):
        """Load trained models from disk"""
        self.logger.info("Loading models...")

        self.lgb_model = lgb.Booster(model_file=lgb_path)
        self.nn_model = load_model(nn_path)

        with open(features_path, 'rb') as f:
            self.feature_columns = pickle.load(f)

        self.logger.info("Models loaded successfully")

    def predict(self, data):
        """Make predictions using trained models"""
        if self.lgb_model is None or self.nn_model is None:
            raise ValueError("Models not trained or loaded")

        # Prepare features
        df = pd.DataFrame([data]) if isinstance(data, dict) else data
        df = TechnicalIndicators.add_all_indicators(df)
        X = df[self.feature_columns]

        # Get predictions
        lgb_pred = self.lgb_model.predict(X, num_iteration=self.lgb_model.best_iteration)
        nn_pred = self.nn_model.predict(X).flatten()

        # Average predictions
        avg_pred = (lgb_pred + nn_pred) / 2

        return {
            'lightgbm': float(lgb_pred[0]) if len(lgb_pred) > 0 else float(lgb_pred),
            'neural_network': float(nn_pred[0]),
            'average': float(avg_pred[0]) if len(avg_pred) > 0 else float(avg_pred)
        }

    def run(self):
        """Main execution flow"""
        try:
            self.logger.info("Starting Crypto Trading Bot...")

            # Collect data
            df = self.collect_data()
            self.logger.info(f"Loaded {len(df)} data points")

            # Prepare features
            df = self.prepare_features(df)

            # Prepare train/test split
            X = df[self.feature_columns]
            y = df['close']

            train_size = int(len(X) * self.config['data']['train_test_split'])
            X_train, X_test = X[:train_size], X[train_size:]
            y_train, y_test = y[:train_size], y[train_size:]

            self.logger.info(f"Training set size: {len(X_train)}, Test set size: {len(X_test)}")

            # Train models
            self.train_models(X_train, y_train, X_test, y_test)

            # Evaluate models
            lgb_metrics, nn_metrics, y_pred_lgb, y_pred_nn = self.evaluate_models(X_test, y_test)

            # Save models
            self.save_models()

            # Make a sample prediction on the latest data
            latest_data = df.iloc[-1]
            prediction = self.predict(df.tail(100))  # Use last 100 rows for context

            self.logger.info(f"Latest prediction: {prediction}")
            self.logger.info(f"Actual latest close: {latest_data['close']:.2f}")

            self.logger.info("Bot execution completed successfully!")

            return {
                'lgb_metrics': lgb_metrics,
                'nn_metrics': nn_metrics,
                'prediction': prediction
            }

        except Exception as e:
            self.logger.error(f"Error during bot execution: {str(e)}", exc_info=True)
            raise


if __name__ == '__main__':
    bot = CryptoTradingBot()
    results = bot.run()

    print("\n" + "="*50)
    print("FINAL RESULTS")
    print("="*50)
    print(f"\nLightGBM Performance:")
    for metric, value in results['lgb_metrics'].items():
        print(f"  {metric.upper()}: {value:.4f}")

    print(f"\nNeural Network Performance:")
    for metric, value in results['nn_metrics'].items():
        print(f"  {metric.upper()}: {value:.4f}")

    print(f"\nLatest Prediction:")
    for model, price in results['prediction'].items():
        print(f"  {model}: €{price:.2f}")
