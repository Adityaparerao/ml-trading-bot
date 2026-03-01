import numpy as np
import pandas as pd
from typing import Tuple, List, Dict
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings

warnings.filterwarnings('ignore')

class MLTradingBot:
    """Machine learning based trading bot for automated stock trading."""
    
    def __init__(self, lookback_period: int = 20):
        """Initialize ML trading bot with feature configuration.
        
        Args:
            lookback_period: Number of periods for technical features
        """
        self.lookback_period = lookback_period
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def calculate_technical_features(self, prices: pd.Series) -> pd.DataFrame:
        """Calculate technical indicators as features for ML model.
        
        Args:
            prices: Series of historical prices
            
        Returns:
            DataFrame with technical features
        """
        features = pd.DataFrame(index=prices.index)
        
        # Simple Moving Averages
        features['sma_5'] = prices.rolling(5).mean()
        features['sma_20'] = prices.rolling(20).mean()
        features['sma_50'] = prices.rolling(50).mean()
        
        # Relative Strength Index (RSI)
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        features['rsi'] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_12 = prices.ewm(span=12, adjust=False).mean()
        ema_26 = prices.ewm(span=26, adjust=False).mean()
        features['macd'] = ema_12 - ema_26
        features['macd_signal'] = features['macd'].ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        sma = prices.rolling(20).mean()
        std = prices.rolling(20).std()
        features['bb_upper'] = sma + (std * 2)
        features['bb_lower'] = sma - (std * 2)
        features['bb_position'] = (prices - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'])
        
        # Volume-based features (if available)
        features['price_change'] = prices.pct_change()
        features['volatility'] = prices.pct_change().rolling(20).std()
        
        return features.dropna()
    
    def prepare_training_data(self, prices: pd.Series) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare training data for ML model.
        
        Args:
            prices: Series of historical prices
            
        Returns:
            Tuple of (features, labels) for training
        """
        features = self.calculate_technical_features(prices)
        
        # Create labels: 1 for up movement, 0 for down
        labels = (prices.shift(-1) > prices).astype(int).iloc[:-1]
        
        return features.values[:-1], labels.values
    
    def train(self, prices: pd.Series) -> None:
        """Train the ML model on historical price data.
        
        Args:
            prices: Series of historical prices for training
        """
        X, y = self.prepare_training_data(prices)
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)
        self.is_trained = True
    
    def predict_signal(self, prices: pd.Series) -> str:
        """Generate trading signal based on ML model prediction.
        
        Args:
            prices: Recent price series
            
        Returns:
            Trading signal: 'buy', 'sell', or 'hold'
        """
        if not self.is_trained:
            return 'hold'
        
        features = self.calculate_technical_features(prices)
        if len(features) == 0:
            return 'hold'
        
        X_recent = features.iloc[-1:].values
        X_scaled = self.scaler.transform(X_recent)
        
        prediction = self.model.predict(X_scaled)[0]
        probability = self.model.predict_proba(X_scaled)[0][1]
        
        if prediction == 1 and probability > 0.6:
            return 'buy'
        elif prediction == 0 and probability < 0.4:
            return 'sell'
        else:
            return 'hold'
    
    def backtest(self, prices: pd.Series, initial_capital: float = 10000) -> Dict[str, float]:
        """Backtest trading strategy on historical data.
        
        Args:
            prices: Series of historical prices
            initial_capital: Starting capital for backtest
            
        Returns:
            Dictionary with backtest metrics
        """
        position = 0
        capital = initial_capital
        portfolio_values = [capital]
        trades = []
        
        features = self.calculate_technical_features(prices)
        
        for i in range(len(features) - 1):
            X = features.iloc[i:i+1].values
            X_scaled = self.scaler.transform(X)
            
            prediction = self.model.predict(X_scaled)[0]
            
            if prediction == 1 and position == 0:  # Buy signal
                position = capital / prices.iloc[i]
                capital = 0
                trades.append(('buy', prices.iloc[i]))
            elif prediction == 0 and position > 0:  # Sell signal
                capital = position * prices.iloc[i]
                position = 0
                trades.append(('sell', prices.iloc[i]))
            
            if position > 0:
                portfolio_values.append(position * prices.iloc[i+1])
            else:
                portfolio_values.append(capital)
        
        total_return = (portfolio_values[-1] - initial_capital) / initial_capital
        
        return {
            'total_return': total_return,
            'final_value': portfolio_values[-1],
            'num_trades': len(trades),
            'max_drawdown': self._calculate_max_drawdown(portfolio_values)
        }
    
    def _calculate_max_drawdown(self, values: List[float]) -> float:
        """Calculate maximum drawdown from portfolio values."""
        cummax = np.maximum.accumulate(values)
        drawdown = (np.array(values) - cummax) / cummax
        return np.min(drawdown)


if __name__ == '__main__':
    # Example usage
    np.random.seed(42)
    dates = pd.date_range('2022-01-01', periods=500)
    prices = pd.Series(
        100 + np.cumsum(np.random.randn(500) * 2),
        index=dates
    )
    
    bot = MLTradingBot(lookback_period=20)
    bot.train(prices[:400])
    
    # Test on recent data
    signal = bot.predict_signal(prices[380:400])
    print(f"Trading Signal: {signal}")
    
    # Backtest
    metrics = bot.backtest(prices)
    print(f"\nBacktest Results:")
    print(f"Total Return: {metrics['total_return']:.2%}")
    print(f"Final Portfolio Value: ${metrics['final_value']:.2f}")
    print(f"Number of Trades: {metrics['num_trades']}")
    print(f"Max Drawdown: {metrics['max_drawdown']:.2%}")
