"""
Главный AI сервис для управления предикторами
"""

from typing import Dict, List, Any, Optional
import pandas as pd
from datetime import datetime
from base import (
    BasePredictor, TradingSignal, ModelType, ModelMetrics, TrainingConfig,
    ModelRegistry, ConfigManager, Logger, ModelError, ValidationError
)
from models import RuleBasedPredictor, MLEnsemblePredictor
from enhanced_rule_based_predictor import EnhancedRuleBasedPredictor
from hybrid_predictor import HybridPredictor
from data_provider import CachedDataProvider, DataValidator
from features import TechnicalIndicators


class AIService:
    """Главный сервис для управления AI предикторами"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.logger = Logger(__name__)
        self.model_registry = ModelRegistry()
        self.config_manager = ConfigManager()
        self.data_provider = CachedDataProvider()
        self.data_validator = DataValidator()
        self.feature_engineer = TechnicalIndicators()
        
        # Загружаем конфигурацию
        if config_path:
            self.config_manager.load_config(config_path)
        
        # Инициализируем предикторы
        self._initialize_predictors()
        
        # Устанавливаем активную модель
        self._set_active_model()
    
    def _initialize_predictors(self) -> None:
        """Инициализировать предикторы"""
        try:
            # Rule-based предиктор
            rule_based = RuleBasedPredictor()
            self.model_registry.register_model("rule_based", rule_based)
            
            # Enhanced Rule-based предиктор с мульти-таймфрейм анализом
            enhanced_rule_based = EnhancedRuleBasedPredictor(self.data_provider)
            self.model_registry.register_model("enhanced_rule_based", enhanced_rule_based)

            # ML Ensemble предиктор
            ml_ensemble = MLEnsemblePredictor()
            self.model_registry.register_model("ml_ensemble", ml_ensemble)

            # Гибридный предиктор
            hybrid = HybridPredictor(self.data_provider)
            self.model_registry.register_model("hybrid", hybrid)
            
            self.logger.info("Predictors initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Error initializing predictors: {e}")
            raise
    
    def _set_active_model(self) -> None:
        """Установить активную модель"""
        active_model = self.config_manager.get('active_model', 'rule_based')
        
        if self.model_registry.set_active_model(active_model):
            self.logger.info(f"Active model set to: {active_model}")
        else:
            self.logger.warning(f"Failed to set active model: {active_model}")
            # Fallback to rule-based
            self.model_registry.set_active_model("rule_based")
    
    def predict(self, symbol: str, timeframe: str = '1h', limit: int = 100) -> TradingSignal:
        """Предсказать торговый сигнал"""
        try:
            # Получаем данные
            df = self.data_provider.fetch_data(symbol, timeframe, limit)
            if df is None:
                raise ValidationError(f"No data available for {symbol}")
            
            # Валидируем данные
            if not self.data_validator.validate_ohlcv_data(df, symbol):
                raise ValidationError(f"Invalid data for {symbol}")
            
            # Получаем активную модель
            active_model = self.model_registry.get_active_model()
            if not active_model:
                raise ModelError("No active model available")
            
            # Предсказываем
            signal = active_model.predict(df, symbol, timeframe)
            
            self.logger.info(f"Prediction for {symbol}: {signal.signal_type.value} (confidence: {signal.confidence:.3f})")
            return signal
            
        except Exception as e:
            self.logger.error(f"Error in prediction for {symbol}: {e}")
            raise
    
    def predict_batch(self, symbols: List[str], timeframe: str = '1h', limit: int = 100) -> Dict[str, TradingSignal]:
        """Предсказать сигналы для нескольких символов"""
        results = {}
        
        for symbol in symbols:
            try:
                signal = self.predict(symbol, timeframe, limit)
                results[symbol] = signal
            except Exception as e:
                self.logger.error(f"Failed to predict for {symbol}: {e}")
                continue
        
        self.logger.info(f"Batch prediction completed: {len(results)}/{len(symbols)} successful")
        return results
    
    def train_model(self, model_name: str, symbols: List[str], config: Optional[TrainingConfig] = None) -> ModelMetrics:
        """Обучить модель"""
        try:
            # Получаем модель
            model = self.model_registry.get_model(model_name)
            if not model:
                raise ModelError(f"Model {model_name} not found")
            
            # Создаем конфигурацию по умолчанию
            if config is None:
                config = TrainingConfig(
                    symbols=symbols,
                    timeframes=['1h'],
                    lookback_days=180,
                    min_samples_per_symbol=100,
                    test_size=0.2,
                    random_state=42,
                    feature_selection_k=50,
                    cross_validation_folds=5
                )
            
            # Получаем данные для обучения
            training_data = {}
            for symbol in symbols:
                df = self.data_provider.fetch_data(symbol, '1h', 2000)
                if df is not None and len(df) > config.min_samples_per_symbol:
                    training_data[symbol] = df
            
            if not training_data:
                raise ValidationError("No valid training data available")
            
            self.logger.info(f"Training {model_name} with {len(training_data)} symbols")
            
            # Обучаем модель
            metrics = model.train(training_data, config)
            
            # Сохраняем модель
            model_path = f"models/{model_name}_{metrics.model_version}.joblib"
            model.save_model(model_path)
            
            # Обновляем активную модель если это ML модель
            if model_name == "ml_ensemble":
                self.model_registry.set_active_model(model_name)
                self.config_manager.set('active_model', model_name)
            
            self.logger.info(f"Model {model_name} trained successfully. Accuracy: {metrics.accuracy:.3f}")
            return metrics
            
        except Exception as e:
            self.logger.error(f"Error training model {model_name}: {e}")
            raise
    
    def get_model_info(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Получить информацию о модели"""
        if model_name:
            model = self.model_registry.get_model(model_name)
            if not model:
                return {"error": f"Model {model_name} not found"}
            
            return {
                "name": model_name,
                "type": model.model_type.value,
                "is_trained": model.is_trained,
                "metrics": model.metrics.__dict__ if model.metrics else None
            }
        else:
            # Информация о всех моделях
            models_info = {}
            for name in self.model_registry.list_models():
                model = self.model_registry.get_model(name)
                models_info[name] = {
                    "type": model.model_type.value,
                    "is_trained": model.is_trained,
                    "metrics": model.metrics.__dict__ if model.metrics else None
                }
            
            return {
                "models": models_info,
                "active_model": self.model_registry.active_model
            }
    
    def switch_model(self, model_name: str) -> bool:
        """Переключить активную модель"""
        try:
            if self.model_registry.set_active_model(model_name):
                self.config_manager.set('active_model', model_name)
                self.logger.info(f"Switched to model: {model_name}")
                return True
            else:
                self.logger.error(f"Failed to switch to model: {model_name}")
                return False
        except Exception as e:
            self.logger.error(f"Error switching model: {e}")
            return False
    
    def get_feature_importance(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Получить важность фичей"""
        model_name = model_name or self.model_registry.active_model
        if not model_name:
            return {"error": "No active model"}
        
        model = self.model_registry.get_model(model_name)
        if not model:
            return {"error": f"Model {model_name} not found"}
        
        if not model.is_trained:
            return {"error": "Model not trained"}
        
        # Для ML моделей получаем feature importance
        if hasattr(model, '_get_feature_importance'):
            feature_importance = model._get_feature_importance()
        else:
            feature_importance = {}
        
        return {
            "model": model_name,
            "feature_importance": feature_importance
        }
    
    def validate_data(self, symbol: str, timeframe: str = '1h', limit: int = 100) -> Dict[str, Any]:
        """Валидировать данные для символа"""
        try:
            df = self.data_provider.fetch_data(symbol, timeframe, limit)
            if df is None:
                return {"valid": False, "error": "No data available"}
            
            is_valid = self.data_validator.validate_ohlcv_data(df, symbol)
            
            return {
                "valid": is_valid,
                "symbol": symbol,
                "timeframe": timeframe,
                "rows": len(df),
                "columns": list(df.columns),
                "date_range": {
                    "start": df['timestamp'].min(),
                    "end": df['timestamp'].max()
                }
            }
            
        except Exception as e:
            return {"valid": False, "error": str(e)}
    
    def get_available_symbols(self) -> List[str]:
        """Получить список доступных символов"""
        # Это можно расширить для получения списка с API
        return [
            'BTCUSDT', 'ETHUSDT', 'BNBUSDT', 'ADAUSDT', 'SOLUSDT',
            'XRPUSDT', 'DOTUSDT', 'LINKUSDT', 'UNIUSDT', 'AVAXUSDT'
        ]
    
    def get_available_timeframes(self) -> List[str]:
        """Получить список доступных таймфреймов"""
        return ['1m', '5m', '15m', '30m', '1h', '4h', '1d', '1w']
    
    def health_check(self) -> Dict[str, Any]:
        """Проверка здоровья сервиса"""
        try:
            # Проверяем доступность данных
            test_df = self.data_provider.fetch_data('BTCUSDT', '1h', 10)
            data_available = test_df is not None and len(test_df) > 0
            
            # Проверяем модели
            models_status = {}
            for name in self.model_registry.list_models():
                model = self.model_registry.get_model(name)
                models_status[name] = {
                    "available": model is not None,
                    "trained": model.is_trained if model else False
                }
            
            return {
                "status": "healthy",
                "timestamp": datetime.now().isoformat(),
                "data_available": data_available,
                "active_model": self.model_registry.active_model,
                "models": models_status,
                "available_symbols": len(self.get_available_symbols()),
                "available_timeframes": len(self.get_available_timeframes())
            }
            
        except Exception as e:
            return {
                "status": "unhealthy",
                "timestamp": datetime.now().isoformat(),
                "error": str(e)
            }
