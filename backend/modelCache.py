"""
Model caching system to pre-train and store all models for fast switching
"""

import pickle
import os
import sys
import numpy as np
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from frozenModel import PICKING_MODEL_PATH, load_picking_model, model_version
from trainModel import train_model

# Lazy imports for deep learning frameworks
def _lazy_import_pytorch():
    """Lazy import PyTorch modules - only when actually needed"""
    try:
        from pytorchModel import train_pytorch_model, predict_pytorch
        return True
    except ImportError:
        print("⚠️ PyTorch not available")
        return False

def _lazy_import_tensorflow():
    """Lazy import TensorFlow modules - only when actually needed"""
    try:
        return True
    except ImportError:
        print("⚠️ TensorFlow not available")
        return False

def _lazy_import_ensemble():
    """Lazy import Ensemble modules - only when actually needed"""
    try:
        from ensembleModel import NBAEnsemblePredictor
        return True
    except ImportError:
        print("⚠️ Ensemble not available")
        return False

class ModelCache:
    """
    Cache system for pre-trained models to enable fast switching
    """
    
    def __init__(self, cache_dir="model_cache", picking_model_path=PICKING_MODEL_PATH):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
        self.picking_model_path = Path(picking_model_path)
        self.models = {}
        # The logistic regression is the frozen picking model: it is loaded
        # from the committed file and never trained here (docs/adr/0002).
        self._load_picking_model()
        self.model_version = model_version(self.picking_model_path)
        self.is_trained = True
        # Whether the other, selectable models have been trained or loaded.
        self.others_trained = False

    def _load_picking_model(self):
        self.models['logreg'] = load_picking_model(self.picking_model_path)
    
    def train_all_models(self, X, y, quick_mode=True):
        """
        Train all models and cache them for fast access
        
        Args:
            X: Feature matrix
            y: Target variable
            quick_mode: If True, use fewer epochs for faster training
        """
        print("🚀 Training all models for fast switching...")
        print("="*60)
        
        # Training parameters based on mode
        if quick_mode:
            pytorch_epochs = 20
            tensorflow_epochs = 20
            print("⚡ Quick mode: Using fewer epochs for faster training")
        else:
            pytorch_epochs = 50
            tensorflow_epochs = 50
            print("🔥 Full mode: Using full epochs for best performance")
        
        # 1. Traditional ML Models (Fast)
        print("\n1. Training Traditional ML Models")
        print("-" * 40)
        
        # logreg is not here: it is the frozen picking model, never retrained.
        traditional_models = ['xgb', 'rf']
        for model_type in traditional_models:
            try:
                print(f"Training {model_type.upper()}...")
                # Scaling lives inside the pipeline, so the model is self-contained.
                model, _, _ = train_model(X, y, model_type=model_type)
                self.models[model_type] = model
                print(f"✓ {model_type.upper()} trained successfully")
            except Exception as e:
                print(f"✗ {model_type.upper()} failed: {e}")
        
        # 2. PyTorch Model
        print("\n2. Training PyTorch Model")
        print("-" * 40)
        if _lazy_import_pytorch():
            try:
                print("Training PyTorch hybrid model...")
                from pytorchModel import train_pytorch_model
                model, test_data, scaler, train_losses = train_pytorch_model(
                    X, y, model_type='hybrid', epochs=pytorch_epochs
                )
                self.models['pytorch'] = model
                self.models['pytorch_scaler'] = scaler
                print("✓ PyTorch model trained successfully")
            except Exception as e:
                print(f"✗ PyTorch model failed: {e}")
        else:
            print("⚠️ PyTorch not available - skipping PyTorch model")
        
        # 3. TensorFlow Model
        print("\n3. Training TensorFlow Model")
        print("-" * 40)
        if _lazy_import_tensorflow():
            try:
                from tensorflowModel import train_tensorflow_model
                print("Training TensorFlow hybrid model...")
                model, test_data, history = train_tensorflow_model(
                    X, y, model_type='hybrid', epochs=tensorflow_epochs
                )
                self.models['tensorflow'] = model
                print("✓ TensorFlow model trained successfully")
            except Exception as e:
                print(f"✗ TensorFlow model failed: {e}")
        else:
            print("⚠️ TensorFlow not available - skipping TensorFlow model")
        
        # 4. Ensemble Model
        print("\n4. Training Ensemble Model")
        print("-" * 40)
        if _lazy_import_ensemble():
            try:
                print("Training ensemble model...")
                from ensembleModel import NBAEnsemblePredictor
                ensemble = NBAEnsemblePredictor()
                ensemble.fit(X, y)
                self.models['ensemble'] = ensemble
                print("✓ Ensemble model trained successfully")
            except Exception as e:
                print(f"✗ Ensemble model failed: {e}")
        else:
            print("⚠️ Ensemble model not available - skipping ensemble model")
        
        self.others_trained = True
        print(f"\n🎉 All models trained! Ready for fast switching.")
        
        return self.models
    
    def get_model(self, model_type):
        """
        Get a pre-trained model by type
        
        Args:
            model_type: 'xgb', 'rf', 'logreg', 'pytorch', 'tensorflow', 'ensemble'
        
        Returns:
            model, scaler (if applicable)
        """
        if not self.is_trained:
            raise ValueError("Models not trained yet. Call train_all_models() first.")
        
        if model_type not in self.models:
            raise ValueError(f"Model type '{model_type}' not available")
        
        if model_type == 'pytorch':
            return self.models['pytorch'], self.models.get('pytorch_scaler')
        return self.models[model_type], None
    
    def save_models(self, filename="cached_models.pkl"):
        """
        Save all trained models to disk
        """
        if not self.is_trained:
            raise ValueError("No models to save. Train models first.")
        
        cache_file = self.cache_dir / filename
        
        # Save models (excluding scaler which is handled separately)
        # The frozen logreg already lives in its committed file.
        models_to_save = {k: v for k, v in self.models.items()
                          if k not in ('pytorch_scaler', 'logreg')}
        
        with open(cache_file, 'wb') as f:
            pickle.dump(models_to_save, f)
        
        # Save scaler separately if it exists
        if 'pytorch_scaler' in self.models:
            scaler_file = self.cache_dir / "pytorch_scaler.pkl"
            with open(scaler_file, 'wb') as f:
                pickle.dump(self.models['pytorch_scaler'], f)
        
        print(f"💾 Models saved to {cache_file}")
    
    def load_models(self, filename="cached_models.pkl"):
        """
        Load pre-trained models from disk
        """
        cache_file = self.cache_dir / filename
        scaler_file = self.cache_dir / "pytorch_scaler.pkl"
        
        if not cache_file.exists():
            print(f"❌ Cache file {cache_file} not found")
            return False
        
        try:
            with open(cache_file, 'rb') as f:
                cached = pickle.load(f)

            # Load scaler if it exists
            if scaler_file.exists():
                with open(scaler_file, 'rb') as f:
                    cached['pytorch_scaler'] = pickle.load(f)

            # A cache never overrides the committed picking model.
            cached.pop('logreg', None)
            self.models.update(cached)
            self.others_trained = True
            print(f"✅ Models loaded from {cache_file}")
            print(f"Available models: {list(self.models.keys())}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading models: {e}")
            return False
    
    def get_available_models(self):
        """
        Get list of available model types
        """
        if not self.is_trained:
            return []
        
        available = []
        for model_type in ['xgb', 'rf', 'logreg', 'pytorch', 'tensorflow', 'ensemble']:
            if model_type in self.models:
                available.append(model_type)
        
        return available
    
    def predict(self, model_type, X):
        """
        Make prediction using cached model
        
        Args:
            model_type: Type of model to use
            X: Feature matrix
        
        Returns:
            prediction, probability
        """
        model, scaler = self.get_model(model_type)
        
        if model_type == 'pytorch':
            if _lazy_import_pytorch():
                from pytorchModel import predict_pytorch
                return predict_pytorch(model, X, scaler)
            else:
                raise ValueError("PyTorch model not available")
        elif model_type == 'tensorflow':
            if _lazy_import_tensorflow():
                y_pred, y_proba = model.predict(X)
                return y_pred, y_proba
            else:
                raise ValueError("TensorFlow model not available")
        elif model_type == 'ensemble':
            if _lazy_import_ensemble():
                return model.predict_ensemble(X)
            else:
                raise ValueError("Ensemble model not available")
        else:  # Traditional ML pipelines (logreg, Random Forest, XGBoost)
            y_pred = model.predict(X)
            y_proba = model.predict_proba(X)
            return y_pred, y_proba

def create_model_cache(X, y, quick_mode=True, save_cache=True):
    """
    Convenience function to create and train model cache
    
    Args:
        X: Feature matrix
        y: Target variable
        quick_mode: Use fewer epochs for faster training
        save_cache: Save models to disk for future use
    
    Returns:
        ModelCache object
    """
    cache = ModelCache()
    
    # Try to load existing cache first
    if cache.load_models():
        print("🚀 Using cached models for instant switching!")
        return cache
    
    # Train new models if cache doesn't exist
    cache.train_all_models(X, y, quick_mode=quick_mode)
    
    if save_cache:
        cache.save_models()
    
    return cache
