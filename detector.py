"""
Text Detector Module
Loads pre-trained model and provides prediction functionality
"""

import joblib
import os
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

class TextDetector:
    """Main detector class for AI vs Human text classification"""
    
    def __init__(self, model_path=None):
        self.model = None
        self.vectorizer = None
        self.model_path = model_path or self._get_default_model_path()
        self.vectorizer_path = self._get_default_vectorizer_path()
        self.is_loaded = False
        
    def _get_default_model_path(self):
        """Get default model path"""
        return str(Path(__file__).parent / 'models' / 'text_classifier.pkl')
    
    def _get_default_vectorizer_path(self):
        """Get default vectorizer path"""
        return str(Path(__file__).parent / 'models' / 'vectorizer.pkl')
    
    def load_model(self):
        """Load pre-trained model from disk"""
        
        if not os.path.exists(self.model_path):
            print(f"Model not found at: {self.model_path}")
            print("\nPlease train the model first by running:")
            print("   python train.py")
            return False
        
        if not os.path.exists(self.vectorizer_path):
            print(f"Vectorizer not found at: {self.vectorizer_path}")
            print("\nPlease train the model first by running:")
            print("   python train.py")
            return False
        
        try:
            print("Loading pre-trained model...")
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            self.is_loaded = True
            
            print("Model loaded successfully!")
            
            # Show model info
            if hasattr(self.model, 'classes_'):
                print(f"   Classes: {self.model.classes_}")
            if hasattr(self.model, 'n_features_in_'):
                print(f"   Features: {self.model.n_features_in_}")
            
            return True
            
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict(self, text):
        """Predict if text is human or AI written"""
        
        if not self.is_loaded:
            if not self.load_model():
                return None, 0
        
        # Validate input
        if not text or len(text.strip()) < 10:
            return None, 0
        
        try:
            # Transform text using the same vectorizer
            tfidf_input = self.vectorizer.transform([text])
            
            # Get prediction and confidence
            if hasattr(self.model, 'predict_proba'):
                proba = self.model.predict_proba(tfidf_input)[0]
                prediction = 1 if proba[1] > 0.5 else 0
                confidence = max(proba) * 100
            else:
                prediction = self.model.predict(tfidf_input)[0]
                confidence = 50
            
            return int(prediction), float(confidence)
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return None, 0
    
    def predict_batch(self, texts):
        """Predict multiple texts at once"""
        
        if not self.is_loaded:
            if not self.load_model():
                return None
        
        results = []
        for text in texts:
            prediction, confidence = self.predict(text)
            results.append((prediction, confidence))
        
        return results
    
    def get_model_info(self):
        """Get information about the loaded model"""
        if not self.is_loaded:
            return {"status": "not loaded"}
        
        info = {
            "status": "loaded",
            "model_type": type(self.model).__name__,
            "has_probability": hasattr(self.model, 'predict_proba')
        }
        
        if hasattr(self.model, 'classes_'):
            info["classes"] = self.model.classes_.tolist()
        
        return info

# For quick testing
if __name__ == "__main__":
    print("Testing TextDetector class...")
    detector = TextDetector()
    
    if detector.load_model():
        test_text = "This is a test sentence to check if the model works."
        prediction, confidence = detector.predict(test_text)
        
        if prediction == 0:
            result = "HUMAN"
        elif prediction == 1:
            result = "AI"
        else:
            result = "UNKNOWN"
        
        print(f"\nTest prediction: {result}")
        print(f"Confidence: {confidence:.1f}%")
    else:
        print("Failed to load model. Run 'python train.py' first.")