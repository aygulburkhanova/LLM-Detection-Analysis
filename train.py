"""
Train the AI vs Human Text Detector Model
Run this script once to train and save the model
"""

import pandas as pd
import joblib
import os
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report
import numpy as np

warnings.filterwarnings("ignore")

class ModelTrainer:
    """Train and save the text classification model"""
    
    def __init__(self, dataset_path=None):
        self.dataset_path = dataset_path or self._get_default_path()
        self.model_path = 'models/text_classifier.pkl'
        self.vectorizer_path = 'models/vectorizer.pkl'
        
        # Create models directory
        os.makedirs('models', exist_ok=True)
    
    def _get_default_path(self):
        """Get default dataset path (relative path for GitHub)"""
        return r"AI_Human.csv"
    
    def _analyze_dataset(self, df):
        """Analyze dataset before training"""
        print("\n" + "="*50)
        print("DATASET ANALYSIS")
        print("="*50)
        
        class_dist = df['generated'].value_counts()
        print(f"Class distribution:")
        print(f"  Human: {class_dist[0]:,}")
        print(f"  AI: {class_dist[1]:,}")
        print(f"Ratio: {class_dist[0]/class_dist[1]:.2f} Human:AI")
        
        df['text_length'] = df['text'].str.len()
        print(f"\nAverage text length:")
        print(f"  Human: {df[df['generated']==0]['text_length'].mean():.0f} chars")
        print(f"  AI:    {df[df['generated']==1]['text_length'].mean():.0f} chars")
        
        return df
    
    def train(self, sample_size=50000, force_retrain=False):
        """Train the model with balanced dataset"""
        
        # Check if model already exists
        if not force_retrain and os.path.exists(self.model_path) and os.path.exists(self.vectorizer_path):
            print("Model already exists in 'models/' folder")
            print("   To retrain, delete the models or use force_retrain=True")
            return True
        
        print("\nStarting model training...")
        print("="*50)
        
        try:
            # Load dataset
            print(f"\nLoading dataset from: {self.dataset_path}")
            if not os.path.exists(self.dataset_path):
                print(f"Dataset not found at: {self.dataset_path}")
                print("\nPlease ensure the dataset exists or provide correct path:")
                print("  trainer = ModelTrainer('path/to/your/dataset.csv')")
                return False
            
            df = pd.read_csv(self.dataset_path)
            df = df.dropna(subset=['text', 'generated'])
            
            # Analyze dataset
            df = self._analyze_dataset(df)
            
            # Balance classes
            print("\n⚖️ Balancing dataset...")
            human_samples = df[df['generated'] == 0]
            ai_samples = df[df['generated'] == 1]
            
            n_samples = min(len(human_samples), len(ai_samples), sample_size)
            
            human_sample = human_samples.sample(n=n_samples, random_state=42)
            ai_sample = ai_samples.sample(n=n_samples, random_state=42)
            
            balanced_df = pd.concat([human_sample, ai_sample])
            balanced_df = balanced_df.sample(frac=1, random_state=42)
            
            print(f"   Balanced dataset: {len(balanced_df):,} samples")
            print(f"   Human: {n_samples:,}, AI: {n_samples:,}")
            
            # Split data
            print("\nSplitting data into train/test sets...")
            X_train, X_test, y_train, y_test = train_test_split(
                balanced_df['text'], balanced_df['generated'], 
                test_size=0.2, random_state=42
            )
            
            # Create TF-IDF features
            print("\nExtracting features (TF-IDF with n-grams)...")
            self.vectorizer = TfidfVectorizer(
                stop_words='english',
                max_df=0.8,
                min_df=2,
                ngram_range=(1, 3),
                max_features=15000
            )
            
            X_train_tfidf = self.vectorizer.fit_transform(X_train)
            X_test_tfidf = self.vectorizer.transform(X_test)
            print(f"   Feature matrix shape: {X_train_tfidf.shape}")
            
            # Train model
            print("\nTraining Logistic Regression model...")
            self.model = LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
                class_weight='balanced'
            )
            
            self.model.fit(X_train_tfidf, y_train)
            
            # Evaluate
            print("\nEvaluating model performance...")
            y_pred = self.model.predict(X_test_tfidf)
            
            print("\n" + "="*50)
            print("CLASSIFICATION REPORT")
            print("="*50)
            print(classification_report(y_test, y_pred, target_names=['Human', 'AI']))
            
            # Cross-validation
            cv_scores = cross_val_score(self.model, X_train_tfidf, y_train, cv=5)
            print(f"\nCross-validation scores: {cv_scores}")
            print(f"Average CV score: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
            
            # Calculate accuracy on test set
            test_accuracy = (y_pred == y_test).mean()
            print(f"\nTest Accuracy: {test_accuracy:.3%}")
            
            # Save model
            print("\nSaving model to disk...")
            joblib.dump(self.model, self.model_path)
            joblib.dump(self.vectorizer, self.vectorizer_path)
            
            print(f"   Model saved to: {self.model_path}")
            print(f"   Vectorizer saved to: {self.vectorizer_path}")
            
            print("\n" + "="*50)
            print("TRAINING COMPLETE!")
            print("="*50)
            print("\nYou can now use the model with main.py")
            
            return True
            
        except Exception as e:
            print(f"\n❌ Training error: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """Main training function"""
    
    
    # You can change the dataset path here if needed
    DATASET_PATH = r".\kagglehub\datasets\shanegerami\ai-vs-human-text\versions\1\AI_Human.csv"
    
    trainer = ModelTrainer(DATASET_PATH)
    
    # Train with 50,000 samples (balanced)
    success = trainer.train(sample_size=50000, force_retrain=False)
    
    if not success:
        print("\nTraining failed. Please check:")
        print("   1. Dataset path is correct")
        print("   2. Dataset file exists")
        print("   3. You have necessary permissions")
        
        # Ask if user wants to specify different path
        response = input("\nDo you want to specify a different dataset path? (yes/no): ")
        if response.lower() == 'yes':
            new_path = input("Enter full path to CSV file: ")
            trainer = ModelTrainer(new_path)
            trainer.train(force_retrain=True)

if __name__ == "__main__":
    main()