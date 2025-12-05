import pandas as pd
import string
import re
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
import numpy as np
import os

# Define spam indicators
SPAM_INDICATORS = {
    'urgency': ['urgent', 'immediate', 'act now', 'limited time', 'expires soon', 'today only'],
    'money': ['cash', 'money', '$', '₹', 'price', 'cost', 'free', 'discount', 'offer', 'cheap'],
    'prizes': ['won', 'winner', 'congratulations', 'selected', 'reward', 'prize', 'gift'],
    'suspicious_terms': ['click here', 'verify account', 'bank details', 'loan', 'credit', 'subscription'],
    'pressure': ['don\'t miss', 'last chance', 'only for you', 'exclusive', 'special offer']
}

def enhanced_clean_text(text):
    """Clean and normalize text"""
    text = str(text).lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    text = ' '.join(text.split())
    return text

def calculate_spam_score(message):
    """Calculate spam score based on indicators"""
    message = message.lower()
    score = 0
    total_indicators = 0
    
    for category, indicators in SPAM_INDICATORS.items():
        for indicator in indicators:
            if indicator in message:
                score += 1
            total_indicators += 1
    
    # Additional checks
    if re.search(r'\d{10}', message):  # Phone numbers
        score += 2
    if re.search(r'https?://\S+|www\.\S+', message):  # URLs
        score += 2
    if message.count('!') > 2:  # Multiple exclamation marks
        score += 1
    if re.search(r'[A-Z]{3,}', message):  # CAPS LOCK
        score += 1
        
    normalized_score = score / (total_indicators + 5)
    return normalized_score

def extract_features(text):
    """Extract additional features from text"""
    features = {
        'length': len(text),
        'word_count': len(text.split()),
        'uppercase_ratio': sum(1 for c in text if c.isupper()) / len(text) if text else 0,
        'digit_ratio': sum(1 for c in text if c.isdigit()) / len(text) if text else 0,
        'special_char_count': sum(1 for c in text if not c.isalnum() and not c.isspace()),
        'url_count': len(re.findall(r'https?://\S+|www\.\S+', text)),
        'email_count': len(re.findall(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', text)),
        'phone_count': len(re.findall(r'\d{10}|\(\d{3}\)\s*\d{3}[-.\s]?\d{4}', text)),
        'exclamation_count': text.count('!')
    }
    return pd.Series(features)

def train_and_save_model():
    """Train the model and save it to disk"""
    print("\n🤖 Starting Model Training Process...")
    print("=" * 50)
    
    # Check if spam.csv exists
    if not os.path.exists('spam.csv'):
        print("❌ Error: spam.csv file not found!")
        print("Please ensure spam.csv is in the same directory as this script.")
        return False
    
    try:
        # Load the dataset
        print("\n📂 Loading dataset...")
        df = pd.read_csv('spam.csv', encoding='latin-1')
        df = df.rename(columns={'v1': 'label', 'v2': 'text'})
        
        print(f"✓ Loaded {len(df)} messages")
        print(f"  - Spam: {sum(df['label'] == 'spam')}")
        print(f"  - Ham: {sum(df['label'] == 'ham')}")
        
        # Convert labels to binary
        df['label'] = df['label'].map({'ham': 0, 'spam': 1})
        
        # Clean the text data
        print("\n🧹 Cleaning text data...")
        df['cleaned_text'] = df['text'].apply(enhanced_clean_text)
        
        # Extract additional features
        print("🔍 Extracting features...")
        feature_df = df['text'].apply(extract_features)
        
        # Create TF-IDF features
        print("📊 Creating TF-IDF features...")
        tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 3),
            stop_words='english',
            min_df=2
        )
        text_features = tfidf.fit_transform(df['cleaned_text'])
        
        # Combine all features
        print("🔗 Combining features...")
        X = np.hstack([
            text_features.toarray(),
            feature_df.values
        ])
        y = df['label'].values
        
        # Split the data
        print("✂️ Splitting data (80% train, 20% test)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train Random Forest model
        print("\n🌲 Training Random Forest model...")
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        
        model.fit(X_train, y_train)
        
        # Evaluate the model
        print("\n📈 Evaluating model performance...")
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        print("\n" + "=" * 50)
        print("📊 MODEL PERFORMANCE:")
        print("=" * 50)
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"ROC-AUC Score: {roc_auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
        
        # Save the model and vectorizer
        print("\n💾 Saving model and vectorizer...")
        
        model_data = {
            'model': model,
            'vectorizer': tfidf,
            'feature_columns': feature_df.columns.tolist(),
            'spam_indicators': SPAM_INDICATORS,
            'accuracy': accuracy,
            'roc_auc': roc_auc
        }
        
        with open('spam_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        print("✅ Model saved successfully as 'spam_model.pkl'")
        print(f"📦 Model size: {os.path.getsize('spam_model.pkl') / 1024 / 1024:.2f} MB")
        
        print("\n" + "=" * 50)
        print("🎉 Training completed successfully!")
        print("=" * 50)
        print("\nYou can now run the Flask app with the trained model.")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("🚀 SPAM DETECTOR MODEL TRAINING")
    print("=" * 50)
    
    success = train_and_save_model()
    
    if success:
        print("\n✨ Ready to deploy! Run 'py app.py' to start the Flask server.")
    else:
        print("\n❌ Training failed. Please check the errors above.")
