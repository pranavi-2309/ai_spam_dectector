from flask import Flask, request, render_template, jsonify
import pickle
import os
import numpy as np
import pandas as pd
import string
import re

app = Flask(__name__)

# Global variables for model and vectorizer
model_data = None
model = None
vectorizer = None
feature_columns = None
SPAM_INDICATORS = None

def load_model():
    """Load the trained model from disk"""
    global model_data, model, vectorizer, feature_columns, SPAM_INDICATORS
    
    if not os.path.exists('spam_model.pkl'):
        print("⚠️ Warning: spam_model.pkl not found!")
        print("Please run 'py train_model.py' first to train the model.")
        return False
    
    try:
        with open('spam_model.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        model = model_data['model']
        vectorizer = model_data['vectorizer']
        feature_columns = model_data['feature_columns']
        SPAM_INDICATORS = model_data['spam_indicators']
        
        print("✅ Model loaded successfully!")
        print(f"   Accuracy: {model_data['accuracy']:.4f}")
        print(f"   ROC-AUC: {model_data['roc_auc']:.4f}")
        return True
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        return False

def enhanced_clean_text(text):
    """Clean and normalize text"""
    text = str(text).lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    text = ' '.join(text.split())
    return text

def calculate_spam_score(message):
    """Calculate spam score based on indicators"""
    if not SPAM_INDICATORS:
        return 0
    
    message = message.lower()
    score = 0
    total_indicators = 0
    
    for category, indicators in SPAM_INDICATORS.items():
        for indicator in indicators:
            if indicator in message:
                score += 1
            total_indicators += 1
    
    # Additional checks
    if re.search(r'\d{10}', message):
        score += 2
    if re.search(r'https?://\S+|www\.\S+', message):
        score += 2
    if message.count('!') > 2:
        score += 1
    if re.search(r'[A-Z]{3,}', message):
        score += 1
        
    normalized_score = score / (total_indicators + 5) if total_indicators > 0 else 0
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

def predict_from_text(text, threshold=0.4):
    """Predict if text is spam or ham using ML model"""
    if not text or not text.strip():
        return {'label': 'HAM', 'score': 0, 'reason': 'Empty or no content'}
    
    # Check if model is loaded
    if model is None or vectorizer is None:
        # Fallback to simple keyword-based detection
        spam_keywords = [
            'free', 'win', 'winner', 'prize', 'congratulations', 'click', 'offer',
            'buy now', 'limited time', 'urgent', 'lottery', 'claim', 'money', 'loan',
            'sex', 'discount', 'deal', 'cash', 'guarantee'
        ]
        lower = text.lower()
        hits = 0
        found = []
        for k in spam_keywords:
            if k in lower:
                hits += 1
                found.append(k)
        density = min(1, hits / 6)
        lengthFactor = min(1, max(0, 200 / max(20, len(text))))
        rawScore = round((0.6 * density + 0.4 * lengthFactor) * 100)
        label = 'SPAM' if rawScore >= 40 else 'HAM'
        reason = ', '.join(found[:5]) if found else 'no strong spam keywords'
        return {'label': label, 'score': rawScore, 'reason': reason}
    
    try:
        # Clean the message
        cleaned_msg = enhanced_clean_text(text)
        
        # Extract features
        features = extract_features(text)
        
        # Get TF-IDF features
        text_features = vectorizer.transform([cleaned_msg]).toarray()
        
        # Combine features
        X = np.hstack([
            text_features,
            features.values.reshape(1, -1)
        ])
        
        # Get model prediction
        model_prob = model.predict_proba(X)[0][1]
        
        # Get rule-based spam score
        spam_score = calculate_spam_score(text)
        
        # Check for aggressive spam patterns
        text_lower = text.lower()
        aggressive_spam = False
        
        # Check for legitimate use cases first
        legitimate_patterns = [
            'baby', 'birthday', 'wedding', 'graduation', 'anniversary',
            'promotion', 'new job', 'engagement', 'pregnancy', 'exam'
        ]
        is_likely_legitimate = any(pattern in text_lower for pattern in legitimate_patterns)
        
        # Comprehensive spam pattern detection
        spam_score_boost = 0
        
        # 1. Financial/Banking scams
        if (('atm' in text_lower or 'bank' in text_lower or 'account' in text_lower or 'card' in text_lower) and
            ('block' in text_lower or 'suspend' in text_lower or 'verify' in text_lower or 'expired' in text_lower)):
            spam_score_boost += 0.4
        
        # 2. Loan/Credit spam
        if (('loan' in text_lower or 'credit' in text_lower or 'money' in text_lower or 'cash' in text_lower) and
            ('instant' in text_lower or 'immediately' in text_lower or 'apply now' in text_lower or 
             'no document' in text_lower or 'approved' in text_lower or 'guaranteed' in text_lower)):
            spam_score_boost += 0.4
        
        # 3. Password/Security phishing
        if ('password' in text_lower or 'otp' in text_lower or 'pin' in text_lower) and \
           ('reply' in text_lower or 'share' in text_lower or 'send' in text_lower or 'enter' in text_lower):
            spam_score_boost += 0.5
        
        # 4. Prize/Lottery scams
        if ('won' in text_lower or 'winner' in text_lower or 'selected' in text_lower or 'lottery' in text_lower) and \
           ('prize' in text_lower or 'reward' in text_lower or 'crore' in text_lower or 'lakh' in text_lower or 'trip' in text_lower):
            spam_score_boost += 0.4
        
        # 5. Urgent action required
        if ('urgent' in text_lower or 'immediately' in text_lower or 'final notice' in text_lower or 'last chance' in text_lower) and \
           ('verify' in text_lower or 'pay' in text_lower or 'act' in text_lower or 'confirm' in text_lower):
            spam_score_boost += 0.3
        
        # 6. Payment/Parcel delivery scams
        if ('parcel' in text_lower or 'shipment' in text_lower or 'delivery' in text_lower or 'package' in text_lower) and \
           ('pay' in text_lower or 'fee' in text_lower or 'pending' in text_lower or 'waiting' in text_lower):
            spam_score_boost += 0.4
        
        # 7. Discount/Deal spam
        if ('discount' in text_lower or 'off' in text_lower or 'sale' in text_lower) and \
           (re.search(r'\d+%', text) or 'limited' in text_lower or 'hurry' in text_lower):
            spam_score_boost += 0.2
        
        # 8. Social media follower scams
        if ('follower' in text_lower or 'subscriber' in text_lower or 'like' in text_lower) and \
           ('instant' in text_lower or 'increase' in text_lower or '10k' in text_lower or '1k' in text_lower):
            spam_score_boost += 0.3
        
        # 9. UPI/Payment gateway scams
        if ('upi' in text_lower or 'paytm' in text_lower or 'phonepe' in text_lower or 'gpay' in text_lower) and \
           ('suspicious' in text_lower or 'block' in text_lower or 'secure' in text_lower or 'verify' in text_lower):
            spam_score_boost += 0.4
        
        # 10. Investment/Crypto scams
        if ('investment' in text_lower or 'crypto' in text_lower or 'bitcoin' in text_lower or 'trading' in text_lower) and \
           ('return' in text_lower or 'profit' in text_lower or 'guaranteed' in text_lower or re.search(r'\d+%', text)):
            spam_score_boost += 0.4
        
        # 11. URLs with suspicious domains
        if re.search(r'http[s]?://(?!(?:www\.)?(?:google|facebook|instagram|twitter|linkedin|amazon|flipkart|official-bank-sites))', text_lower):
            spam_score_boost += 0.2
        
        # Aggressive patterns (only if not legitimate)
        aggressive_spam = False
        if not is_likely_legitimate:
            if (text.count('!') >= 3 or  # Multiple exclamation marks
                len(re.findall(r'[A-Z]{3,}', text)) >= 2 or  # Multiple CAPS words
                spam_score_boost >= 0.3 or  # High spam score from patterns
                ('win' in text_lower and ('claim' in text_lower or 'prize' in text_lower or 'free' in text_lower)) or
                ('click' in text_lower and ('link' in text_lower or 'here' in text_lower or 'below' in text_lower)) or
                ('congratulations' in text_lower and ('prize' in text_lower or 'winner' in text_lower or 'selected' in text_lower or 'claim' in text_lower or 'free' in text_lower))):
                aggressive_spam = True
        
        # Adjust weights if aggressive spam patterns detected
        if aggressive_spam or spam_score_boost >= 0.3:
            combined_score = (0.4 * model_prob) + (0.4 * spam_score) + (0.2 * spam_score_boost)
            # Apply spam boost and ensure minimum threshold
            combined_score = min(1.0, combined_score + spam_score_boost)
            # Boost score if model was too conservative
            if combined_score < 0.5 and spam_score_boost >= 0.3:
                combined_score = max(combined_score, 0.6)
        else:
            # Normal combination: 70% model, 30% rules for better balance
            combined_score = (0.7 * model_prob) + (0.3 * spam_score) + spam_score_boost
            combined_score = min(1.0, combined_score)
        
        confidence = round(combined_score * 100, 0)
        
        # Determine spam keywords for reason
        found_keywords = []
        if SPAM_INDICATORS:
            for category, indicators in SPAM_INDICATORS.items():
                for indicator in indicators:
                    if indicator in text.lower():
                        found_keywords.append(indicator)
        
        reason = ', '.join(found_keywords[:5]) if found_keywords else 'no strong spam keywords'
        
        label = 'SPAM' if combined_score > threshold else 'HAM'
        
        return {
            'label': label,
            'score': int(confidence),
            'reason': reason,
            'model_confidence': round(model_prob * 100, 2),
            'rule_score': round(spam_score * 100, 2)
        }
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return {'label': 'HAM', 'score': 0, 'reason': f'Error: {str(e)}'}

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        message = request.form.get('message', '')
        res = predict_from_text(message)
        ham = max(0, 100 - res['score'])
        return render_template('index.html', 
                             message=message,
                             prediction=res['label'],
                             spam_confidence=res['score'],
                             ham_confidence=ham,
                             reason=res['reason'],
                             ham=ham)
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data = request.get_json(force=True) or {}
    message = data.get('message', '')
    res = predict_from_text(message)
    # define ham = probability that it's HAM (0-100). Here ham = 100 - spam_score
    ham = max(0, 100 - res['score'])
    return jsonify({
        'label': res['label'],
        'score': res['score'],
        'reason': res['reason'],
        'ham': ham
    })

if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("🚀 Starting Spam Detector Flask App")
    print("=" * 50)
    
    # Load the ML model
    print("\n📦 Loading ML model...")
    if load_model():
        print("✨ Model ready! Using ML-based detection.")
    else:
        print("⚠️ Using fallback keyword-based detection.")
        print("   Run 'py train_model.py' to train the ML model.")
    
    print("\n" + "=" * 50)
    app.run(debug=True)