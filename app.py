import re
import string
import json
import joblib
from datetime import datetime
from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# --- 1. APP & DATABASE SETUP ---

app = Flask(__name__)
# Setup the database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///notifications.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- 2. GLOBAL VARIABLES (to hold loaded model) ---
vectorizer = None
model = None
model_stats = {}
class_labels = ['Important', 'Promotional', 'Urgent'] # Default

# --- 3. DATABASE MODEL ---

class Notification(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    raw_text = db.Column(db.String(500), nullable=False)
    predicted_category = db.Column(db.String(50), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<Notification {self.id}: {self.predicted_category}>'

# --- 4. PREDICTION & HELPER FUNCTIONS ---

def preprocess_text(text):
    """
    A simple text cleaning function.
    This MUST be identical to the one used in train_model.py
    """
    text = text.lower()  # Lowercase
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)  # Remove punctuation
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = text.strip()  # Remove whitespace
    return text

def load_model():
    """Load the trained model, vectorizer, and stats from disk."""
    global vectorizer, model, model_stats, class_labels
    
    try:
        # Load the vectorizer
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        print("Vectorizer loaded successfully.")
        
        # Load the model
        model = joblib.load('notification_model.pkl')
        print("Model loaded successfully.")
        
        # Load the stats
        with open('model_stats.json', 'r') as f:
            model_stats = json.load(f)
            class_labels = model_stats.get('labels', class_labels)
        print("Model stats loaded successfully.")
        
    except FileNotFoundError:
        print("Error: Model files not found.")
        print("Please run 'python model_training/train_model.py' first.")
    except Exception as e:
        print(f"Error loading model: {e}")

# --- 5. FLASK ROUTES ---

@app.route('/')
def dashboard():
    """Renders the main dashboard page."""
    notifications = Notification.query.order_by(Notification.timestamp.desc()).all()

    # Calculate data for the chart
    category_counts = {label: 0 for label in class_labels}
    for notif in notifications:
        if notif.predicted_category in category_counts:
            category_counts[notif.predicted_category] += 1
        
    chart_labels = list(category_counts.keys())
    chart_data = list(category_counts.values())

    return render_template('dashboard_premium.html', 
                           notifications=notifications, 
                           labels=chart_labels, 
                           data=chart_data)

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint to classify new text."""
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    if not model or not vectorizer:
        return jsonify({'error': 'Model not loaded'}), 500

    text = data['text']
    
    # 1. Preprocess the text
    cleaned_text = preprocess_text(text)
    
    # 2. Vectorize the text
    vectorized_text = vectorizer.transform([cleaned_text])
    
    # 3. Predict using the model
    prediction = model.predict(vectorized_text)[0]
    
    # 4. Save to database
    new_notification = Notification(
        raw_text=text,
        predicted_category=prediction
    )
    db.session.add(new_notification)
    db.session.commit()
    
    return jsonify({'category': prediction})

@app.route('/stats')
def stats_page():
    """Renders the model performance page."""
    return render_template('stats.html', 
                           report=model_stats.get('classification_report', {}),
                           matrix=model_stats.get('confusion_matrix', []),
                           labels=model_stats.get('labels', []),
                           zip=zip) # <-- This is the fix

# --- 6. INITIALIZATION ---
with app.app_context():
    db.create_all()
    load_model()

if __name__ == '__main__':
    app.run(debug=True)

