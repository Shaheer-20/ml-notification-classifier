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
import sys
import os

# Add model_training directory to path to import train_model
sys.path.append(os.path.join(os.path.dirname(__file__), 'model_training'))
from train_model import train_and_save_model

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
    corrected_category = db.Column(db.String(50), nullable=True)  # User's correction
    is_corrected = db.Column(db.Boolean, default=False)  # Whether user corrected this
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<Notification {self.id}: {self.predicted_category}>'
    
    @property
    def display_category(self):
        """Returns the corrected category if available, otherwise the predicted one."""
        return self.corrected_category if self.is_corrected else self.predicted_category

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
                           data=chart_data,
                           class_labels=class_labels)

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

@app.route('/train', methods=['POST'])
def train_model():
    """API endpoint to train the model manually, including corrected examples."""
    try:
        # Get all corrected notifications from database
        corrected_notifications = Notification.query.filter_by(is_corrected=True).all()
        corrected_data = []
        
        if corrected_notifications:
            corrected_data = [
                {
                    'text': notif.raw_text,
                    'category': notif.corrected_category
                }
                for notif in corrected_notifications
            ]
            print(f"Including {len(corrected_data)} corrected examples in training...")
        
        # Call the training function with corrected data
        result = train_and_save_model(corrected_data=corrected_data if corrected_data else None)
        
        if result['success']:
            # Reload the model after successful training
            load_model()
            corrected_count = len(corrected_data) if corrected_data else 0
            message = result['message']
            if corrected_count > 0:
                message += f" (Including {corrected_count} manual corrections)"
            
            return jsonify({
                'success': True,
                'message': message,
                'accuracy': result.get('accuracy', 0),
                'samples': result.get('samples', 0),
                'categories': result.get('categories', []),
                'corrected_count': corrected_count
            })
        else:
            return jsonify({
                'success': False,
                'message': result['message']
            }), 400
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Training failed: {str(e)}'
        }), 500

@app.route('/correct', methods=['POST'])
def correct_prediction():
    """API endpoint to correct a prediction."""
    data = request.get_json()
    if not data or 'id' not in data or 'correct_category' not in data:
        return jsonify({'error': 'Missing required fields: id and correct_category'}), 400

    notification = Notification.query.get(data['id'])
    if not notification:
        return jsonify({'error': 'Notification not found'}), 404

    notification.corrected_category = data['correct_category']
    notification.is_corrected = True
    db.session.commit()

    return jsonify({
        'success': True,
        'message': 'Prediction corrected successfully',
        'id': notification.id,
        'corrected_category': notification.corrected_category
    })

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

