import pandas as pd
import re
import string
import joblib
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

def preprocess_text(text):
    """
    A simple text cleaning function.
    This MUST be identical to the one used in app.py
    """
    text = str(text).lower()  # Ensure text is string and lowercase
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)  # Remove punctuation
    text = re.sub(r'\d+', '', text)  # Remove numbers
    text = text.strip()  # Remove whitespace
    return text

def train_and_save_model():
    """
    Trains the ML model and saves the vectorizer, model, and stats to disk.
    """
    print("Starting model training process...")
    
    # 1. Load Data
    try:
        df = pd.read_csv('model_training/data/notifications.csv')
    except FileNotFoundError:
        print("Error: 'model_training/data/notifications.csv' not found.")
        print("Please create the file with 'text' and 'category' columns.")
        return

    # 2. Preprocess data
    X = df['text'].apply(preprocess_text)
    y = df['category']
    class_labels = sorted(list(y.unique()))
    
    print(f"Loaded {len(df)} samples.")
    print(f"Classes found: {class_labels}")

    # 3. Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 4. Train Vectorizer
    print("Training vectorizer...")
    vectorizer = TfidfVectorizer()
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Save the vectorizer
    joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
    print("Vectorizer saved to 'tfidf_vectorizer.pkl'")

    # 5. Train Model
    print("Training model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # Save the model
    joblib.dump(model, 'notification_model.pkl')
    print("Model saved to 'notification_model.pkl'")

    # 6. Evaluate and Save Stats
    print("Evaluating model...")
    y_pred = model.predict(X_test_vec)
    
    report = classification_report(y_test, y_pred, labels=class_labels, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred, labels=class_labels).tolist()
    
    stats = {
        'classification_report': report,
        'confusion_matrix': matrix,
        'labels': class_labels
    }
    
    # Save stats to a JSON file
    with open('model_stats.json', 'w') as f:
        json.dump(stats, f, indent=4)
    print("Model stats saved to 'model_stats.json'")
    
    print("\n--- Training Complete ---")
    print(classification_report(y_test, y_pred, labels=class_labels))

if __name__ == "__main__":
    train_and_save_model()