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
        # FIX: Added on_bad_lines='skip' to handle CSV errors
        df = pd.read_csv('model_training/data/notifications.csv', on_bad_lines='skip')
    except FileNotFoundError:
        print("Error: 'model_training/data/notifications.csv' not found.")
        print("Please create the file with 'text' and 'category' columns.")
        return
    
    # 2. Preprocess data
    # FIX: Filter out any accidental header rows pasted into the data
    df = df[df['category'] != 'category']
    
    X = df['text'].apply(preprocess_text)
    y = df['category']
    
    # Handle case where a category might be filtered out
    if y.empty or len(y.unique()) < 2:
        print("Error: Not enough valid data or categories to train.")
        print("Please check your 'notifications.csv' file.")
        return
        
    class_labels = sorted(list(y.unique()))
    
    print(f"Loaded {len(df)} valid samples.")
    print(f"Classes found: {class_labels}")

    # 3. Split data
    # FIX: Added stratify=y to handle potential class imbalance in small dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Check if test set has all classes
    if len(set(y_test)) < len(class_labels):
        print("Warning: Test split does not contain all classes. Retrying split...")
        # Try splitting again without stratification if it fails
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # If it still fails, we must proceed with a warning
        if len(set(y_test)) < len(class_labels):
            print("Warning: Could not create a test split with all classes. Report may be incomplete.")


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
    
    # Ensure all labels are present for the report
    report_labels = sorted(list(set(y_test) | set(y_pred)))
    
    report = classification_report(y_test, y_pred, labels=report_labels, output_dict=True, zero_division=0)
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
    print(classification_report(y_test, y_pred, labels=report_labels, zero_division=0))

if __name__ == "__main__":
    train_and_save_model()