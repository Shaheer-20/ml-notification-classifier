import pandas as pd
import re
import string
import joblib
import json
import os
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

def train_and_save_model(corrected_data=None):
    """
    Trains the ML model and saves the vectorizer, model, and stats to disk.
    Args:
        corrected_data: Optional list of dictionaries with 'text' and 'category' keys
                        from user corrections in the database.
    Returns a dictionary with 'success' (bool) and 'message' (str).
    """
    print("Starting model training process...")
    
    # 1. Load Data
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Get the project root directory (parent of model_training)
    project_root = os.path.dirname(script_dir)
    # Construct paths relative to project root
    csv_path = os.path.join(script_dir, 'data', 'notifications.csv')
    vectorizer_path = os.path.join(project_root, 'tfidf_vectorizer.pkl')
    model_path = os.path.join(project_root, 'notification_model.pkl')
    stats_path = os.path.join(project_root, 'model_stats.json')
    
    try:
        # FIX: Added on_bad_lines='skip' to handle CSV errors
        df = pd.read_csv(csv_path, on_bad_lines='skip')
    except FileNotFoundError:
        error_msg = f"Error: Training data file not found at '{csv_path}'. Please create the file with 'text' and 'category' columns."
        print(error_msg)
        return {'success': False, 'message': error_msg}
    
    # 2. Preprocess data
    # FIX: Filter out any accidental header rows pasted into the data
    df = df[df['category'] != 'category']
    
    # 3. Add corrected data from database if provided
    if corrected_data and len(corrected_data) > 0:
        corrected_df = pd.DataFrame(corrected_data)
        print(f"Adding {len(corrected_df)} corrected examples to training data...")
        df = pd.concat([df, corrected_df], ignore_index=True)
    
    X = df['text'].apply(preprocess_text)
    y = df['category']
    
    # Handle case where a category might be filtered out
    if y.empty or len(y.unique()) < 2:
        error_msg = "Error: Not enough valid data or categories to train. Please check your 'notifications.csv' file."
        print(error_msg)
        return {'success': False, 'message': error_msg}
        
    class_labels = sorted(list(y.unique()))
    
    print(f"Loaded {len(df)} valid samples.")
    print(f"Classes found: {class_labels}")

    # 3. Split data
    # FIX: Added stratify=y to handle potential class imbalance in small dataset
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    except ValueError:
        # If stratification fails, try without it
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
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
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Vectorizer saved to '{vectorizer_path}'")

    # 5. Train Model
    print("Training model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    
    # Save the model
    joblib.dump(model, model_path)
    print(f"Model saved to '{model_path}'")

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
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=4)
    print(f"Model stats saved to '{stats_path}'")
    
    accuracy = report.get('accuracy', 0)
    success_msg = f"Training completed successfully! Model accuracy: {accuracy:.2%}. Loaded {len(df)} samples with {len(class_labels)} categories: {', '.join(class_labels)}"
    print("\n--- Training Complete ---")
    print(classification_report(y_test, y_pred, labels=report_labels, zero_division=0))
    
    return {'success': True, 'message': success_msg, 'accuracy': accuracy, 'samples': len(df), 'categories': class_labels}

if __name__ == "__main__":
    train_and_save_model()