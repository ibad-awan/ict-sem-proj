#!/usr/bin/env python3
"""
IMDB Movie Review Sentiment Analysis
A Complete Guide to Natural Language Processing and Machine Learning

This script demonstrates how to build a sentiment analysis model that can automatically 
determine if a movie review is positive or negative. This is a classic example of 
Natural Language Processing (NLP) combined with Machine Learning.

Author: Generated from Jupyter Notebook
Date: October 2025
"""

import subprocess
import sys
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import spacy
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def install_package(package):
    """Install a package using pip if not already installed"""
    try:
        __import__(package.replace("-", "_"))
    except ImportError:
        print(f"Installing {package}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])

def setup_environment():
    """Step 1: Install and Setup Required Libraries"""
    print("="*60)
    print("STEP 1: SETTING UP ENVIRONMENT")
    print("="*60)
    
    # Install required packages
    packages = ["pandas", "nltk", "spacy", "scikit-learn", "matplotlib", "seaborn"]
    for package in packages:
        install_package(package)

    # Download required NLTK data
    import nltk
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)

    # Download spaCy English model
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        spacy.cli.download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")

    print("✓ Setup complete! All libraries installed and ready.")
    return nlp

def import_libraries():
    """Step 2: Import Libraries"""
    print("\n" + "="*60)
    print("STEP 2: IMPORTING LIBRARIES")
    print("="*60)
    
    # Load spaCy model for text processing
    try:
        nlp = spacy.load("en_core_web_sm")
    except OSError:
        spacy.cli.download("en_core_web_sm")
        nlp = spacy.load("en_core_web_sm")

    # Get English stopwords (common words like 'the', 'and', 'is')
    stop_words = set(stopwords.words('english'))

    print("✓ Libraries imported successfully!")
    return nlp, stop_words

def load_dataset():
    """Step 3: Load the IMDB Dataset"""
    print("\n" + "="*60)
    print("STEP 3: LOADING IMDB DATASET")
    print("="*60)
    
    # Load the IMDB dataset
    try:
        df = pd.read_csv('IMDB Dataset.csv')
        print(f"✓ Dataset loaded: {len(df)} reviews")
        print(f"✓ Columns: {list(df.columns)}")
    except FileNotFoundError:
        print("❌ Error: IMDB Dataset.csv not found!")
        print("Please download from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
        sys.exit(1)

    # Check sentiment distribution
    sentiment_counts = df['sentiment'].value_counts()
    print(f"✓ Sentiment distribution: {sentiment_counts.to_dict()}")

    # Display first few rows
    print("\nFirst few rows of the dataset:")
    print(df.head())
    
    return df

def prepare_sample_dataset(df):
    """Step 4: Prepare Sample Dataset"""
    print("\n" + "="*60)
    print("STEP 4: PREPARING SAMPLE DATASET")
    print("="*60)
    
    pd.set_option('display.max_colwidth', None)

    # Create a balanced sample for faster processing
    sample_size = 500

    # Get equal numbers of positive and negative reviews
    positive_reviews = df[df['sentiment'] == 'positive'].sample(n=sample_size//2, random_state=42)
    negative_reviews = df[df['sentiment'] == 'negative'].sample(n=sample_size//2, random_state=42)

    # Combine and shuffle the samples
    df_sample = pd.concat([positive_reviews, negative_reviews]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"✓ Sample dataset created: {len(df_sample)} reviews")
    print(f"✓ Distribution: {df_sample['sentiment'].value_counts().to_dict()}")

    # Display sample reviews
    print("\nSample reviews:")
    print(df_sample.head(3))
    
    return df_sample

def demonstrate_preprocessing(stop_words):
    """Step 5: Understanding Text Preprocessing"""
    print("\n" + "="*60)
    print("STEP 5: UNDERSTANDING TEXT PREPROCESSING")
    print("="*60)
    
    # Example of stopword removal
    example = "The movie was really amazing and I loved it!"
    words = example.lower().split()
    meaningful_words = [word for word in words if word not in stop_words]

    print(f"Original: {example}")
    print(f"Without stopwords: {' '.join(meaningful_words)}")
    print(f"Removed {len(words) - len(meaningful_words)} common words")

def create_preprocessing_function(nlp, stop_words):
    """Step 6: Create Text Preprocessing Function"""
    print("\n" + "="*60)
    print("STEP 6: CREATING TEXT PREPROCESSING FUNCTION")
    print("="*60)
    
    def preprocess_text(text):
        """
        Clean and preprocess text for machine learning:
        - Remove HTML tags and convert to lowercase
        - Keep only letters and spaces
        - Remove stopwords
        - Lemmatize words (convert to root form)
        """
        # Clean HTML and convert to lowercase
        text = re.sub(r'<.*?>', '', text).lower()
        
        # Keep only letters and spaces
        text = re.sub(r'[^a-z\s]', '', text)
        
        # Tokenize and remove stopwords
        tokens = word_tokenize(text)
        tokens = [word for word in tokens if word not in stop_words]
        
        # Lemmatize using spaCy
        text = ' '.join(tokens)
        doc = nlp(text)
        lemmatized_tokens = [token.lemma_ for token in doc]
        
        return ' '.join(lemmatized_tokens)

    # Test the function
    test_text = "This movie was ABSOLUTELY fantastic!!! <br> I loved it!"
    cleaned = preprocess_text(test_text)

    print("Example:")
    print(f"Original: {test_text}")
    print(f"Cleaned:  {cleaned}")
    
    return preprocess_text

def apply_preprocessing(df, preprocess_text):
    """Step 7: Apply Preprocessing to All Reviews"""
    print("\n" + "="*60)
    print("STEP 7: APPLYING PREPROCESSING TO ALL REVIEWS")
    print("="*60)
    
    # Apply preprocessing to all reviews
    df_processed = df.copy()
    df_processed['cleaned_review'] = df_processed['review'].apply(preprocess_text)

    print("✓ Preprocessing complete!")

    # Show before/after examples
    print("\nBefore vs After Preprocessing:")
    print("=" * 80)
    for i in range(2):
        print(f"\nReview {i+1}:")
        print(f"Original:  {df_processed.iloc[i]['review'][:100]}...")
        print(f"Cleaned:   {df_processed.iloc[i]['cleaned_review']}")
        print(f"Sentiment: {df_processed.iloc[i]['sentiment']}")
        print("-" * 80)

    # Show text length statistics
    original_avg = df_processed['review'].str.len().mean()
    cleaned_avg = df_processed['cleaned_review'].str.len().mean()
    reduction = ((original_avg - cleaned_avg) / original_avg) * 100

    print(f"\nText Statistics:")
    print(f"• Average original length: {original_avg:.0f} characters")
    print(f"• Average cleaned length: {cleaned_avg:.0f} characters")
    print(f"• Size reduction: {reduction:.1f}%")
    
    return df_processed

def prepare_ml_data(df):
    """Step 8: Prepare Data for Machine Learning"""
    print("\n" + "="*60)
    print("STEP 8: PREPARING DATA FOR MACHINE LEARNING")
    print("="*60)
    
    # Convert sentiment labels to numbers: positive=1, negative=0
    df['sentiment_numeric'] = df['sentiment'].map({'positive': 1, 'negative': 0})

    # Define features (X) and target (y)
    X = df['cleaned_review']  # Input: cleaned text
    y = df['sentiment_numeric']  # Output: sentiment (0 or 1)

    # Split data into training (80%) and testing (20%) sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,      # 20% for testing
        random_state=42,    # For reproducible results
        stratify=y          # Maintain sentiment distribution
    )

    print(f"✓ Data split completed:")
    print(f"  • Training: {len(X_train)} reviews ({len(X_train)/len(X)*100:.0f}%)")
    print(f"  • Testing: {len(X_test)} reviews ({len(X_test)/len(X)*100:.0f}%)")

    # Verify balanced distribution
    train_dist = pd.Series(y_train).value_counts().sort_index()
    test_dist = pd.Series(y_test).value_counts().sort_index()
    print(f"  • Training distribution: Negative={train_dist[0]}, Positive={train_dist[1]}")
    print(f"  • Testing distribution: Negative={test_dist[0]}, Positive={test_dist[1]}")
    
    return X_train, X_test, y_train, y_test

def convert_to_tfidf(X_train, X_test):
    """Step 9: Convert Text to Numbers (TF-IDF)"""
    print("\n" + "="*60)
    print("STEP 9: CONVERTING TEXT TO NUMBERS (TF-IDF)")
    print("="*60)
    
    # Initialize TF-IDF vectorizer
    tfidf = TfidfVectorizer(
        max_features=1000,    # Use top 1000 most important words
        lowercase=True,       # Convert to lowercase
        stop_words='english'  # Remove English stopwords
    )

    # Convert training data to TF-IDF features
    # IMPORTANT: Only fit on training data to prevent data leakage
    X_train_tfidf = tfidf.fit_transform(X_train)

    # Transform test data using the same vocabulary
    X_test_tfidf = tfidf.transform(X_test)

    print(f"✓ TF-IDF conversion completed:")
    print(f"  • Training matrix: {X_train_tfidf.shape[0]} reviews × {X_train_tfidf.shape[1]} features")
    print(f"  • Testing matrix: {X_test_tfidf.shape[0]} reviews × {X_test_tfidf.shape[1]} features")

    # Show example vocabulary
    feature_names = tfidf.get_feature_names_out()
    print(f"  • Sample words: {list(feature_names[:10])}")
    
    return X_train_tfidf, X_test_tfidf, tfidf

def train_model(X_train_tfidf, y_train):
    """Step 10: Train the Machine Learning Model"""
    print("\n" + "="*60)
    print("STEP 10: TRAINING THE MACHINE LEARNING MODEL")
    print("="*60)
    
    # Initialize and train the model
    model = LogisticRegression(
        solver='liblinear',   # Good for small datasets
        random_state=42       # For reproducible results
    )

    # Train the model on TF-IDF features
    model.fit(X_train_tfidf, y_train)

    print(f"✓ Model training complete!")
    print(f"  • Algorithm: Logistic Regression")
    print(f"  • Features analyzed: {X_train_tfidf.shape[1]} words")
    print(f"  • Training examples: {len(y_train)} reviews")
    
    return model

def create_prediction_function(preprocess_text, tfidf, model):
    """Step 11: Create Prediction Function"""
    print("\n" + "="*60)
    print("STEP 11: CREATING PREDICTION FUNCTION")
    print("="*60)
    
    def predict_sentiment(text):
        """
        Predict sentiment of a movie review.
        Returns sentiment ('Positive'/'Negative') and confidence score.
        """
        # Clean the text using our preprocessing function
        cleaned_text = preprocess_text(text)
        
        # Convert to TF-IDF using the same vectorizer
        vectorized_text = tfidf.transform([cleaned_text])
        
        # Make prediction
        prediction = model.predict(vectorized_text)
        probabilities = model.predict_proba(vectorized_text)[0]
        
        # Get results
        sentiment = 'Positive' if prediction[0] == 1 else 'Negative'
        confidence = max(probabilities)
        
        return sentiment, confidence

    # Test with example reviews
    test_reviews = [
        "This movie was absolutely fantastic! The acting was superb.",
        "I was so bored throughout the entire film. Complete waste of time.",
        "Amazing cinematography and brilliant performances. Highly recommended!",
        "Worst movie ever. Terrible acting and boring plot."
    ]

    print("Testing our sentiment analyzer:")
    print("=" * 60)
    for i, review in enumerate(test_reviews, 1):
        sentiment, confidence = predict_sentiment(review)
        print(f"\nTest {i}: {sentiment} ({confidence*100:.1f}% confident)")
        print(f"Review: '{review}'")
    
    return predict_sentiment

def evaluate_model(model, X_test_tfidf, y_test):
    """Step 12: Evaluate Model Performance"""
    print("\n" + "="*60)
    print("STEP 12: EVALUATING MODEL PERFORMANCE")
    print("="*60)
    
    # Make predictions on test set
    y_pred = model.predict(X_test_tfidf)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Model Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")

    # Show detailed performance metrics
    print(f"\n📊 Detailed Performance Report:")
    print("=" * 40)
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))

    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Display confusion matrix nicely
    print(f"\n🎯 Confusion Matrix:")
    print("                 Predicted")
    print("                Neg    Pos")
    print(f"Actual   Neg   {tn:3d}    {fp:3d}")
    print(f"         Pos   {fn:3d}    {tp:3d}")

    print(f"\n📈 Results Breakdown:")
    print(f"• True Negatives (Correct): {tn} reviews")
    print(f"• True Positives (Correct): {tp} reviews") 
    print(f"• False Positives (Wrong): {fp} reviews")
    print(f"• False Negatives (Wrong): {fn} reviews")
    print(f"• Total Correct: {tn + tp}/{len(y_test)} = {accuracy*100:.1f}%")

    # Show sample predictions
    print(f"\n🔍 Sample Predictions:")
    print("-" * 50)
    for i in range(8):
        actual = "Positive" if y_test.iloc[i] == 1 else "Negative"
        predicted = "Positive" if y_pred[i] == 1 else "Negative"
        status = "✅" if y_test.iloc[i] == y_pred[i] else "❌"
        print(f"{status} Actual: {actual:8} | Predicted: {predicted:8}")

    print(f"\n🎉 Evaluation Complete! Final Accuracy: {accuracy*100:.1f}%")
    
    return accuracy

def main():
    """Main function to run the complete sentiment analysis pipeline"""
    print("🎬 IMDB MOVIE REVIEW SENTIMENT ANALYSIS")
    print("A Complete Guide to Natural Language Processing and Machine Learning")
    print("="*80)
    
    # Step 1: Setup Environment
    nlp = setup_environment()
    
    # Step 2: Import Libraries
    nlp, stop_words = import_libraries()
    
    # Step 3: Load Dataset
    df = load_dataset()
    
    # Step 4: Prepare Sample Dataset
    df_sample = prepare_sample_dataset(df)
    
    # Step 5: Demonstrate Preprocessing
    demonstrate_preprocessing(stop_words)
    
    # Step 6: Create Preprocessing Function
    preprocess_text = create_preprocessing_function(nlp, stop_words)
    
    # Step 7: Apply Preprocessing
    df_processed = apply_preprocessing(df_sample, preprocess_text)
    
    # Step 8: Prepare ML Data
    X_train, X_test, y_train, y_test = prepare_ml_data(df_processed)
    
    # Step 9: Convert to TF-IDF
    X_train_tfidf, X_test_tfidf, tfidf = convert_to_tfidf(X_train, X_test)
    
    # Step 10: Train Model
    model = train_model(X_train_tfidf, y_train)
    
    # Step 11: Create Prediction Function
    predict_sentiment = create_prediction_function(preprocess_text, tfidf, model)
    
    # Step 12: Evaluate Model
    accuracy = evaluate_model(model, X_test_tfidf, y_test)
    
    print("\n" + "="*80)
    print("🎉 PROJECT COMPLETE: IMDB SENTIMENT ANALYSIS")
    print("="*80)
    print(f"✅ Successfully created sentiment analysis system with {accuracy*100:.1f}% accuracy!")
    print("✅ The model can now classify any movie review as positive or negative!")
    print("="*80)
    
    return model, tfidf, preprocess_text, predict_sentiment

if __name__ == "__main__":
    model, tfidf, preprocess_text, predict_sentiment = main()
    
    # Interactive mode - allow user to test with custom reviews
    print("\n🔮 INTERACTIVE MODE: Test with your own reviews!")
    print("Type 'quit' to exit")
    print("-" * 50)
    
    while True:
        user_review = input("\nEnter a movie review: ").strip()
        if user_review.lower() == 'quit':
            print("👋 Thanks for using the sentiment analyzer!")
            break
        if user_review:
            sentiment, confidence = predict_sentiment(user_review)
            print(f"🎭 Sentiment: {sentiment} (Confidence: {confidence*100:.1f}%)")
