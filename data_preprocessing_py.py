"""
Data Preprocessing Module for Customer Feedback Analysis
Handles data generation, cleaning, and preprocessing
"""

import pandas as pd
import numpy as np
import re
import string
from datetime import datetime, timedelta
from faker import Faker
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('wordnet')
    nltk.download('averaged_perceptron_tagger')

class FeedbackDataGenerator:
    """Generate synthetic customer feedback data"""
    
    def __init__(self, seed=42):
        self.fake = Faker()
        Faker.seed(seed)
        np.random.seed(seed)
        
        # Feedback templates by sentiment
        self.positive_templates = [
            "Excellent service! {}",
            "I'm very satisfied with {}. Highly recommend!",
            "Great experience with {}. Will definitely return.",
            "Outstanding {}! The team was very helpful.",
            "Love the {} - exceeded my expectations!",
            "Fantastic {}! Everything was perfect.",
            "Really impressed with {}. Keep up the good work!",
            "The {} is amazing! Very happy with my purchase.",
            "Best {} I've ever experienced. Thank you!",
            "Absolutely wonderful {}. Will tell my friends!"
        ]
        
        self.negative_templates = [
            "Very disappointed with {}. Not what I expected.",
            "Poor {}. I want a refund.",
            "Terrible experience with {}. Would not recommend.",
            "The {} was awful. Very unsatisfied.",
            "Completely dissatisfied with {}. Waste of money.",
            "Horrible {}! This needs immediate improvement.",
            "The {} is unacceptable. Very poor quality.",
            "Worst {} ever. Will never use this again.",
            "Extremely frustrated with {}. Needs fixing urgently.",
            "Very bad {}. Customer service was no help."
        ]
        
        self.neutral_templates = [
            "The {} was okay, nothing special.",
            "Average {}. It does the job.",
            "The {} is fine, but could be better.",
            "Decent {} overall. Some room for improvement.",
            "The {} meets basic expectations.",
            "It's an acceptable {}. Not bad, not great.",
            "The {} is standard. Nothing to complain about.",
            "Mediocre {}. Expected more features.",
            "The {} is functional but basic.",
            "Fair {} for the price. Could improve."
        ]
        
        self.topics = [
            "product quality", "customer service", "delivery speed",
            "website usability", "pricing", "product variety",
            "return process", "packaging", "support response time",
            "mobile app", "checkout process", "product description accuracy"
        ]
        
        self.sources = ['email', 'chat', 'social_media', 'survey', 'phone']
        
    def generate_feedback(self, num_records=1000):
        """Generate synthetic feedback dataset"""
        
        data = []
        start_date = datetime.now() - timedelta(days=180)
        
        for i in range(num_records):
            # Random sentiment distribution (40% positive, 30% negative, 30% neutral)
            sentiment_choice = np.random.choice(
                ['positive', 'negative', 'neutral'],
                p=[0.40, 0.30, 0.30]
            )
            
            # Select template and topic
            if sentiment_choice == 'positive':
                template = np.random.choice(self.positive_templates)
                rating = np.random.randint(4, 6)
            elif sentiment_choice == 'negative':
                template = np.random.choice(self.negative_templates)
                rating = np.random.randint(1, 3)
            else:
                template = np.random.choice(self.neutral_templates)
                rating = 3
            
            topic = np.random.choice(self.topics)
            feedback_text = template.format(topic)
            
            # Add some noise and variations
            if np.random.random() < 0.3:
                feedback_text += f" {self.fake.sentence()}"
            
            # Generate record
            record = {
                'feedback_id': f'FB{i+1:05d}',
                'customer_id': f'CUST{np.random.randint(1, 500):04d}',
                'timestamp': start_date + timedelta(days=np.random.randint(0, 180)),
                'source': np.random.choice(self.sources),
                'feedback_text': feedback_text,
                'rating': rating,
                'sentiment': sentiment_choice,
                'category': topic
            }
            
            data.append(record)
        
        df = pd.DataFrame(data)
        
        # Add some missing values and duplicates (for cleaning demonstration)
        missing_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
        df.loc[missing_indices, 'rating'] = np.nan
        
        # Add duplicates
        duplicate_indices = np.random.choice(df.index, size=int(0.03 * len(df)), replace=False)
        df = pd.concat([df, df.loc[duplicate_indices]], ignore_index=True)
        
        # Add special characters to some feedback
        noisy_indices = np.random.choice(df.index, size=int(0.1 * len(df)), replace=False)
        for idx in noisy_indices:
            df.loc[idx, 'feedback_text'] += " !!!@@@ ###"
        
        return df


class TextPreprocessor:
    """Clean and preprocess text data"""
    
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
        # Keep some sentiment-bearing words
        self.stop_words -= {'not', 'no', 'never', 'very', 'too', 'most', 'but'}
    
    def clean_text(self, text):
        """Basic cleaning: lowercase, remove special chars"""
        if pd.isna(text):
            return ""
        
        text = str(text).lower()
        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        # Remove special characters but keep sentence structure
        text = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', text)
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize(self, text):
        """Tokenize text"""
        try:
            tokens = word_tokenize(text)
            return tokens
        except:
            return text.split()
    
    def remove_stopwords(self, tokens):
        """Remove stopwords from tokens"""
        return [token for token in tokens if token not in self.stop_words]
    
    def lemmatize(self, tokens):
        """Lemmatize tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def preprocess(self, text, return_string=True):
        """Complete preprocessing pipeline"""
        # Clean
        text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(text)
        
        # Remove short tokens
        tokens = [t for t in tokens if len(t) > 2]
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        tokens = self.lemmatize(tokens)
        
        if return_string:
            return ' '.join(tokens)
        return tokens


def preprocess_dataset(df):
    """Complete dataset preprocessing pipeline"""
    
    print("Starting data preprocessing...")
    print(f"Initial dataset shape: {df.shape}")
    
    # 1. Remove duplicates
    print("\n1. Removing duplicates...")
    initial_count = len(df)
    df = df.drop_duplicates(subset=['feedback_text'], keep='first')
    print(f"   Removed {initial_count - len(df)} duplicates")
    
    # 2. Handle missing values
    print("\n2. Handling missing values...")
    print(f"   Missing values per column:\n{df.isnull().sum()}")
    
    # Fill missing ratings with median
    df['rating'] = df['rating'].fillna(df['rating'].median())
    
    # Remove rows with missing feedback text
    df = df.dropna(subset=['feedback_text'])
    
    # 3. Clean and preprocess text
    print("\n3. Cleaning and preprocessing text...")
    preprocessor = TextPreprocessor()
    
    # Keep original text
    df['original_text'] = df['feedback_text']
    
    # Create cleaned version
    df['cleaned_text'] = df['feedback_text'].apply(preprocessor.clean_text)
    
    # Create preprocessed version
    df['preprocessed_text'] = df['cleaned_text'].apply(
        lambda x: preprocessor.preprocess(x, return_string=True)
    )
    
    # 4. Add text length features
    df['text_length'] = df['original_text'].str.len()
    df['word_count'] = df['original_text'].str.split().str.len()
    
    # 5. Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    df['month'] = df['timestamp'].dt.to_period('M')
    
    # 6. Sort by timestamp
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    print(f"\nFinal dataset shape: {df.shape}")
    print("\nPreprocessing complete!")
    
    return df


def main():
    """Main execution function"""
    
    print("="*60)
    print("CUSTOMER FEEDBACK DATA GENERATION & PREPROCESSING")
    print("="*60)
    
    # Generate data
    print("\nGenerating synthetic feedback data...")
    generator = FeedbackDataGenerator(seed=42)
    df = generator.generate_feedback(num_records=1200)
    
    # Save raw data
    df.to_csv('data/raw/customer_feedback_raw.csv', index=False)
    print(f"✓ Raw data saved: {len(df)} records")
    
    # Preprocess data
    df_clean = preprocess_dataset(df)
    
    # Save processed data
    df_clean.to_csv('data/processed/customer_feedback_clean.csv', index=False)
    print(f"\n✓ Cleaned data saved: {len(df_clean)} records")
    
    # Display sample
    print("\n" + "="*60)
    print("SAMPLE PROCESSED DATA")
    print("="*60)
    print(df_clean[['feedback_id', 'sentiment', 'rating', 'preprocessed_text']].head(10))
    
    # Summary statistics
    print("\n" + "="*60)
    print("DATA SUMMARY")
    print("="*60)
    print(f"\nSentiment Distribution:")
    print(df_clean['sentiment'].value_counts())
    print(f"\nSource Distribution:")
    print(df_clean['source'].value_counts())
    print(f"\nRating Distribution:")
    print(df_clean['rating'].value_counts().sort_index())
    
    return df_clean


if __name__ == "__main__":
    # Create directories
    import os
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    df = main()
