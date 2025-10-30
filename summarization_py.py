"""
Text Summarization Module
Implements both extractive and abstractive summarization for customer feedback
"""

import pandas as pd
import numpy as np
from transformers import pipeline, T5Tokenizer, T5ForConditionalGeneration
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import torch
from collections import Counter
import warnings
warnings.filterwarnings('ignore')


class ExtractiveSummarizer:
    """Extractive summarization using TF-IDF and TextRank"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    
    def _split_sentences(self, text):
        """Split text into sentences"""
        import re
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
        return sentences
    
    def textrank_summarize(self, text, num_sentences=3):
        """TextRank algorithm for extractive summarization"""
        
        sentences = self._split_sentences(text)
        
        if len(sentences) <= num_sentences:
            return ' '.join(sentences)
        
        # Create TF-IDF matrix
        try:
            tfidf_matrix = self.vectorizer.fit_transform(sentences)
            
            # Calculate cosine similarity
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            # Create graph
            nx_graph = nx.from_numpy_array(similarity_matrix)
            
            # Calculate PageRank scores
            scores = nx.pagerank(nx_graph)
            
            # Rank sentences
            ranked_sentences = sorted(
                ((scores[i], s) for i, s in enumerate(sentences)),
                reverse=True
            )
            
            # Get top sentences in original order
            top_indices = sorted([sentences.index(s) for score, s in ranked_sentences[:num_sentences]])
            summary_sentences = [sentences[i] for i in top_indices]
            
            return '. '.join(summary_sentences) + '.'
        
        except:
            # Fallback to first n sentences
            return '. '.join(sentences[:num_sentences]) + '.'
    
    def summarize_multiple(self, texts, summary_type='short'):
        """Summarize multiple feedback texts"""
        
        num_sentences = 2 if summary_type == 'short' else 4
        summaries = []
        
        for text in texts:
            if len(text) < 100:
                summaries.append(text)
            else:
                summary = self.textrank_summarize(text, num_sentences)
                summaries.append(summary)
        
        return summaries
    
    def aggregate_feedback(self, texts, sentiment=None, top_n=5):
        """Aggregate multiple feedbacks into key points"""
        
        # Combine all texts
        combined = ' '.join(texts)
        sentences = self._split_sentences(combined)
        
        if len(sentences) <= top_n:
            return sentences
        
        # Use TF-IDF to find most important sentences
        tfidf_matrix = self.vectorizer.fit_transform(sentences)
        sentence_scores = tfidf_matrix.sum(axis=1).A1
        
        # Get top sentences
        top_indices = sentence_scores.argsort()[-top_n:][::-1]
        top_sentences = [sentences[i] for i in sorted(top_indices)]
        
        return top_sentences


class AbstractiveSummarizer:
    """Abstractive summarization using T5/BART"""
    
    def __init__(self, model_name='t5-small'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading {model_name} model on {self.device}...")
        
        self.tokenizer = T5Tokenizer.from_pretrained(model_name, legacy=False)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)
        
        print("✓ Model loaded successfully!")
    
    def summarize(self, text, max_length=100, min_length=30):
        """Generate abstractive summary"""
        
        # Prepare input
        input_text = f"summarize: {text}"
        input_ids = self.tokenizer.encode(
            input_text,
            return_tensors='pt',
            max_length=512,
            truncation=True
        ).to(self.device)
        
        # Generate summary
        summary_ids = self.model.generate(
            input_ids,
            max_length=max_length,
            min_length=min_length,
            length_penalty=2.0,
            num_beams=4,
            early_stopping=True
        )
        
        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary
    
    def summarize_batch(self, texts, max_length=100, min_length=30):
        """Summarize multiple texts"""
        summaries = []
        
        for text in texts:
            if len(text.split()) < 20:
                summaries.append(text)
            else:
                summary = self.summarize(text, max_length, min_length)
                summaries.append(summary)
        
        return summaries


class FeedbackSummarizer:
    """Complete feedback summarization system"""
    
    def __init__(self, use_abstractive=True):
        self.extractive = ExtractiveSummarizer()
        
        if use_abstractive:
            try:
                self.abstractive = AbstractiveSummarizer()
                self.use_abstractive = True
            except Exception as e:
                print(f"Could not load abstractive model: {e}")
                print("Using extractive summarization only.")
                self.use_abstractive = False
        else:
            self.use_abstractive = False
    
    def summarize_feedback(self, feedback_text, method='extractive', length='short'):
        """Summarize a single feedback"""
        
        if method == 'extractive':
            num_sentences = 2 if length == 'short' else 4
            return self.extractive.textrank_summarize(feedback_text, num_sentences)
        
        elif method == 'abstractive' and self.use_abstractive:
            max_len = 60 if length == 'short' else 120
            min_len = 20 if length == 'short' else 40
            return self.abstractive.summarize(feedback_text, max_len, min_len)
        
        else:
            return self.extractive.textrank_summarize(feedback_text, 3)
    
    def create_sentiment_summary(self, df, sentiment_type):
        """Create summary for specific sentiment"""
        
        sentiment_df = df[df['sentiment'] == sentiment_type]
        
        if len(sentiment_df) == 0:
            return f"No {sentiment_type} feedback found."
        
        texts = sentiment_df['original_text'].tolist()
        
        # Get key points
        key_points = self.extractive.aggregate_feedback(texts, sentiment_type, top_n=5)
        
        # Count common themes
        all_text = ' '.join(texts).lower()
        
        themes = {
            'service': all_text.count('service'),
            'quality': all_text.count('quality'),
            'delivery': all_text.count('deliver'),
            'price': all_text.count('price') + all_text.count('pricing'),
            'support': all_text.count('support'),
            'product': all_text.count('product'),
        }
        
        top_themes = sorted(themes.items(), key=lambda x: x[1], reverse=True)[:3]
        
        summary = {
            'sentiment': sentiment_type,
            'count': len(sentiment_df),
            'percentage': len(sentiment_df) / len(df) * 100,
            'key_points': key_points,
            'top_themes': [theme for theme, count in top_themes if count > 0],
            'avg_rating': sentiment_df['rating'].mean() if 'rating' in sentiment_df.columns else None
        }
        
        return summary
    
    def generate_executive_summary(self, df):
        """Generate executive summary of all feedback"""
        
        total_feedback = len(df)
        
        # Sentiment distribution
        sentiment_dist = df['sentiment'].value_counts()
        
        # Create summaries for each sentiment
        summaries = {}
        for sentiment in ['positive', 'negative', 'neutral']:
            summaries[sentiment] = self.create_sentiment_summary(df, sentiment)
        
        # Overall metrics
        avg_rating = df['rating'].mean() if 'rating' in df.columns else None
        
        # Time analysis
        df['date'] = pd.to_datetime(df['timestamp']).dt.date
        feedback_trend = df.groupby('date').size()
        
        executive_summary = {
            'total_feedback': total_feedback,
            'date_range': f"{df['date'].min()} to {df['date'].max()}",
            'average_rating': avg_rating,
            'sentiment_distribution': sentiment_dist.to_dict(),
            'daily_average': feedback_trend.mean(),
            'sentiment_summaries': summaries
        }
        
        return executive_summary
    
    def print_summary_report(self, df):
        """Print formatted summary report"""
        
        summary = self.generate_executive_summary(df)
        
        print("="*70)
        print("EXECUTIVE SUMMARY - CUSTOMER FEEDBACK ANALYSIS")
        print("="*70)
        
        print(f"\n📊 Overview")
        print(f"   Total Feedback: {summary['total_feedback']}")
        print(f"   Date Range: {summary['date_range']}")
        if summary['average_rating']:
            print(f"   Average Rating: {summary['average_rating']:.2f}/5.0")
        print(f"   Daily Average: {summary['daily_average']:.1f} feedbacks/day")
        
        print(f"\n📈 Sentiment Distribution")
        total = summary['total_feedback']
        for sentiment, count in summary['sentiment_distribution'].items():
            percentage = (count / total) * 100
            bar = '█' * int(percentage / 2)
            print(f"   {sentiment.capitalize():10s}: {bar} {percentage:.1f}% ({count})")
        
        print("\n" + "="*70)
        
        # Detailed summaries for each sentiment
        for sentiment in ['positive', 'negative', 'neutral']:
            sent_summary = summary['sentiment_summaries'][sentiment]
            
            print(f"\n{'🟢' if sentiment == 'positive' else '🔴' if sentiment == 'negative' else '🟡'} {sentiment.upper()} FEEDBACK")
            print("-"*70)
            print(f"Count: {sent_summary['count']} ({sent_summary['percentage']:.1f}%)")
            
            if sent_summary['avg_rating']:
                print(f"Avg Rating: {sent_summary['avg_rating']:.2f}/5.0")
            
            if sent_summary['top_themes']:
                print(f"Top Themes: {', '.join(sent_summary['top_themes'])}")
            
            print("\nKey Points:")
            for i, point in enumerate(sent_summary['key_points'][:3], 1):
                print(f"  {i}. {point[:100]}...")
        
        print("\n" + "="*70)


def main():
    """Main execution function"""
    
    print("="*70)
    print("TEXT SUMMARIZATION MODULE")
    print("="*70)
    
    # Load data
    print("\nLoading data...")
    df = pd.read_csv('data/processed/customer_feedback_clean.csv')
    
    # Initialize summarizer
    summarizer = FeedbackSummarizer(use_abstractive=False)  # Set to True for T5
    
    # Generate and print executive summary
    summarizer.print_summary_report(df)
    
    # Example: Summarize individual feedbacks
    print("\n" + "="*70)
    print("SAMPLE INDIVIDUAL SUMMARIES")
    print("="*70)
    
    sample_feedback = df.sample(3)
    
    for idx, row in sample_feedback.iterrows():
        print(f"\n--- Feedback {row['feedback_id']} ({row['sentiment']}) ---")
        print(f"Original ({len(row['original_text'])} chars):")
        print(f"  {row['original_text']}")
        
        # Extractive summary
        ext_summary = summarizer.summarize_feedback(
            row['original_text'],
            method='extractive',
            length='short'
        )
        print(f"\nExtractve Summary:")
        print(f"  {ext_summary}")
    
    # Save summaries
    df['extractive_summary'] = df['original_text'].apply(
        lambda x: summarizer.summarize_feedback(x, method='extractive', length='short')
    )
    
    df.to_csv('data/processed/feedback_with_summaries.csv', index=False)
    print("\n✓ Summaries saved to feedback_with_summaries.csv")


if __name__ == "__main__":
    main()
