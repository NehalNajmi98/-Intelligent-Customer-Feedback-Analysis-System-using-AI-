"""
Predictive Insights Generation Module
Analyzes trends, predicts satisfaction scores, and identifies recurring issues
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from collections import Counter
import warnings
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import plotly.express as px
from wordcloud import WordCloud
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)


class InsightsGenerator:
    """Generate predictive insights from feedback data"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        self.df['date'] = self.df['timestamp'].dt.date
        self.df['month'] = self.df['timestamp'].dt.to_period('M')
        
    def identify_recurring_issues(self, sentiment='negative', top_n=10):
        """Identify recurring issues from negative feedback"""
        
        sentiment_df = self.df[self.df['sentiment'] == sentiment]
        
        if len(sentiment_df) == 0:
            return []
        
        # Extract common words/phrases
        all_text = ' '.join(sentiment_df['preprocessed_text'].astype(str)).lower()
        words = all_text.split()
        
        # Remove very short words
        words = [w for w in words if len(w) > 3]
        
        # Count frequency
        word_freq = Counter(words)
        
        # Get top issues
        common_issues = word_freq.most_common(top_n)
        
        # Map to categories
        issue_categories = {
            'quality': ['quality', 'poor', 'bad', 'defective', 'broken', 'damaged'],
            'service': ['service', 'support', 'help', 'representative', 'agent'],
            'delivery': ['delivery', 'shipping', 'late', 'delayed', 'slow'],
            'price': ['price', 'expensive', 'cost', 'overpriced', 'cheap'],
            'product': ['product', 'item', 'order', 'received', 'wrong']
        }
        
        categorized_issues = {cat: 0 for cat in issue_categories}
        
        for word, count in common_issues:
            for category, keywords in issue_categories.items():
                if word in keywords:
                    categorized_issues[category] += count
        
        return {
            'top_words': common_issues,
            'categories': categorized_issues,
            'total_complaints': len(sentiment_df)
        }
    
    def analyze_trends(self):
        """Analyze feedback trends over time"""
        
        # Daily trends
        daily_counts = self.df.groupby('date').size()
        daily_sentiment = self.df.groupby(['date', 'sentiment']).size().unstack(fill_value=0)
        
        # Calculate satisfaction score (simple metric)
        daily_rating = self.df.groupby('date')['rating'].mean()
        
        # Weekly aggregation
        self.df['week'] = self.df['timestamp'].dt.to_period('W')
        weekly_sentiment = self.df.groupby(['week', 'sentiment']).size().unstack(fill_value=0)
        
        # Calculate sentiment ratio
        if len(daily_sentiment.columns) >= 2:
            daily_sentiment['satisfaction_score'] = (
                daily_sentiment.get('positive', 0) - daily_sentiment.get('negative', 0)
            ) / daily_counts * 100
        
        trends = {
            'daily_counts': daily_counts,
            'daily_sentiment': daily_sentiment,
            'daily_rating': daily_rating,
            'weekly_sentiment': weekly_sentiment
        }
        
        return trends
    
    def predict_satisfaction(self, periods_ahead=30):
        """Predict satisfaction score for next N days"""
        
        # Prepare time series data
        daily_data = self.df.groupby('date').agg({
            'rating': 'mean',
            'sentiment': lambda x: (x == 'positive').sum() / len(x) * 100
        }).reset_index()
        
        daily_data.columns = ['date', 'avg_rating', 'positive_pct']
        daily_data['days_from_start'] = (
            daily_data['date'] - daily_data['date'].min()
        ).dt.days
        
        # Simple linear regression for prediction
        X = daily_data[['days_from_start']].values
        y_rating = daily_data['avg_rating'].values
        y_positive = daily_data['positive_pct'].values
        
        # Fit models
        model_rating = LinearRegression()
        model_positive = LinearRegression()
        
        model_rating.fit(X, y_rating)
        model_positive.fit(X, y_positive)
        
        # Predict future
        last_day = daily_data['days_from_start'].max()
        future_days = np.array([[last_day + i] for i in range(1, periods_ahead + 1)])
        
        pred_rating = model_rating.predict(future_days)
        pred_positive = model_positive.predict(future_days)
        
        # Clip predictions to valid ranges
        pred_rating = np.clip(pred_rating, 1, 5)
        pred_positive = np.clip(pred_positive, 0, 100)
        
        # Create future dates
        last_date = daily_data['date'].max()
        future_dates = [last_date + timedelta(days=i) for i in range(1, periods_ahead + 1)]
        
        predictions = pd.DataFrame({
            'date': future_dates,
            'predicted_rating': pred_rating,
            'predicted_positive_pct': pred_positive
        })
        
        return {
            'historical': daily_data,
            'predictions': predictions,
            'models': {'rating': model_rating, 'positive': model_positive}
        }
    
    def calculate_sentiment_score(self):
        """Calculate overall sentiment score"""
        
        sentiment_counts = self.df['sentiment'].value_counts()
        total = len(self.df)
        
        # Weighted score: positive=+1, neutral=0, negative=-1
        score = (
            sentiment_counts.get('positive', 0) - sentiment_counts.get('negative', 0)
        ) / total * 100
        
        return {
            'score': score,
            'positive_pct': sentiment_counts.get('positive', 0) / total * 100,
            'negative_pct': sentiment_counts.get('negative', 0) / total * 100,
            'neutral_pct': sentiment_counts.get('neutral', 0) / total * 100
        }
    
    def generate_visualizations(self, save_path='reports/'):
        """Generate all visualization charts"""
        
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 1. Sentiment Distribution
        fig, ax = plt.subplots(1, 2, figsize=(14, 5))
        
        sentiment_counts = self.df['sentiment'].value_counts()
        colors = {'positive': '#4CAF50', 'negative': '#F44336', 'neutral': '#FFC107'}
        
        ax[0].pie(sentiment_counts.values, labels=sentiment_counts.index,
                  autopct='%1.1f%%', colors=[colors[s] for s in sentiment_counts.index],
                  startangle=90)
        ax[0].set_title('Sentiment Distribution', fontsize=14, fontweight='bold')
        
        ax[1].bar(sentiment_counts.index, sentiment_counts.values,
                  color=[colors[s] for s in sentiment_counts.index])
        ax[1].set_title('Feedback Count by Sentiment', fontsize=14, fontweight='bold')
        ax[1].set_ylabel('Count')
        
        plt.tight_layout()
        plt.savefig(f'{save_path}sentiment_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Time Series Trends
        trends = self.analyze_trends()
        
        fig, ax = plt.subplots(2, 1, figsize=(14, 10))
        
        # Daily sentiment
        daily_sent = trends['daily_sentiment']
        if 'positive' in daily_sent.columns:
            ax[0].plot(daily_sent.index, daily_sent['positive'], 
                      label='Positive', color='#4CAF50', linewidth=2)
        if 'negative' in daily_sent.columns:
            ax[0].plot(daily_sent.index, daily_sent['negative'], 
                      label='Negative', color='#F44336', linewidth=2)
        if 'neutral' in daily_sent.columns:
            ax[0].plot(daily_sent.index, daily_sent['neutral'], 
                      label='Neutral', color='#FFC107', linewidth=2)
        
        ax[0].set_title('Daily Sentiment Trends', fontsize=14, fontweight='bold')
        ax[0].set_ylabel('Count')
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)
        
        # Daily rating
        ax[1].plot(trends['daily_rating'].index, trends['daily_rating'].values,
                  color='#2196F3', linewidth=2, marker='o', markersize=4)
        ax[1].axhline(y=trends['daily_rating'].mean(), color='red', 
                     linestyle='--', label='Average', alpha=0.7)
        ax[1].set_title('Average Daily Rating', fontsize=14, fontweight='bold')
        ax[1].set_ylabel('Rating (1-5)')
        ax[1].legend()
        ax[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}time_series_trends.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Predictions
        predictions = self.predict_satisfaction(periods_ahead=30)
        
        fig, ax = plt.subplots(1, 2, figsize=(16, 6))
        
        hist = predictions['historical']
        pred = predictions['predictions']
        
        # Rating prediction
        ax[0].plot(hist['date'], hist['avg_rating'], 
                  label='Historical', color='#2196F3', linewidth=2)
        ax[0].plot(pred['date'], pred['predicted_rating'], 
                  label='Predicted', color='#FF9800', linewidth=2, linestyle='--')
        ax[0].set_title('Customer Satisfaction Prediction (Next 30 Days)', 
                       fontsize=14, fontweight='bold')
        ax[0].set_ylabel('Average Rating')
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)
        ax[0].tick_params(axis='x', rotation=45)
        
        # Positive percentage prediction
        ax[1].plot(hist['date'], hist['positive_pct'], 
                  label='Historical', color='#4CAF50', linewidth=2)
        ax[1].plot(pred['date'], pred['predicted_positive_pct'], 
                  label='Predicted', color='#FF9800', linewidth=2, linestyle='--')
        ax[1].set_title('Positive Feedback Percentage Prediction', 
                       fontsize=14, fontweight='bold')
        ax[1].set_ylabel('Positive %')
        ax[1].legend()
        ax[1].grid(True, alpha=0.3)
        ax[1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{save_path}predictions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Recurring Issues
        issues = self.identify_recurring_issues('negative')
        
        if issues['categories']:
            fig, ax = plt.subplots(figsize=(12, 6))
            
            categories = list(issues['categories'].keys())
            counts = list(issues['categories'].values())
            
            ax.barh(categories, counts, color='#F44336')
            ax.set_title('Top Issue Categories (Negative Feedback)', 
                        fontsize=14, fontweight='bold')
            ax.set_xlabel('Frequency')
            
            plt.tight_layout()
            plt.savefig(f'{save_path}recurring_issues.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 5. Word Cloud
        negative_text = ' '.join(
            self.df[self.df['sentiment'] == 'negative']['preprocessed_text'].astype(str)
        )
        
        if negative_text:
            wordcloud = WordCloud(
                width=800, height=400,
                background_color='white',
                colormap='Reds',
                max_words=100
            ).generate(negative_text)
            
            plt.figure(figsize=(14, 7))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.title('Negative Feedback Word Cloud', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'{save_path}wordcloud_negative.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"\n✓ All visualizations saved to {save_path}")
    
    def generate_report(self, save_path='reports/AI_insights_report.txt'):
        """Generate comprehensive text report"""
        
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # Calculate metrics
        sentiment_score = self.calculate_sentiment_score()
        issues = self.identify_recurring_issues('negative')
        predictions = self.predict_satisfaction(30)
        
        # Generate report content
        report = []
        report.append("="*70)
        report.append("CUSTOMER FEEDBACK ANALYSIS - PREDICTIVE INSIGHTS REPORT")
        report.append("="*70)
        report.append(f"\nGenerated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Analysis Period: {self.df['date'].min()} to {self.df['date'].max()}")
        report.append(f"Total Feedback Analyzed: {len(self.df)}\n")
        
        report.append("\n" + "="*70)
        report.append("1. OVERALL SENTIMENT ANALYSIS")
        report.append("="*70)
        report.append(f"Sentiment Score: {sentiment_score['score']:.2f}/100")
        report.append(f"  • Positive: {sentiment_score['positive_pct']:.1f}%")
        report.append(f"  • Neutral:  {sentiment_score['neutral_pct']:.1f}%")
        report.append(f"  • Negative: {sentiment_score['negative_pct']:.1f}%")
        report.append(f"\nAverage Rating: {self.df['rating'].mean():.2f}/5.0")
        
        report.append("\n" + "="*70)
        report.append("2. KEY TRENDS")
        report.append("="*70)
        
        # Trend analysis
        recent_7d = self.df[self.df['timestamp'] >= (self.df['timestamp'].max() - pd.Timedelta(days=7))]
        previous_7d = self.df[
            (self.df['timestamp'] < (self.df['timestamp'].max() - pd.Timedelta(days=7))) &
            (self.df['timestamp'] >= (self.df['timestamp'].max() - pd.Timedelta(days=14)))
        ]
        
        recent_positive = (recent_7d['sentiment'] == 'positive').sum() / len(recent_7d) * 100
        previous_positive = (previous_7d['sentiment'] == 'positive').sum() / len(previous_7d) * 100
        change = recent_positive - previous_positive
        
        report.append(f"Recent 7 Days vs Previous 7 Days:")
        report.append(f"  • Positive feedback: {recent_positive:.1f}% ({'+' if change > 0 else ''}{change:.1f}%)")
        report.append(f"  • Daily average: {len(recent_7d)/7:.1f} feedbacks")
        
        report.append("\n" + "="*70)
        report.append("3. RECURRING ISSUES (Negative Feedback)")
        report.append("="*70)
        report.append(f"Total Negative Feedback: {issues['total_complaints']}")
        report.append(f"\nTop Issue Categories:")
        
        for category, count in sorted(issues['categories'].items(), 
                                     key=lambda x: x[1], reverse=True)[:5]:
            if count > 0:
                report.append(f"  • {category.capitalize()}: {count} mentions")
        
        report.append("\n" + "="*70)
        report.append("4. PREDICTIONS (Next 30 Days)")
        report.append("="*70)
        
        pred_df = predictions['predictions']
        avg_pred_rating = pred_df['predicted_rating'].mean()
        avg_pred_positive = pred_df['predicted_positive_pct'].mean()
        
        current_rating = self.df['rating'].mean()
        current_positive = (self.df['sentiment'] == 'positive').sum() / len(self.df) * 100
        
        report.append(f"Predicted Average Rating: {avg_pred_rating:.2f}/5.0")
        report.append(f"  Change from current: {avg_pred_rating - current_rating:+.2f}")
        report.append(f"\nPredicted Positive Feedback: {avg_pred_positive:.1f}%")
        report.append(f"  Change from current: {avg_pred_positive - current_positive:+.1f}%")
        
        report.append("\n" + "="*70)
        report.append("5. RECOMMENDATIONS")
        report.append("="*70)
        
        recommendations = []
        
        if sentiment_score['negative_pct'] > 30:
            recommendations.append("⚠️  High negative feedback rate - immediate action required")
        
        if avg_pred_rating < current_rating:
            recommendations.append("⚠️  Predicted satisfaction decline - implement retention strategies")
        
        for category, count in sorted(issues['categories'].items(), 
                                     key=lambda x: x[1], reverse=True)[:3]:
            if count > 20:
                recommendations.append(f"📌 Address {category} issues - mentioned {count} times")
        
        if sentiment_score['positive_pct'] > 60:
            recommendations.append("✅ High positive sentiment - leverage for testimonials and marketing")
        
        if not recommendations:
            recommendations.append("✅ Overall positive trends - maintain current strategies")
        
        for rec in recommendations:
            report.append(f"  {rec}")
        
        report.append("\n" + "="*70)
        report.append("END OF REPORT")
        report.append("="*70)
        
        # Save report
        report_text = '\n'.join(report)
        
        with open(save_path, 'w') as f:
            f.write(report_text)
        
        print(report_text)
        print(f"\n✓ Report saved to {save_path}")
        
        return report_text


def main():
    """Main execution"""
    
    print("="*70)
    print("PREDICTIVE INSIGHTS GENERATION")
    print("="*70)
    
    # Load data
    df = pd.read_csv('data/processed/customer_feedback_clean.csv')
    
    # Initialize insights generator
    insights = InsightsGenerator(df)
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    insights.generate_visualizations('reports/')
    
    # Generate report
    print("\nGenerating insights report...")
    insights.generate_report('reports/AI_insights_report.txt')
    
    print("\n✓ All insights generated successfully!")


if __name__ == "__main__":
    import os
    os.makedirs('reports', exist_ok=True)
    main()
