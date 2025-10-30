"""
BONUS: AI Chatbot for Customer Feedback Analysis
Provides intelligent responses and actionable insights based on feedback data
"""

import pandas as pd
import numpy as np
from collections import Counter
import json
from datetime import datetime, timedelta

# Optional: Uncomment if using OpenAI API
# import openai
# openai.api_key = "your-api-key-here"


class FeedbackChatbot:
    """Intelligent chatbot for customer feedback insights"""
    
    def __init__(self, feedback_df):
        self.df = feedback_df
        self.conversation_history = []
        
        # Precompute statistics
        self._compute_statistics()
    
    def _compute_statistics(self):
        """Compute key statistics for quick responses"""
        
        self.stats = {
            'total_feedback': len(self.df),
            'sentiment_dist': self.df['sentiment'].value_counts().to_dict(),
            'avg_rating': self.df['rating'].mean(),
            'sources': self.df['source'].value_counts().to_dict(),
            'date_range': (self.df['timestamp'].min(), self.df['timestamp'].max())
        }
        
        # Common issues
        negative_df = self.df[self.df['sentiment'] == 'negative']
        all_text = ' '.join(negative_df['preprocessed_text'].astype(str)).lower()
        words = [w for w in all_text.split() if len(w) > 3]
        self.common_issues = Counter(words).most_common(20)
    
    def get_response(self, user_query):
        """Generate response based on user query"""
        
        query_lower = user_query.lower()
        
        # Intent detection
        if any(word in query_lower for word in ['hello', 'hi', 'hey', 'start']):
            return self._greeting_response()
        
        elif any(word in query_lower for word in ['sentiment', 'feeling', 'mood', 'opinion']):
            return self._sentiment_response()
        
        elif any(word in query_lower for word in ['issue', 'problem', 'complaint', 'negative']):
            return self._issues_response()
        
        elif any(word in query_lower for word in ['improve', 'better', 'fix', 'action']):
            return self._improvement_response()
        
        elif any(word in query_lower for word in ['positive', 'happy', 'satisfied', 'good']):
            return self._positive_response()
        
        elif any(word in query_lower for word in ['rating', 'score', 'stars']):
            return self._rating_response()
        
        elif any(word in query_lower for word in ['trend', 'time', 'recent', 'latest']):
            return self._trend_response()
        
        elif any(word in query_lower for word in ['summary', 'overview', 'report']):
            return self._summary_response()
        
        elif any(word in query_lower for word in ['help', 'what can you do', 'commands']):
            return self._help_response()
        
        else:
            return self._default_response(user_query)
    
    def _greeting_response(self):
        """Greeting response"""
        return {
            'message': """👋 Hello! I'm your Customer Feedback Analysis Assistant.

I can help you understand customer sentiment, identify issues, and suggest improvements.

Here's what I can do:
• Analyze overall sentiment and trends
• Identify recurring issues and complaints
• Suggest actionable improvements
• Provide positive feedback highlights
• Generate detailed reports

What would you like to know about the feedback?""",
            'type': 'greeting'
        }
    
    def _sentiment_response(self):
        """Sentiment analysis response"""
        
        total = self.stats['total_feedback']
        sent_dist = self.stats['sentiment_dist']
        
        positive_pct = sent_dist.get('positive', 0) / total * 100
        negative_pct = sent_dist.get('negative', 0) / total * 100
        neutral_pct = sent_dist.get('neutral', 0) / total * 100
        
        # Determine overall sentiment
        if positive_pct > 50:
            sentiment_text = "overwhelmingly positive! 🎉"
        elif positive_pct > 40:
            sentiment_text = "generally positive ✨"
        elif negative_pct > 40:
            sentiment_text = "concerning with high negativity ⚠️"
        else:
            sentiment_text = "mixed with room for improvement 📊"
        
        message = f"""📊 **Sentiment Analysis Overview**

The overall customer sentiment is {sentiment_text}

**Breakdown:**
• 🟢 Positive: {positive_pct:.1f}% ({sent_dist.get('positive', 0)} feedbacks)
• 🟡 Neutral: {neutral_pct:.1f}% ({sent_dist.get('neutral', 0)} feedbacks)
• 🔴 Negative: {negative_pct:.1f}% ({sent_dist.get('negative', 0)} feedbacks)

**Average Rating:** {self.stats['avg_rating']:.2f}/5.0 ⭐

Would you like to know more about specific issues or positive highlights?"""
        
        return {'message': message, 'type': 'sentiment', 'data': sent_dist}
    
    def _issues_response(self):
        """Issues and complaints response"""
        
        negative_count = self.stats['sentiment_dist'].get('negative', 0)
        
        # Top issues
        top_issues = self.common_issues[:5]
        
        # Categorize issues
        issue_categories = {
            'service': ['service', 'support', 'help', 'customer', 'representative'],
            'quality': ['quality', 'poor', 'bad', 'defective', 'broken'],
            'delivery': ['delivery', 'shipping', 'late', 'delayed', 'slow'],
            'price': ['price', 'expensive', 'cost', 'overpriced'],
        }
        
        categorized = {}
        for category, keywords in issue_categories.items():
            count = sum(count for word, count in top_issues if word in keywords)
            if count > 0:
                categorized[category] = count
        
        message = f"""🔍 **Recurring Issues Analysis**

Found {negative_count} negative feedback entries.

**Top Issue Categories:**
"""
        
        for i, (category, count) in enumerate(sorted(categorized.items(), 
                                                     key=lambda x: x[1], reverse=True), 1):
            message += f"\n{i}. **{category.capitalize()}** - {count} mentions"
        
        message += f"""

**Most Frequently Mentioned Words:**
"""
        for i, (word, count) in enumerate(top_issues[:5], 1):
            message += f"\n{i}. '{word}' - {count} times"
        
        message += "\n\n💡 Would you like specific recommendations to address these issues?"
        
        return {'message': message, 'type': 'issues', 'data': categorized}
    
    def _improvement_response(self):
        """Improvement recommendations"""
        
        negative_count = self.stats['sentiment_dist'].get('negative', 0)
        total = self.stats['total_feedback']
        negative_pct = negative_count / total * 100
        
        recommendations = []
        
        # Analyze top issues for recommendations
        issue_keywords = {
            'service': "Improve customer service training and response times",
            'quality': "Enhance quality control processes and product standards",
            'delivery': "Optimize logistics and shipping procedures",
            'price': "Review pricing strategy and communicate value proposition",
            'product': "Gather detailed product feedback and iterate on design"
        }
        
        for word, count in self.common_issues[:10]:
            for category, recommendation in issue_keywords.items():
                if word in ['service', 'support', 'help'] and category == 'service':
                    recommendations.append((recommendation, count))
                elif word in ['quality', 'poor', 'bad'] and category == 'quality':
                    recommendations.append((recommendation, count))
                elif word in ['delivery', 'shipping', 'late'] and category == 'delivery':
                    recommendations.append((recommendation, count))
        
        # Remove duplicates
        recommendations = list(dict.fromkeys(recommendations))[:5]
        
        message = f"""💡 **Actionable Improvement Recommendations**

Based on analysis of {total} customer feedbacks:

**Priority Actions:**
"""
        
        for i, (rec, priority) in enumerate(recommendations, 1):
            message += f"\n{i}. {rec}\n   Priority Score: {priority}/10"
        
        message += """

**Quick Wins:**
• Respond to all negative feedback within 24 hours
• Implement a customer satisfaction follow-up system
• Create FAQ addressing top 5 issues
• Train support team on empathy and problem-solving

**Long-term Strategies:**
• Establish regular feedback review meetings
• Create customer advisory board
• Implement Net Promoter Score (NPS) tracking
• Develop automated sentiment monitoring

Would you like detailed implementation plans for any of these?"""
        
        return {'message': message, 'type': 'improvement', 'data': recommendations}
    
    def _positive_response(self):
        """Positive feedback highlights"""
        
        positive_df = self.df[self.df['sentiment'] == 'positive']
        count = len(positive_df)
        
        if count == 0:
            return {'message': "No positive feedback found in the dataset.", 'type': 'positive'}
        
        # Sample positive feedback
        samples = positive_df.sample(min(3, count))
        
        message = f"""✨ **Positive Feedback Highlights**

Great news! You have {count} positive customer reviews.

**Success Stories:**
"""
        
        for i, (idx, row) in enumerate(samples.iterrows(), 1):
            message += f"\n{i}. \"{row['original_text'][:100]}...\""
            message += f"\n   Rating: {row['rating']}/5 ⭐ | Source: {row['source']}\n"
        
        message += """

**Leverage These Positives:**
• Feature as testimonials on website
• Share on social media
• Use in marketing materials
• Thank customers publicly
• Identify what's working well and replicate

These satisfied customers are your best advocates! 🎉"""
        
        return {'message': message, 'type': 'positive', 'data': samples.to_dict()}
    
    def _rating_response(self):
        """Rating analysis"""
        
        avg_rating = self.stats['avg_rating']
        rating_dist = self.df['rating'].value_counts().sort_index()
        
        message = f"""⭐ **Rating Analysis**

**Average Rating:** {avg_rating:.2f}/5.0

**Distribution:**
"""
        
        for rating, count in rating_dist.items():
            pct = count / self.stats['total_feedback'] * 100
            stars = '⭐' * int(rating)
            bar = '█' * int(pct / 2)
            message += f"\n{stars} ({rating}/5): {bar} {pct:.1f}% ({count})"
        
        # Rating interpretation
        if avg_rating >= 4.5:
            interpretation = "Excellent! Customers are very satisfied. 🎯"
        elif avg_rating >= 4.0:
            interpretation = "Good, but there's room for improvement. 📈"
        elif avg_rating >= 3.5:
            interpretation = "Average. Consider addressing key concerns. ⚠️"
        else:
            interpretation = "Needs attention. Immediate action required. 🚨"
        
        message += f"\n\n**Interpretation:** {interpretation}"
        
        return {'message': message, 'type': 'rating', 'data': rating_dist.to_dict()}
    
    def _trend_response(self):
        """Trend analysis"""
        
        self.df['date'] = pd.to_datetime(self.df['timestamp']).dt.date
        
        # Last 7 days
        latest_date = self.df['date'].max()
        week_ago = latest_date - timedelta(days=7)
        
        recent = self.df[self.df['date'] > week_ago]
        previous = self.df[(self.df['date'] <= week_ago) & 
                          (self.df['date'] > week_ago - timedelta(days=7))]
        
        recent_positive = (recent['sentiment'] == 'positive').sum() / len(recent) * 100
        previous_positive = (previous['sentiment'] == 'positive').sum() / len(previous) * 100 if len(previous) > 0 else 0
        
        change = recent_positive - previous_positive
        
        if change > 5:
            trend_text = "improving! 📈"
            emoji = "✅"
        elif change < -5:
            trend_text = "declining ⚠️"
            emoji = "⚠️"
        else:
            trend_text = "stable 📊"
            emoji = "➡️"
        
        message = f"""{emoji} **Recent Trends**

**Last 7 Days vs Previous 7 Days:**

• Feedback volume: {len(recent)} vs {len(previous)}
• Positive sentiment: {recent_positive:.1f}% vs {previous_positive:.1f}%
• Change: {'+' if change > 0 else ''}{change:.1f}%

**Overall trend is {trend_text}**

**Date Range:** {self.stats['date_range'][0].strftime('%Y-%m-%d')} to {self.stats['date_range'][1].strftime('%Y-%m-%d')}
**Total Days:** {(self.stats['date_range'][1] - self.stats['date_range'][0]).days}

Would you like a detailed time-series analysis?"""
        
        return {'message': message, 'type': 'trend'}
    
    def _summary_response(self):
        """Executive summary"""
        
        message = f"""📋 **Executive Summary**

**Overview:**
• Total Feedback: {self.stats['total_feedback']}
• Average Rating: {self.stats['avg_rating']:.2f}/5.0
• Analysis Period: {(self.stats['date_range'][1] - self.stats['date_range'][0]).days} days

**Sentiment Breakdown:**
"""
        
        for sentiment, count in self.stats['sentiment_dist'].items():
            pct = count / self.stats['total_feedback'] * 100
            message += f"• {sentiment.capitalize()}: {pct:.1f}% ({count})\n"
        
        message += """
**Key Insights:**
• Customer satisfaction shows measurable patterns
• Multiple feedback channels provide comprehensive view
• Data-driven decisions possible with this analysis

**Next Steps:**
1. Review detailed issue analysis
2. Implement top 3 recommendations
3. Set up monitoring dashboard
4. Schedule monthly reviews

What specific area would you like to explore?"""
        
        return {'message': message, 'type': 'summary'}
    
    def _help_response(self):
        """Help message"""
        
        message = """❓ **How Can I Help You?**

I can answer questions like:

**Sentiment Analysis:**
• "What's the overall sentiment?"
• "How are customers feeling?"
• "Show me the sentiment breakdown"

**Issues & Problems:**
• "What are the main issues?"
• "Show me customer complaints"
• "What problems are customers reporting?"

**Improvements:**
• "How can we improve?"
• "What actions should we take?"
• "Give me recommendations"

**Positive Feedback:**
• "Show me positive feedback"
• "What are customers happy about?"
• "Any success stories?"

**Ratings & Trends:**
• "What's the average rating?"
• "Show me recent trends"
• "How are things changing?"

**Reports:**
• "Give me a summary"
• "Create an overview"
• "Generate a report"

Just ask me anything about the customer feedback! 😊"""
        
        return {'message': message, 'type': 'help'}
    
    def _default_response(self, query):
        """Default response for unrecognized queries"""
        
        message = f"""I understand you're asking: "{query}"

I can help with customer feedback analysis, but I'm not sure what you're looking for.

Try asking about:
• Sentiment and ratings
• Issues and complaints
• Improvement recommendations
• Positive highlights
• Trends and reports

Or type "help" to see all available commands."""
        
        return {'message': message, 'type': 'default'}
    
    def chat(self, user_input):
        """Main chat interface"""
        
        # Add to history
        self.conversation_history.append({
            'role': 'user',
            'content': user_input,
            'timestamp': datetime.now()
        })
        
        # Get response
        response = self.get_response(user_input)
        
        # Add to history
        self.conversation_history.append({
            'role': 'assistant',
            'content': response['message'],
            'type': response['type'],
            'timestamp': datetime.now()
        })
        
        return response


def main():
    """Demo chatbot"""
    
    print("="*70)
    print("CUSTOMER FEEDBACK AI CHATBOT")
    print("="*70)
    
    # Load data
    df = pd.read_csv('data/processed/customer_feedback_clean.csv')
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Initialize chatbot
    chatbot = FeedbackChatbot(df)
    
    print("\n" + chatbot.get_response("hello")['message'])
    
    # Interactive loop
    while True:
        print("\n" + "="*70)
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("\nChatbot: Thank you for using the Customer Feedback Analysis Chatbot! Goodbye! 👋")
            break
        
        if not user_input:
            continue
        
        response = chatbot.chat(user_input)
        print(f"\nChatbot:\n{response['message']}")


if __name__ == "__main__":
    main()
