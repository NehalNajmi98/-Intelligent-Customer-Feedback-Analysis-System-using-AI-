"""
Streamlit Web Application for Customer Feedback Analysis
Interactive dashboard for sentiment analysis and insights
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.data_preprocessing import TextPreprocessor
from src.summarization import FeedbackSummarizer
from src.insights_generator import InsightsGenerator

# Page config
st.set_page_config(
    page_title="Customer Feedback Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-card {
        background-color: #d4edda;
        border-left-color: #28a745;
    }
    .warning-card {
        background-color: #fff3cd;
        border-left-color: #ffc107;
    }
    .danger-card {
        background-color: #f8d7da;
        border-left-color: #dc3545;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data(uploaded_file=None):
    """Load and cache data"""
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        # Load default dataset
        df = pd.read_csv('data/processed/customer_feedback_clean.csv')
    
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['date'] = df['timestamp'].dt.date
    return df


@st.cache_resource
def load_models():
    """Load models and processors"""
    preprocessor = TextPreprocessor()
    summarizer = FeedbackSummarizer(use_abstractive=False)
    return preprocessor, summarizer


def predict_sentiment_simple(text, preprocessor):
    """Simple rule-based sentiment prediction for demo"""
    
    positive_words = ['good', 'great', 'excellent', 'amazing', 'love', 'best', 
                     'wonderful', 'fantastic', 'perfect', 'satisfied', 'happy']
    negative_words = ['bad', 'poor', 'terrible', 'awful', 'hate', 'worst', 
                     'horrible', 'disappointed', 'frustrated', 'angry']
    
    text_lower = text.lower()
    
    pos_count = sum(1 for word in positive_words if word in text_lower)
    neg_count = sum(1 for word in negative_words if word in text_lower)
    
    if pos_count > neg_count:
        return 'positive', {'positive': 0.7, 'neutral': 0.2, 'negative': 0.1}
    elif neg_count > pos_count:
        return 'negative', {'negative': 0.7, 'neutral': 0.2, 'positive': 0.1}
    else:
        return 'neutral', {'neutral': 0.6, 'positive': 0.2, 'negative': 0.2}


def main():
    """Main application"""
    
    # Header
    st.markdown('<h1 class="main-header">🎯 Customer Feedback Analysis System</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox(
        "Choose a page",
        ["📊 Dashboard", "🔍 Analyze New Feedback", "📈 Insights & Predictions", 
         "📋 Detailed Reports", "⚙️ Settings"]
    )
    
    st.sidebar.markdown("---")
    
    # File upload
    st.sidebar.subheader("📁 Data Upload")
    uploaded_file = st.sidebar.file_uploader("Upload feedback CSV", type=['csv'])
    
    # Load data
    try:
        df = load_data(uploaded_file)
        st.sidebar.success(f"✅ Loaded {len(df)} feedback records")
    except Exception as e:
        st.sidebar.error(f"Error loading data: {e}")
        return
    
    # Load models
    preprocessor, summarizer = load_models()
    
    # Page routing
    if page == "📊 Dashboard":
        show_dashboard(df)
    elif page == "🔍 Analyze New Feedback":
        analyze_new_feedback(preprocessor, summarizer)
    elif page == "📈 Insights & Predictions":
        show_insights(df)
    elif page == "📋 Detailed Reports":
        show_reports(df, summarizer)
    elif page == "⚙️ Settings":
        show_settings()


def show_dashboard(df):
    """Main dashboard page"""
    
    st.header("📊 Feedback Analytics Dashboard")
    
    # Date filter
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start Date", df['date'].min())
    with col2:
        end_date = st.date_input("End Date", df['date'].max())
    
    # Filter data
    mask = (df['date'] >= start_date) & (df['date'] <= end_date)
    filtered_df = df[mask]
    
    # Key metrics
    st.subheader("📈 Key Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Feedback", len(filtered_df))
    
    with col2:
        avg_rating = filtered_df['rating'].mean()
        st.metric("Avg Rating", f"{avg_rating:.2f}/5.0")
    
    with col3:
        positive_pct = (filtered_df['sentiment'] == 'positive').sum() / len(filtered_df) * 100
        st.metric("Positive %", f"{positive_pct:.1f}%")
    
    with col4:
        negative_pct = (filtered_df['sentiment'] == 'negative').sum() / len(filtered_df) * 100
        st.metric("Negative %", f"{negative_pct:.1f}%")
    
    st.markdown("---")
    
    # Visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Sentiment distribution
        st.subheader("Sentiment Distribution")
        sentiment_counts = filtered_df['sentiment'].value_counts()
        
        fig = px.pie(
            values=sentiment_counts.values,
            names=sentiment_counts.index,
            color=sentiment_counts.index,
            color_discrete_map={
                'positive': '#28a745',
                'neutral': '#ffc107',
                'negative': '#dc3545'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Source distribution
        st.subheader("Feedback Sources")
        source_counts = filtered_df['source'].value_counts()
        
        fig = px.bar(
            x=source_counts.index,
            y=source_counts.values,
            color=source_counts.values,
            color_continuous_scale='Blues'
        )
        fig.update_layout(showlegend=False, xaxis_title="Source", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)
    
    # Time series
    st.subheader("📅 Feedback Trends Over Time")
    
    daily_data = filtered_df.groupby(['date', 'sentiment']).size().reset_index(name='count')
    
    fig = px.line(
        daily_data,
        x='date',
        y='count',
        color='sentiment',
        color_discrete_map={
            'positive': '#28a745',
            'neutral': '#ffc107',
            'negative': '#dc3545'
        }
    )
    fig.update_layout(xaxis_title="Date", yaxis_title="Feedback Count")
    st.plotly_chart(fig, use_container_width=True)
    
    # Recent feedback
    st.subheader("🔔 Recent Feedback")
    
    recent_df = filtered_df.sort_values('timestamp', ascending=False).head(10)
    
    for idx, row in recent_df.iterrows():
        sentiment_color = {
            'positive': '🟢',
            'neutral': '🟡',
            'negative': '🔴'
        }
        
        with st.expander(f"{sentiment_color[row['sentiment']]} {row['feedback_id']} - {row['timestamp'].strftime('%Y-%m-%d %H:%M')}"):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.write(f"**Feedback:** {row['original_text']}")
            with col2:
                st.write(f"**Rating:** {row['rating']}/5")
                st.write(f"**Source:** {row['source']}")


def analyze_new_feedback(preprocessor, summarizer):
    """Analyze new feedback page"""
    
    st.header("🔍 Analyze New Feedback")
    
    st.write("Enter customer feedback to get instant analysis:")
    
    # Input
    feedback_text = st.text_area(
        "Customer Feedback",
        height=150,
        placeholder="Enter customer feedback here..."
    )
    
    col1, col2 = st.columns([1, 4])
    
    with col1:
        analyze_button = st.button("🚀 Analyze", type="primary")
    
    if analyze_button and feedback_text:
        with st.spinner("Analyzing feedback..."):
            # Preprocess
            cleaned_text = preprocessor.clean_text(feedback_text)
            
            # Predict sentiment (simple rule-based for demo)
            sentiment, probabilities = predict_sentiment_simple(feedback_text, preprocessor)
            
            # Generate summary
            summary = summarizer.summarize_feedback(
                feedback_text,
                method='extractive',
                length='short'
            )
        
        # Display results
        st.success("✅ Analysis Complete!")
        
        # Sentiment
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(f"### Sentiment")
            sentiment_emoji = {
                'positive': '🟢 Positive',
                'neutral': '🟡 Neutral',
                'negative': '🔴 Negative'
            }
            st.markdown(f"## {sentiment_emoji[sentiment]}")
        
        with col2:
            st.markdown(f"### Confidence")
            confidence = probabilities[sentiment]
            st.markdown(f"## {confidence*100:.1f}%")
        
        with col3:
            st.markdown(f"### Suggested Action")
            actions = {
                'positive': '👍 Share as testimonial',
                'neutral': '📊 Monitor for improvements',
                'negative': '⚠️ Immediate follow-up required'
            }
            st.markdown(f"## {actions[sentiment]}")
        
        st.markdown("---")
        
        # Probability distribution
        st.subheader("Sentiment Probability Distribution")
        
        prob_df = pd.DataFrame({
            'Sentiment': list(probabilities.keys()),
            'Probability': list(probabilities.values())
        })
        
        fig = px.bar(
            prob_df,
            x='Sentiment',
            y='Probability',
            color='Sentiment',
            color_discrete_map={
                'positive': '#28a745',
                'neutral': '#ffc107',
                'negative': '#dc3545'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Summary
        st.subheader("📝 Summary")
        st.info(summary)
        
        # Details
        with st.expander("📋 See detailed analysis"):
            st.write("**Original Text:**")
            st.write(feedback_text)
            st.write(f"\n**Cleaned Text:**")
            st.write(cleaned_text)
            st.write(f"\n**Word Count:** {len(feedback_text.split())}")
            st.write(f"**Character Count:** {len(feedback_text)}")


def show_insights(df):
    """Insights and predictions page"""
    
    st.header("📈 Predictive Insights & Trends")
    
    insights = InsightsGenerator(df)
    
    # Overall sentiment score
    sentiment_score = insights.calculate_sentiment_score()
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric(
            "Sentiment Score",
            f"{sentiment_score['score']:.1f}/100",
            f"{sentiment_score['score'] - 50:.1f} from neutral"
        )
    
    with col2:
        st.metric(
            "Positive Rate",
            f"{sentiment_score['positive_pct']:.1f}%"
        )
    
    with col3:
        st.metric(
            "Negative Rate",
            f"{sentiment_score['negative_pct']:.1f}%"
        )
    
    st.markdown("---")
    
    # Predictions
    st.subheader("🔮 30-Day Predictions")
    
    predictions = insights.predict_satisfaction(periods_ahead=30)
    
    # Plot predictions
    hist = predictions['historical']
    pred = predictions['predictions']
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=hist['date'],
        y=hist['avg_rating'],
        name='Historical',
        mode='lines',
        line=dict(color='#1f77b4', width=2)
    ))
    
    fig.add_trace(go.Scatter(
        x=pred['date'],
        y=pred['predicted_rating'],
        name='Predicted',
        mode='lines',
        line=dict(color='#ff7f0e', width=2, dash='dash')
    ))
    
    fig.update_layout(
        title='Customer Satisfaction Prediction',
        xaxis_title='Date',
        yaxis_title='Average Rating',
        hovermode='x unified'
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Insights summary
    avg_pred = pred['predicted_rating'].mean()
    current_avg = hist['avg_rating'].iloc[-7:].mean()
    
    if avg_pred > current_avg:
        st.success(f"📈 Positive trend: Predicted rating ({avg_pred:.2f}) is higher than current ({current_avg:.2f})")
    elif avg_pred < current_avg:
        st.warning(f"📉 Declining trend: Predicted rating ({avg_pred:.2f}) is lower than current ({current_avg:.2f})")
    else:
        st.info(f"➡️ Stable trend: Predicted rating ({avg_pred:.2f}) similar to current ({current_avg:.2f})")
    
    st.markdown("---")
    
    # Recurring issues
    st.subheader("🔍 Recurring Issues Analysis")
    
    issues = insights.identify_recurring_issues('negative', top_n=10)
    
    if issues['categories']:
        col1, col2 = st.columns([2, 1])
        
        with col1:
            categories_df = pd.DataFrame({
                'Category': list(issues['categories'].keys()),
                'Mentions': list(issues['categories'].values())
            }).sort_values('Mentions', ascending=True)
            
            fig = px.bar(
                categories_df,
                x='Mentions',
                y='Category',
                orientation='h',
                color='Mentions',
                color_continuous_scale='Reds'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.markdown("### Top Issues")
            for category, count in sorted(issues['categories'].items(), 
                                        key=lambda x: x[1], reverse=True)[:5]:
                if count > 0:
                    st.markdown(f"**{category.capitalize()}:** {count} mentions")


def show_reports(df, summarizer):
    """Detailed reports page"""
    
    st.header("📋 Detailed Reports")
    
    # Executive summary
    st.subheader("Executive Summary")
    
    summary = summarizer.generate_executive_summary(df)
    
    st.write(f"**Total Feedback:** {summary['total_feedback']}")
    st.write(f"**Date Range:** {summary['date_range']}")
    if summary['average_rating']:
        st.write(f"**Average Rating:** {summary['average_rating']:.2f}/5.0")
    
    # Sentiment summaries
    for sentiment in ['positive', 'negative', 'neutral']:
        with st.expander(f"{sentiment.capitalize()} Feedback Summary"):
            sent_summary = summary['sentiment_summaries'][sentiment]
            
            st.write(f"**Count:** {sent_summary['count']} ({sent_summary['percentage']:.1f}%)")
            
            if sent_summary['top_themes']:
                st.write(f"**Top Themes:** {', '.join(sent_summary['top_themes'])}")
            
            st.write("\n**Key Points:**")
            for i, point in enumerate(sent_summary['key_points'][:5], 1):
                st.write(f"{i}. {point}")
    
    # Download report
    st.markdown("---")
    
    if st.button("📥 Generate & Download Full Report"):
        with st.spinner("Generating report..."):
            insights = InsightsGenerator(df)
            report_text = insights.generate_report()
        
        st.download_button(
            label="Download Report",
            data=report_text,
            file_name=f"feedback_report_{datetime.now().strftime('%Y%m%d')}.txt",
            mime="text/plain"
        )


def show_settings():
    """Settings page"""
    
    st.header("⚙️ Settings")
    
    st.subheader("Analysis Configuration")
    
    st.slider("Minimum confidence threshold", 0.0, 1.0, 0.7)
    st.slider("Summary length (sentences)", 1, 5, 3)
    
    st.checkbox("Enable real-time analysis", value=True)
    st.checkbox("Show detailed metrics", value=True)
    
    st.markdown("---")
    
    st.subheader("About")
    st.info("""
    **Customer Feedback Analysis System**
    
    This AI-powered system provides:
    - Real-time sentiment analysis
    - Automatic text summarization
    - Predictive insights
    - Trend analysis
    - Recurring issue detection
    
    Built with: Python, BERT, Streamlit
    """)


if __name__ == "__main__":
    main()
