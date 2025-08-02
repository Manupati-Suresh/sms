import streamlit as st
import pandas as pd
import numpy as np
import re
import string
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import nltk
from textblob import TextBlob

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

@st.cache_data
def load_data():
    """Load the SMS spam dataset"""
    try:
        df = pd.read_csv('SMSSpamCollection', sep='\t', header=None, names=['label', 'message'])
        return df
    except FileNotFoundError:
        st.error("SMSSpamCollection file not found. Please ensure the dataset is in the same directory.")
        return None

def clean_text(text):
    """Advanced text cleaning"""
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove phone numbers
    text = re.sub(r'\b\d{10,}\b', '', text)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

def preprocess_data(df):
    """Enhanced preprocessing of the SMS data"""
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Convert labels to binary
    df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
    
    # Clean text
    df['cleaned_message'] = df['message'].apply(clean_text)
    
    # Add text features
    df['message_length'] = df['message'].str.len()
    df['word_count'] = df['message'].str.split().str.len()
    df['exclamation_count'] = df['message'].apply(lambda x: x.count('!'))
    df['question_count'] = df['message'].apply(lambda x: x.count('?'))
    df['capital_count'] = df['message'].apply(lambda x: sum(1 for c in x if c.isupper()))
    
    return df

@st.cache_data
def train_models(X_train, y_train, vectorizer_type='tfidf'):
    """Train multiple models"""
    # Vectorize text
    if vectorizer_type == 'tfidf':
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
    else:
        vectorizer = CountVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
    
    X_train_vec = vectorizer.fit_transform(X_train)
    
    # Initialize models
    models = {
        'Naive Bayes': MultinomialNB(),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'SVM': SVC(kernel='linear', random_state=42)
    }
    
    # Train models
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        trained_models[name] = model
    
    return trained_models, vectorizer

def create_wordcloud(text, title):
    """Create word cloud visualization"""
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(title, fontsize=16, fontweight='bold')
    
    return fig

def plot_confusion_matrix(y_true, y_pred, model_name):
    """Create confusion matrix plot"""
    cm = confusion_matrix(y_true, y_pred)
    
    fig = px.imshow(cm, 
                    labels=dict(x="Predicted", y="Actual", color="Count"),
                    x=['Ham', 'Spam'],
                    y=['Ham', 'Spam'],
                    color_continuous_scale='Blues',
                    title=f'Confusion Matrix - {model_name}')
    
    # Add text annotations
    for i in range(len(cm)):
        for j in range(len(cm[0])):
            fig.add_annotation(x=j, y=i, text=str(cm[i][j]), 
                             showarrow=False, font=dict(color="white" if cm[i][j] > cm.max()/2 else "black"))
    
    return fig

def main():
    st.set_page_config(page_title="SMS Spam Classifier", page_icon="📱", layout="wide")
    
    st.title("📱 SMS Spam Classification Dashboard")
    st.markdown("---")
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Data preprocessing
    with st.spinner("Preprocessing data..."):
        df_processed = preprocess_data(df)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "🤖 Model Training", "🔍 Predictions", "📈 Analysis"])
    
    with tab1:
        st.header("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Messages", len(df))
        with col2:
            st.metric("Ham Messages", len(df[df['label'] == 'ham']))
        with col3:
            st.metric("Spam Messages", len(df[df['label'] == 'spam']))
        with col4:
            spam_percentage = (len(df[df['label'] == 'spam']) / len(df)) * 100
            st.metric("Spam Percentage", f"{spam_percentage:.1f}%")
        
        # Distribution plot
        fig = px.pie(df, names='label', title='Distribution of Ham vs Spam Messages')
        st.plotly_chart(fig, use_container_width=True)
        
        # Sample messages
        st.subheader("Sample Messages")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Ham Messages:**")
            ham_samples = df[df['label'] == 'ham']['message'].sample(5).tolist()
            for i, msg in enumerate(ham_samples, 1):
                st.write(f"{i}. {msg[:100]}...")
        
        with col2:
            st.write("**Spam Messages:**")
            spam_samples = df[df['label'] == 'spam']['message'].sample(5).tolist()
            for i, msg in enumerate(spam_samples, 1):
                st.write(f"{i}. {msg[:100]}...")
    
    with tab2:
        st.header("Model Training & Evaluation")
        
        # Model configuration
        col1, col2 = st.columns(2)
        with col1:
            vectorizer_type = st.selectbox("Vectorizer Type", ['tfidf', 'count'])
        with col2:
            test_size = st.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
        
        if st.button("Train Models", type="primary"):
            with st.spinner("Training models..."):
                # Split data
                X = df_processed['cleaned_message']
                y = df_processed['label_num']
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
                
                # Train models
                models, vectorizer = train_models(X_train, y_train, vectorizer_type)
                
                # Store in session state
                st.session_state.models = models
                st.session_state.vectorizer = vectorizer
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                
                # Evaluate models
                results = []
                for name, model in models.items():
                    X_test_vec = vectorizer.transform(X_test)
                    y_pred = model.predict(X_test_vec)
                    accuracy = accuracy_score(y_test, y_pred)
                    results.append({'Model': name, 'Accuracy': accuracy})
                
                results_df = pd.DataFrame(results)
                
                # Display results
                st.subheader("Model Performance")
                fig = px.bar(results_df, x='Model', y='Accuracy', 
                           title='Model Accuracy Comparison',
                           color='Accuracy',
                           color_continuous_scale='viridis')
                st.plotly_chart(fig, use_container_width=True)
                
                # Best model details
                best_model_name = results_df.loc[results_df['Accuracy'].idxmax(), 'Model']
                best_accuracy = results_df['Accuracy'].max()
                
                st.success(f"Best Model: **{best_model_name}** with accuracy: **{best_accuracy:.4f}**")
    
    with tab3:
        st.header("Make Predictions")
        
        if 'models' in st.session_state:
            # Model selection
            selected_model = st.selectbox("Select Model", list(st.session_state.models.keys()))
            
            # Text input
            user_input = st.text_area("Enter SMS message to classify:", 
                                    placeholder="Type your message here...")
            
            if st.button("Classify Message") and user_input:
                # Clean and vectorize input
                cleaned_input = clean_text(user_input)
                input_vec = st.session_state.vectorizer.transform([cleaned_input])
                
                # Make prediction
                model = st.session_state.models[selected_model]
                prediction = model.predict(input_vec)[0]
                probability = model.predict_proba(input_vec)[0]
                
                # Display result
                col1, col2 = st.columns(2)
                with col1:
                    if prediction == 0:
                        st.success("✅ **HAM** (Legitimate Message)")
                    else:
                        st.error("🚨 **SPAM** (Spam Message)")
                
                with col2:
                    st.write("**Confidence:**")
                    st.write(f"Ham: {probability[0]:.3f}")
                    st.write(f"Spam: {probability[1]:.3f}")
                
                # Probability bar chart
                prob_df = pd.DataFrame({
                    'Class': ['Ham', 'Spam'],
                    'Probability': probability
                })
                fig = px.bar(prob_df, x='Class', y='Probability', 
                           title='Prediction Probabilities',
                           color='Probability',
                           color_continuous_scale='RdYlGn_r')
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Please train models first in the 'Model Training' tab.")
    
    with tab4:
        st.header("Data Analysis & Insights")
        
        # Text length analysis
        fig = px.box(df_processed, x='label', y='message_length', 
                    title='Message Length Distribution by Class')
        st.plotly_chart(fig, use_container_width=True)
        
        # Word clouds
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Ham Messages Word Cloud")
            ham_text = ' '.join(df_processed[df_processed['label'] == 'ham']['cleaned_message'])
            if ham_text:
                fig_ham = create_wordcloud(ham_text, "Most Common Words in Ham Messages")
                st.pyplot(fig_ham)
        
        with col2:
            st.subheader("Spam Messages Word Cloud")
            spam_text = ' '.join(df_processed[df_processed['label'] == 'spam']['cleaned_message'])
            if spam_text:
                fig_spam = create_wordcloud(spam_text, "Most Common Words in Spam Messages")
                st.pyplot(fig_spam)
        
        # Feature analysis
        st.subheader("Message Features Analysis")
        features = ['word_count', 'exclamation_count', 'question_count', 'capital_count']
        
        for feature in features:
            fig = px.box(df_processed, x='label', y=feature, 
                        title=f'{feature.replace("_", " ").title()} by Message Type')
            st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()