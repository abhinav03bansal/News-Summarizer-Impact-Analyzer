import streamlit as st
import requests
from bs4 import BeautifulSoup
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.stem import WordNetLemmatizer
from collections import Counter
import re
import json
from datetime import datetime
import time
from textstat import flesch_reading_ease
import pandas as pd

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

class NewsAnalyzer:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def extract_text_from_url(self, url):
        """Extract text content from a news URL"""
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Remove unwanted elements
            for element in soup(["script", "style", "nav", "header", "footer", "aside", 
                                "menu", "advertisement", "ads", "social", "share"]):
                element.decompose()
            
            # Remove elements with common unwanted classes/ids
            unwanted_selectors = [
                'div[class*="nav"]', 'div[class*="menu"]', 'div[class*="header"]',
                'div[class*="footer"]', 'div[class*="sidebar"]', 'div[class*="ad"]',
                'div[class*="social"]', 'div[class*="share"]', 'div[class*="follow"]',
                'div[class*="subscribe"]', 'div[class*="newsletter"]', 'div[class*="topic"]'
            ]
            
            for selector in unwanted_selectors:
                for element in soup.select(selector):
                    element.decompose()
            
            # Extract main content
            article_text = ""
            
            # Try specific article content selectors
            content_selectors = [
                'article p', 'div[class*="article-content"] p', 'div[class*="post-content"] p',
                'div[class*="entry-content"] p', 'div[class*="content"] p', 'main p',
                'section p', '[class*="article-body"] p', '[class*="story-body"] p'
            ]
            
            for selector in content_selectors:
                paragraphs = soup.select(selector)
                if paragraphs and len(paragraphs) > 2:  # Need substantial content
                    article_text = ' '.join([p.get_text().strip() for p in paragraphs 
                                           if len(p.get_text().strip()) > 50])
                    break
            
            # If no paragraphs found, try getting text from article tag
            if not article_text.strip():
                article = soup.find('article')
                if article:
                    article_text = article.get_text()
            
            # Clean the text
            if article_text:
                lines = (line.strip() for line in article_text.splitlines())
                chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
                text = ' '.join(chunk for chunk in chunks if chunk and len(chunk) > 10)
                return text
            else:
                return "Could not extract article content from this URL"
                
        except Exception as e:
            return f"Error extracting text: {str(e)}"
    
    def preprocess_text(self, text):
        """Preprocess text for analysis"""
        # Convert to lowercase and remove special characters
        text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
        
        # Tokenize
        tokens = word_tokenize(text)
        
        # Remove stopwords and lemmatize
        tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                 if token not in self.stop_words and len(token) > 2]
        
        return tokens
    
    def calculate_sentence_scores(self, sentences, word_freq):
        """Calculate scores for sentences based on word frequency"""
        sentence_scores = {}
        
        for i, sentence in enumerate(sentences):
            words = self.preprocess_text(sentence)
            score = 0
            word_count = 0
            
            for word in words:
                if word in word_freq:
                    score += word_freq[word]
                    word_count += 1
            
            if word_count > 0:
                sentence_scores[i] = score / word_count
            else:
                sentence_scores[i] = 0
                
        return sentence_scores
    
    def summarize_text(self, text, num_sentences=3):
        """Create an extractive summary of the text"""
        if not text or len(text.strip()) < 100:
            return "Text too short to summarize effectively."
        
        # Tokenize into sentences
        sentences = sent_tokenize(text)
        
        if len(sentences) <= num_sentences:
            return text
        
        # Calculate word frequency
        words = self.preprocess_text(text)
        word_freq = Counter(words)
        
        # Normalize frequencies
        max_freq = max(word_freq.values())
        word_freq = {word: freq/max_freq for word, freq in word_freq.items()}
        
        # Calculate sentence scores
        sentence_scores = self.calculate_sentence_scores(sentences, word_freq)
        
        # Get top sentences
        top_sentences = sorted(sentence_scores.items(), key=lambda x: x[1], reverse=True)
        top_indices = sorted([idx for idx, score in top_sentences[:num_sentences]])
        
        summary = ' '.join([sentences[idx] for idx in top_indices])
        return summary
    
    def analyze_impact(self, text):
        """Analyze the potential impact, pros, and cons of the news"""
        # Keywords for different categories
        positive_keywords = [
            'benefit', 'improve', 'growth', 'success', 'positive', 'advance', 'progress',
            'opportunity', 'gain', 'increase', 'boost', 'enhance', 'strengthen', 'victory'
        ]
        
        negative_keywords = [
            'decline', 'decrease', 'loss', 'damage', 'harm', 'crisis', 'problem', 'issue',
            'concern', 'risk', 'threat', 'danger', 'conflict', 'controversy', 'scandal'
        ]
        
        economic_keywords = [
            'economy', 'market', 'financial', 'business', 'investment', 'trade', 'industry',
            'employment', 'job', 'gdp', 'inflation', 'recession', 'stock', 'profit'
        ]
        
        social_keywords = [
            'social', 'community', 'public', 'society', 'people', 'population', 'citizen',
            'healthcare', 'education', 'welfare', 'rights', 'justice', 'equality'
        ]
        
        environmental_keywords = [
            'environment', 'climate', 'pollution', 'sustainability', 'green', 'renewable',
            'carbon', 'emission', 'ecological', 'conservation', 'biodiversity'
        ]
        
        text_lower = text.lower()
        words = self.preprocess_text(text)
        
        # Count keyword occurrences
        positive_count = sum(1 for word in positive_keywords if word in text_lower)
        negative_count = sum(1 for word in negative_keywords if word in text_lower)
        economic_count = sum(1 for word in economic_keywords if word in text_lower)
        social_count = sum(1 for word in social_keywords if word in text_lower)
        environmental_count = sum(1 for word in environmental_keywords if word in text_lower)
        
        # Determine overall sentiment and impact areas
        overall_sentiment = "Neutral"
        if positive_count > negative_count + 2:
            overall_sentiment = "Positive"
        elif negative_count > positive_count + 2:
            overall_sentiment = "Negative"
        
        impact_areas = []
        if economic_count > 2:
            impact_areas.append("Economic")
        if social_count > 2:
            impact_areas.append("Social")
        if environmental_count > 2:
            impact_areas.append("Environmental")
        
        if not impact_areas:
            impact_areas = ["General"]
        
        return {
            'sentiment': overall_sentiment,
            'impact_areas': impact_areas,
            'positive_indicators': positive_count,
            'negative_indicators': negative_count,
            'readability_score': flesch_reading_ease(text[:1000]) if len(text) > 100 else 0
        }

class NewsAPIClient:
    def __init__(self):
        # You would need to get API keys for these services
        self.news_api_key = "7e59bf91f1454ffdbedd8e355cbbd11e"  # Get from newsapi.org
        self.gnews_api_key = "151bcef1b8cf382cdbce424331c061c8"  # Get from gnews.io
    
    def get_trending_topics_newsapi(self):
        """Get trending topics from NewsAPI"""
        try:
            url = f"https://newsapi.org/v2/top-headlines?country=us&apiKey={self.news_api_key}&pageSize=10"
            response = requests.get(url)
            
            if response.status_code == 200:
                data = response.json()
                topics = []
                for article in data.get('articles', []):
                    topics.append({
                        'title': article['title'],
                        'description': article['description'],
                        'url': article['url'],
                        'source': article['source']['name'],
                        'published_at': article['publishedAt']
                    })
                return topics
            else:
                return []
        except Exception as e:
            st.error(f"Error fetching from NewsAPI: {str(e)}")
            return []
    
    def get_trending_topics_gnews(self):
        """Get trending topics from GNews API"""
        try:
            url = f"https://gnews.io/api/v4/top-headlines?token={self.gnews_api_key}&lang=en&max=10"
            response = requests.get(url)
            
            if response.status_code == 200:
                data = response.json()
                topics = []
                for article in data.get('articles', []):
                    topics.append({
                        'title': article['title'],
                        'description': article['description'],
                        'url': article['url'],
                        'source': article['source']['name'],
                        'published_at': article['publishedAt']
                    })
                return topics
            else:
                return []
        except Exception as e:
            st.error(f"Error fetching from GNews: {str(e)}")
            return []
    
    def get_mock_trending_topics(self):
        """Get mock trending topics for demonstration"""
        return [
            {
                'title': 'Climate Change Summit Reaches Historic Agreement',
                'description': 'World leaders agree on ambitious climate targets for 2030',
                'url': 'https://example.com/climate-summit',
                'source': 'Global News',
                'published_at': '2024-01-15T10:00:00Z'
            },
            {
                'title': 'AI Revolution in Healthcare Shows Promising Results',
                'description': 'New AI diagnostic tools improve patient outcomes significantly',
                'url': 'https://example.com/ai-healthcare',
                'source': 'Tech Today',
                'published_at': '2024-01-15T09:30:00Z'
            },
            {
                'title': 'Global Economy Shows Signs of Recovery',
                'description': 'Economic indicators point to sustained growth across major markets',
                'url': 'https://example.com/economy-recovery',
                'source': 'Financial Times',
                'published_at': '2024-01-15T08:45:00Z'
            }
            # Add more mock articles as needed
        ]

def search_web_for_topic(query):
    """Search web for additional information on a topic"""
    try:
        # Using DuckDuckGo as a simple search alternative
        search_url = f"https://duckduckgo.com/html/?q={query.replace(' ', '+')}"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        
        response = requests.get(search_url, headers=headers)
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Extract search results
        results = []
        for result in soup.find_all('a', class_='result__url', limit=5):
            if result.get('href'):
                results.append(result['href'])
        
        return results
    except Exception as e:
        st.error(f"Error searching web: {str(e)}")
        return []

def main():
    st.set_page_config(
        page_title="News Summarizer & Analyzer",
        page_icon="📰",
        layout="wide"
    )
    
    st.title("📰 News Summarizer & Impact Analyzer")
    st.markdown("Get trending news with AI-powered summaries and impact analysis")
    
    # Initialize components
    analyzer = NewsAnalyzer()
    news_client = NewsAPIClient()
    
    # Sidebar for configuration
    st.sidebar.header("Configuration")
    summary_length = st.sidebar.slider("Summary Length (sentences)", 2, 10, 3)
    
    # Main content
    tab1, tab2 = st.tabs(["📈 Trending Topics", "🔍 Custom Analysis"])
    
    with tab1:
        st.header("Top 10 Trending News Topics")
        
        if st.button("🔄 Refresh Trending Topics"):
            with st.spinner("Fetching latest trending topics..."):
                # Try to get real trending topics (will use mock data if API keys not available)
                trending_topics = news_client.get_trending_topics_newsapi()
                if not trending_topics:
                    trending_topics = news_client.get_trending_topics_gnews()
                if not trending_topics:
                    trending_topics = news_client.get_mock_trending_topics()
                
                st.session_state.trending_topics = trending_topics
        
        # Display trending topics
        if 'trending_topics' in st.session_state:
            for i, topic in enumerate(st.session_state.trending_topics):
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.subheader(f"{i+1}. {topic['title']}")
                    st.write(f"**Source:** {topic['source']}")
                    st.write(f"**Description:** {topic['description']}")
                    st.write(f"**Published:** {topic['published_at']}")
                
                with col2:
                    if st.button(f"📊 Analyze", key=f"analyze_{i}"):
                        st.session_state.selected_topic = topic
                        st.session_state.show_analysis = True
                
                st.divider()
        else:
            st.info("Click 'Refresh Trending Topics' to load the latest news")
    
    with tab2:
        st.header("Custom News Analysis")
        
        input_method = st.radio("Choose input method:", ["Enter URL", "Paste Text"])
        
        if input_method == "Enter URL":
            url = st.text_input("Enter news article URL:")
            if st.button("Analyze URL") and url:
                with st.spinner("Extracting and analyzing content..."):
                    text_content = analyzer.extract_text_from_url(url)
                    if "Error" not in text_content:
                        st.session_state.analysis_text = text_content
                        st.session_state.show_custom_analysis = True
                    else:
                        st.error(text_content)
        else:
            text_input = st.text_area("Paste news text here:", height=200)
            if st.button("Analyze Text") and text_input:
                st.session_state.analysis_text = text_input
                st.session_state.show_custom_analysis = True
    
    # Display analysis results
    if st.session_state.get('show_analysis') and 'selected_topic' in st.session_state:
        topic = st.session_state.selected_topic
        
        st.header(f"📊 Analysis: {topic['title']}")
        
        with st.spinner("Analyzing article..."):
            # Search for more information
            search_results = search_web_for_topic(topic['title'])
            
            # Extract text from the original URL
            article_text = analyzer.extract_text_from_url(topic['url'])
            
            # If original article extraction failed, try search results
            if "Error" in article_text and search_results:
                for url in search_results[:3]:
                    temp_text = analyzer.extract_text_from_url(url)
                    if "Error" not in temp_text and len(temp_text) > 500:
                        article_text = temp_text
                        break
            
            if "Error" not in article_text and len(article_text) > 100:
                # Generate summary
                summary = analyzer.summarize_text(article_text, summary_length)
                
                # Analyze impact
                impact_analysis = analyzer.analyze_impact(article_text)
                
                # Display results
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.subheader("📝 Summary")
                    st.write(summary)
                    
                    st.subheader("🔍 Full Article Preview")
                    st.text_area("Article content (first 1000 chars):", 
                               article_text[:1000] + "..." if len(article_text) > 1000 else article_text,
                               height=200)
                
                with col2:
                    st.subheader("📈 Impact Analysis")
                    
                    # Sentiment
                    sentiment_color = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}
                    st.write(f"**Sentiment:** {sentiment_color[impact_analysis['sentiment']]} {impact_analysis['sentiment']}")
                    
                    # Impact areas
                    st.write("**Impact Areas:**")
                    for area in impact_analysis['impact_areas']:
                        st.write(f"• {area}")
                    
                    # Indicators
                    st.metric("Positive Indicators", impact_analysis['positive_indicators'])
                    st.metric("Negative Indicators", impact_analysis['negative_indicators'])
                    st.metric("Readability Score", f"{impact_analysis['readability_score']:.1f}")
                    
                # Pros and Cons Analysis
                st.subheader("⚖️ Pros & Cons Analysis")
                
                pros_col, cons_col = st.columns(2)
                
                with pros_col:
                    st.write("**🟢 Potential Positives:**")
                    if impact_analysis['positive_indicators'] > 0:
                        st.write("• Based on positive language indicators in the text")
                        st.write("• May lead to beneficial outcomes for stakeholders")
                        if "Economic" in impact_analysis['impact_areas']:
                            st.write("• Potential economic benefits identified")
                    else:
                        st.write("• Limited positive indicators found in the text")
                
                with cons_col:
                    st.write("**🔴 Potential Concerns:**")
                    if impact_analysis['negative_indicators'] > 0:
                        st.write("• Negative language indicators present")
                        st.write("• May pose challenges or risks")
                        if "Environmental" in impact_analysis['impact_areas']:
                            st.write("• Environmental implications to consider")
                    else:
                        st.write("• Limited negative indicators found in the text")
            
            else:
                st.error("Unable to extract sufficient content for analysis. The URL may be inaccessible or the content may be behind a paywall.")
    
    # Display custom analysis
    if st.session_state.get('show_custom_analysis') and 'analysis_text' in st.session_state:
        text = st.session_state.analysis_text
        
        st.header("📊 Custom Analysis Results")
        
        # Generate summary
        summary = analyzer.summarize_text(text, summary_length)
        
        # Analyze impact
        impact_analysis = analyzer.analyze_impact(text)
        
        # Display results in columns
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("📝 Summary")
            st.write(summary)
        
        with col2:
            st.subheader("📈 Impact Analysis")
            
            # Sentiment
            sentiment_color = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}
            st.write(f"**Sentiment:** {sentiment_color[impact_analysis['sentiment']]} {impact_analysis['sentiment']}")
            
            # Impact areas
            st.write("**Impact Areas:**")
            for area in impact_analysis['impact_areas']:
                st.write(f"• {area}")
            
            # Metrics
            st.metric("Positive Indicators", impact_analysis['positive_indicators'])
            st.metric("Negative Indicators", impact_analysis['negative_indicators'])
            st.metric("Readability Score", f"{impact_analysis['readability_score']:.1f}")

if __name__ == "__main__":
    # Initialize session state
    if 'trending_topics' not in st.session_state:
        st.session_state.trending_topics = []
    if 'show_analysis' not in st.session_state:
        st.session_state.show_analysis = False
    if 'show_custom_analysis' not in st.session_state:
        st.session_state.show_custom_analysis = False
    
    main()