import streamlit as st
import joblib
import re
import nltk
import time
import warnings
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="Syntecxhub Sentiment AI",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main-title {
        font-size: 3rem;
        color: #4F8BF9;
        text-align: center;
        font-family: 'Helvetica', sans-serif;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .sub-title {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 30px;
    }
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: #f0f2f6;
        color: #333;
        text-align: center;
        padding: 10px;
        font-size: 16px;
        font-weight: bold;
        border-top: 1px solid #ddd;
    }
    .stButton>button {
        width: 100%;
        background-color: #4F8BF9;
        color: white;
        font-weight: bold;
        border-radius: 10px;
        height: 50px;
    }
    </style>
    """, unsafe_allow_html=True)

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

ps = PorterStemmer()

# Load Models
@st.cache_resource
def load_models():
    try:
   
        model = joblib.load('sentiment_model.pkl')
        vectorizer = joblib.load('tfidf_vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        return None, None
    except Exception as e:
        return None, None

model, vectorizer = load_models()

def preprocess_text(text):
    text = re.sub('[^a-zA-Z]', ' ', text).lower()
    words = text.split()
    words = [ps.stem(word) for word in words if word not in set(stopwords.words('english'))]
    return ' '.join(words)

# --- SIDEBAR ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/4712/4712038.png", width=100)
    st.title("Internship Details")
    st.info("**Company:** Syntecxhub")
    st.info("**Domain:** Artificial Intelligence")
    st.info("**Task:** Sentiment Analysis Tool")
    st.markdown("---")
    st.write("This tool uses **Machine Learning** to classify text emotion.")

# --- MAIN PAGE CONTENT ---
if model is None:
    st.error("🚨 **Model Error:** The model files are missing or incompatible.")
    st.warning("👉 **Solution:** Run the training script on YOUR computer to fix the version mismatch.")
    st.stop()

# Title Section
st.markdown("<div class='main-title'>🧠 AI Sentiment Analyzer</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Analyze the emotional tone of reviews, tweets, or messages instantly.</div>", unsafe_allow_html=True)

# Input Section 
with st.container():
    st.markdown("### ✍️ Enter Text Below:")
    user_input = st.text_area("Your Text", label_visibility="collapsed", placeholder="Type something like: 'I absolutely loved this movie, it was fantastic!'", height=150)

# Analyze Button
if st.button("🚀 Analyze Sentiment"):
    if user_input.strip():
        with st.spinner("🤖 AI is thinking..."):
            time.sleep(1)
            
            try:
                processed_text = preprocess_text(user_input)
                vectorized_text = vectorizer.transform([processed_text])
                prediction = model.predict(vectorized_text)[0]
                
                # Confidence Score
                try:
                    proba = model.predict_proba(vectorized_text)
                    confidence = max(proba[0]) * 100
                except:
                    confidence = 100.0

                # --- DISPLAY RESULTS ---
                st.markdown("---")
                col1, col2 = st.columns([1, 2])
                
                with col1:
                    if prediction == 1 or prediction == "positive":
                        st.image("https://cdn-icons-png.flaticon.com/512/166/166538.png", width=120)
                    else:
                        st.image("https://cdn-icons-png.flaticon.com/512/166/166527.png", width=120)

                with col2:
                    if prediction == 1 or prediction == "positive":
                        st.success("## **Prediction: POSITIVE** 😊")
                        st.write(f"**Confidence Score:** {confidence:.2f}%")
                        st.progress(int(confidence))
                        st.balloons()
                    else:
                        st.error("## **Prediction: NEGATIVE** 😠")
                        st.write(f"**Confidence Score:** {confidence:.2f}%")
                        st.progress(int(confidence))
            except Exception as e:
                st.error(f"Error during prediction: {e}")
                st.info("💡 Tip: You might need to re-train the model locally.")
                    
    else:
        st.warning("⚠️ Please enter some text first to analyze.")

# --- FOOTER ---
st.write("")
st.write("")
st.write("")
st.markdown("""
    <div class='footer'>
        ✨ Developed with ❤️ by Muneeb | Syntecxhub Intern ✨
    </div>
    """, unsafe_allow_html=True)