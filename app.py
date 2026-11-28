from pathlib import Path
import joblib
import numpy as np
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(page_title="Customer Feedback Analyzer", page_icon="📊", layout="centered")
st.title("AI-Powered Customer Feedback Analyzer")
st.write("Enter a customer review or complaint to predict sentiment, complaint type, and priority.")

@st.cache_resource
def load_models():
    sentiment_model = joblib.load(MODEL_DIR / "sentiment_model.pkl")
    complaint_model = joblib.load(MODEL_DIR / "complaint_type_model.pkl")
    priority_model = joblib.load(MODEL_DIR / "priority_model.pkl")
    ann_path = MODEL_DIR / "priority_ann.keras"
    vectorizer_path = MODEL_DIR / "priority_tfidf.pkl"
    encoder_path = MODEL_DIR / "priority_encoder.pkl"
    ann = tf.keras.models.load_model(ann_path) if ann_path.exists() else None
    vectorizer = joblib.load(vectorizer_path) if vectorizer_path.exists() else None
    encoder = joblib.load(encoder_path) if encoder_path.exists() else None
    return sentiment_model, complaint_model, priority_model, ann, vectorizer, encoder

feedback = st.text_area(
    "Customer feedback",
    height=140,
    placeholder="Example: My package arrived late and the product was damaged."
)

if st.button("Analyze Feedback", type="primary", use_container_width=True):
    if not feedback.strip():
        st.warning("Please enter some feedback first.")
    else:
        try:
            with st.spinner("Analyzing feedback..."):
                sentiment_model, complaint_model, priority_model, ann, vectorizer, encoder = load_models()
                sentiment = sentiment_model.predict([feedback])[0]
                complaint = complaint_model.predict([feedback])[0]
                priority_ml = priority_model.predict([feedback])[0]

                priority = priority_ml
                priority_source = "Traditional ML"
                priority_confidence = None
                if ann is not None and vectorizer is not None and encoder is not None:
                    features = vectorizer.transform([feedback]).toarray().astype("float32")
                    probabilities = ann.predict(features, verbose=0)[0]
                    index = int(np.argmax(probabilities))
                    priority = encoder.inverse_transform([index])[0]
                    priority_confidence = float(probabilities[index])
                    priority_source = "ANN"

            st.subheader("Analysis Results")
            c1, c2, c3 = st.columns(3)
            c1.metric("Sentiment", str(sentiment))
            c2.metric("Complaint Type", str(complaint))
            c3.metric("Priority", str(priority))
            if priority_confidence is not None:
                st.caption(f"ANN priority confidence: {priority_confidence:.1%}")
            st.caption(f"Priority prediction source: {priority_source}")
            with st.expander("About these predictions"):
                st.write("These are model predictions based on the training dataset. They can be incorrect; review urgent or sensitive complaints manually.")
        except FileNotFoundError:
            st.error("Trained model files are missing. First run: python train_models.py")
        except Exception as exc:
            st.error(f"Could not analyze this feedback: {exc}")

st.divider()
st.caption("Built with Python, scikit-learn, TF-IDF, TensorFlow/Keras, and Streamlit.")
