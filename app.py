import streamlit as st
import pickle

# Load model
model = pickle.load(open("model.pkl","rb"))
vectorizer = pickle.load(open("vectorizer.pkl","rb"))

# Page configuration
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="📰",
    layout="centered"
)

# Header
st.title("📰 Fake News Detection System")
st.markdown("### Detect whether a news headline or article is **Real or Fake**")

st.write("Enter a news headline or article below and click **Check News**.")

# Sidebar
st.sidebar.title("About Project")
st.sidebar.info(
"""
This application detects fake news using Machine Learning.

Model Used:
- TF-IDF Vectorization
- Logistic Regression

Developed for Fake News Detection Project.
"""
)

st.sidebar.write("Example headlines to try:")
st.sidebar.write("- NASA launches new satellite")
st.sidebar.write("- Secret government weather machine discovered")

# Text input
news = st.text_area("Enter News Text")

# Button
if st.button("🔍 Check News"):

    if news.strip() == "":
        st.warning("Please enter some news text")
    else:
        processed_news = (news.lower()+" ")*3
        news_vector = vectorizer.transform([processed_news])

        prediction = model.predict(news_vector)
        prob = model.predict_proba(news_vector)

        fake_prob = prob[0][0]
        real_prob = prob[0][1]

        st.subheader("Result")

        if prediction[0] == 0:
            st.error("⚠️ This news is FAKE")
        else:
            st.success("✅ This news is REAL")

        st.subheader("Confidence Score")

        st.write("Fake Probability:", round(fake_prob*100,2),"%")
        st.progress(int(fake_prob*100))

        st.write("Real Probability:", round(real_prob*100,2),"%")
        st.progress(int(real_prob*100))

# Footer
st.markdown("---")
st.markdown("Developed using Streamlit & Machine Learning")