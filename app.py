import streamlit as st
import pandas as pd
import re
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud, STOPWORDS

# Page Config
st.set_page_config(page_title="X Sentiment Dashboard", layout="wide")
sns.set(style="whitegrid", palette="pastel")

st.title("🟢 Sentiment Analysis Dashboard for X (Twitter) Data")
st.markdown("Upload a dataset of tweets to analyze sentiment trends, hashtags, and mentions with beautiful visualizations.")

# File Upload
uploaded_file = st.file_uploader("📤 Upload CSV", type="csv")

if uploaded_file:
    # Load Data
    df = pd.read_csv(uploaded_file)

    # Preprocess timestamps if available
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"])
    else:
        df["created_at"] = pd.Timestamp.now()  # fallback if no date

    # Clean text
    def clean_text(text):
        text = re.sub(r"http\S+", "", str(text))
        text = re.sub(r"@\w+", "", text)
        text = re.sub(r"#", "", text)
        return text.lower()

    df["clean_text"] = df["text"].apply(clean_text)

    # Sentiment Analysis
    analyzer = SentimentIntensityAnalyzer()

    def get_sentiment(text):
        score = analyzer.polarity_scores(text)
        c = score["compound"]
        if c >= 0.05:
            return "Positive"
        elif c <= -0.05:
            return "Negative"
        else:
            return "Neutral"

    df["sentiment"] = df["clean_text"].apply(get_sentiment)

    # Sidebar filters
    st.sidebar.header("🔎 Filters")

    # Date Range Filter
    min_date = df["created_at"].min().date()
    max_date = df["created_at"].max().date()
    date_range = st.sidebar.date_input(
        "Select date range",
        [min_date, max_date],
        min_value=min_date,
        max_value=max_date
    )

    # Sentiment Filter
    sentiment_options = ["All", "Positive", "Neutral", "Negative"]
    sentiment_choice = st.sidebar.selectbox("Sentiment", sentiment_options)

    # Keyword Filter
    keyword = st.sidebar.text_input("Keyword search (optional)")

    # Apply Filters
    filtered_df = df[
        (df["created_at"].dt.date >= date_range[0]) &
        (df["created_at"].dt.date <= date_range[1])
    ]

    if sentiment_choice != "All":
        filtered_df = filtered_df[filtered_df["sentiment"] == sentiment_choice]

    if keyword:
        filtered_df = filtered_df[filtered_df["clean_text"].str.contains(keyword.lower())]

    # Show filtered results
    st.subheader("📋 Filtered Data")
    st.write(f"Showing {len(filtered_df)} tweets after applying filters.")
    st.dataframe(filtered_df[["created_at", "text", "sentiment"]], use_container_width=True)

    # Sentiment Distribution Charts - SIDE BY SIDE
    st.subheader("📊 Sentiment Distribution")
    col1, col2 = st.columns(2)

    with col1:
        fig1, ax1 = plt.subplots(figsize=(4, 3))
        sns.countplot(x="sentiment", data=filtered_df, order=["Positive", "Neutral", "Negative"], ax=ax1)
        ax1.set_title("Sentiment Counts")
        st.pyplot(fig1)

    with col2:
        counts = filtered_df["sentiment"].value_counts()
        fig2, ax2 = plt.subplots(figsize=(4, 3))
        ax2.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=140,
                colors=["#66bb6a", "#ffcc80", "#ef5350"])
        ax2.set_title("Sentiment Composition")
        st.pyplot(fig2)

    # Sentiment Over Time
    if "created_at" in filtered_df.columns and not filtered_df.empty:
        st.subheader("📆 Sentiment Over Time")
        filtered_df["date"] = filtered_df["created_at"].dt.date
        daily_sentiment = filtered_df.groupby(["date", "sentiment"]).size().unstack().fillna(0)

        if not daily_sentiment.empty:
            fig3, ax3 = plt.subplots(figsize=(10, 4))
            daily_sentiment.plot(ax=ax3, marker="o")
            ax3.set_title("Sentiment Trends Over Time")
            ax3.set_ylabel("Tweet Count")
            st.pyplot(fig3)
        else:
            st.info("No data to plot sentiment trends over time.")

        st.subheader("🕒 Sentiment by Hour of Day")
        filtered_df["hour"] = filtered_df["created_at"].dt.hour
        hourly_sentiment = filtered_df.groupby(["hour", "sentiment"]).size().unstack().fillna(0)

        if not hourly_sentiment.empty:
            fig6, ax6 = plt.subplots(figsize=(10, 4))
            hourly_sentiment.plot(kind="bar", stacked=True, ax=ax6, colormap="Pastel1")
            ax6.set_title("Hourly Sentiment Distribution")
            ax6.set_xlabel("Hour of Day")
            ax6.set_ylabel("Number of Tweets")
            st.pyplot(fig6)
        else:
            st.info("No data to plot hourly sentiment distribution.")
    else:
        st.info("No data to display sentiment over time.")

    # Word Clouds
    st.subheader("☁ Word Clouds")
    stopwords = set(STOPWORDS)

    def make_wordcloud(text, colormap):
        return WordCloud(
            stopwords=stopwords,
            background_color="white",
            colormap=colormap,
            max_words=100,
            width=800,
            height=400,
        ).generate(text)

    pos_text = " ".join(filtered_df[filtered_df["sentiment"] == "Positive"]["clean_text"])
    neg_text = " ".join(filtered_df[filtered_df["sentiment"] == "Negative"]["clean_text"])

    col3, col4 = st.columns(2)

    with col3:
        st.write("🟩 Positive Word Cloud")
        if pos_text.strip():
            fig4, ax4 = plt.subplots()
            ax4.imshow(make_wordcloud(pos_text, "Greens"), interpolation="bilinear")
            ax4.axis("off")
            st.pyplot(fig4)
        else:
            st.warning("No positive tweets to generate word cloud.")

    with col4:
        st.write("🟥 Negative Word Cloud")
        if neg_text.strip():
            fig5, ax5 = plt.subplots()
            ax5.imshow(make_wordcloud(neg_text, "Reds"), interpolation="bilinear")
            ax5.axis("off")
            st.pyplot(fig5)
        else:
            st.warning("No negative tweets to generate word cloud.")

    # Hashtag and Mention Analysis
    st.subheader("🏷 Hashtag & Mention Analysis")

    def extract_hashtags(text):
        return re.findall(r"#(\w+)", text)

    def extract_mentions(text):
        return re.findall(r"@(\w+)", text)

    filtered_df["hashtags"] = filtered_df["text"].apply(extract_hashtags)
    filtered_df["mentions"] = filtered_df["text"].apply(extract_mentions)

    all_hashtags = sum(filtered_df["hashtags"], [])
    all_mentions = sum(filtered_df["mentions"], [])

    hashtag_counts = pd.Series(all_hashtags).value_counts().head(10)
    mention_counts = pd.Series(all_mentions).value_counts().head(10)

    col5, col6 = st.columns(2)

    with col5:
        st.write("🔝 Top Hashtags")
        st.bar_chart(hashtag_counts)

    with col6:
        st.write("🔝 Top Mentions")
        st.bar_chart(mention_counts)

    # Download Results
    st.subheader("📥 Download Labeled Data")
    csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", csv, "sentiment_labeled.csv", "text/csv")