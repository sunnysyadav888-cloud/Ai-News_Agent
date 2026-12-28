import streamlit as st
import requests
import xml.etree.ElementTree as ET
import json
import re

from html.parser import HTMLParser
from urllib.parse import quote

import plotly.express as px
import pandas as pd

from crewai import Crew, Process

from task import (
    collect_news_task,
    summarize_task,
    key_points_task,
    sentiment_task,
    final_report_task
)

from agents import (
    news_collector,
    article_summarizer,
    key_points_extractor,
    sentiment_analyzer,
    final_reporter
)


# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI News Intelligence",
    page_icon="📰",
    layout="wide"
)


# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: white;
}

.main-title {
    font-size: 40px;
    font-weight: 800;
    color: #58a6ff;
}

.subtitle {
    color: #aab4c3;
    font-size: 16px;
}

div[data-testid="stMetric"] {
    background-color: #1c2635;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #34445c;
}

.news-card {
    background-color: #1c2635;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #34445c;
    margin-bottom: 15px;
}

.news-title {
    color: #58a6ff;
    font-size: 20px;
    font-weight: bold;
}

.news-info {
    color: #aab4c3;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HTML TEXT EXTRACTOR ----------------

class TextExtractor(HTMLParser):

    def __init__(self):
        super().__init__()
        self.text = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in ["script", "style", "noscript", "svg"]:
            self.skip_depth += 1

    def handle_endtag(self, tag):
        if tag.lower() in ["script", "style", "noscript", "svg"]:
            self.skip_depth = max(0, self.skip_depth - 1)

    def handle_data(self, data):
        if self.skip_depth == 0:
            text = data.strip()
            if text:
                self.text.append(text)


# ---------------- FETCH ARTICLE TEXT ----------------

def get_article_text(url):

    try:

        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12
        )

        response.raise_for_status()

        parser = TextExtractor()
        parser.feed(response.text)

        article_text = " ".join(parser.text)

        article_text = re.sub(
            r"\s+",
            " ",
            article_text
        )

        return article_text[:3500]

    except requests.RequestException:
        return ""


# ---------------- FETCH NEWS ----------------

def fetch_news(topic):

    rss_url = (
        "https://news.google.com/rss/search?q="
        + quote(topic)
        + "&hl=en-IN&gl=IN&ceid=IN:en"
    )

    try:

        response = requests.get(
            rss_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=20
        )

        response.raise_for_status()

        root = ET.fromstring(response.content)

        articles = []

        for item in root.findall(".//item")[:10]:

            title = item.findtext("title", "No title")
            link = item.findtext("link", "")
            date = item.findtext("pubDate", "Unknown date")

            source_element = item.find("source")

            source = (
                source_element.text
                if source_element is not None
                else "Unknown source"
            )

            article_text = get_article_text(link)

            if not article_text:
                article_text = (
                    "Full article text unavailable. "
                    "Only title and RSS metadata are available."
                )

            articles.append({
                "title": title,
                "source": source,
                "date": date,
                "url": link,
                "text": article_text
            })

        return articles

    except Exception as error:

        st.error(f"News fetching error: {error}")
        return []


# ---------------- RUN AI CREW ----------------

def run_ai_crew(topic, articles):

    article_context = json.dumps(
        articles,
        ensure_ascii=False,
        indent=2
    )

    crew = Crew(

        agents=[
            news_collector,
            article_summarizer,
            key_points_extractor,
            sentiment_analyzer,
            final_reporter
        ],

        tasks=[
            collect_news_task,
            summarize_task,
            key_points_task,
            sentiment_task,
            final_report_task
        ],

        process=Process.sequential,
        verbose=True
    )

    result = crew.kickoff(
        inputs={
            "topic": topic,
            "articles": article_context
        }
    )

    return str(result)


# ---------------- PARSE AI JSON ----------------

def parse_ai_result(result):

    cleaned = result.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*|\s*```$",
        "",
        cleaned
    )

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1:
        raise ValueError("AI did not return valid JSON.")

    return json.loads(cleaned[start:end + 1])


# ---------------- SIDEBAR ----------------

st.sidebar.title("📰 News Intelligence")

st.sidebar.markdown("---")

st.sidebar.subheader("Search Settings")

topic = st.sidebar.text_input(
    "Enter news topic",
    placeholder="e.g. Artificial Intelligence"
)

search_button = st.sidebar.button(
    "🚀 Generate News Report",
    use_container_width=True
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Powered by CrewAI + Gemini + Streamlit"
)


# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">📰 AI News Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Your intelligent news analysis dashboard</div>',
    unsafe_allow_html=True
)

st.markdown("---")


# ---------------- SESSION STATE ----------------

if "dashboard_data" not in st.session_state:
    st.session_state.dashboard_data = None

if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""


# ---------------- SEARCH ACTION ----------------

if search_button:

    if not topic.strip():

        st.warning("Please enter a news topic.")

    else:

        try:

            with st.spinner("🔍 Collecting latest news..."):

                articles = fetch_news(topic.strip())

            if not articles:

                st.warning("No news articles found.")
                st.stop()

            with st.spinner(
                "🤖 AI Agents are analyzing your news..."
            ):

                ai_result = run_ai_crew(
                    topic.strip(),
                    articles
                )

                dashboard_data = parse_ai_result(ai_result)

            st.session_state.dashboard_data = dashboard_data
            st.session_state.last_topic = topic.strip()

            st.success("News dashboard generated successfully!")

        except Exception as error:

            st.error(f"Something went wrong: {error}")


# ---------------- DASHBOARD ----------------

data = st.session_state.dashboard_data

if data:

    articles = data.get("articles", [])

    if not isinstance(articles, list):
        articles = []

    df = pd.DataFrame(articles)

    if df.empty:

        st.warning("AI did not return any article data.")

    else:

        # Fill missing columns

        for column in [
            "title", "source", "date",
            "url", "category", "sentiment", "summary"
        ]:

            if column not in df.columns:
                df[column] = ""

        df = df.fillna("")

        # ---------------- STATISTICS ----------------

        st.subheader("📊 News Overview")

        total_news = len(df)

        total_categories = df["category"].nunique()

        positive = (
            df["sentiment"].str.lower() == "positive"
        ).sum()

        negative = (
            df["sentiment"].str.lower() == "negative"
        ).sum()

        neutral = (
            df["sentiment"].str.lower() == "neutral"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("📰 Total Articles", total_news)

        col2.metric("📂 Categories", total_categories)

        col3.metric("😊 Positive News", int(positive))

        col4.metric("⚖️ Neutral News", int(neutral))

        st.markdown("---")

        # ---------------- SUMMARY ----------------

        st.subheader("🤖 AI News Summary")

        st.info(
            data.get(
                "overall_summary",
                "No overall summary available."
            )
        )

        overall_sentiment = data.get(
            "overall_sentiment",
            "Unknown"
        )

        st.markdown(
            f"**Overall Sentiment:** {overall_sentiment}"
        )

        st.markdown("---")

        # ---------------- FILTER ----------------

        st.subheader("🔎 Filter News")

        categories = sorted([
            category
            for category in df["category"].unique()
            if category
        ])

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:

            selected_category = st.selectbox(
                "Select Category",
                ["All"] + categories
            )

        with filter_col2:

            selected_sentiment = st.selectbox(
                "Select Sentiment",
                ["All", "Positive", "Negative", "Neutral"]
            )

        filtered_df = df.copy()

        if selected_category != "All":

            filtered_df = filtered_df[
                filtered_df["category"] == selected_category
            ]

        if selected_sentiment != "All":

            filtered_df = filtered_df[
                filtered_df["sentiment"].str.lower()
                == selected_sentiment.lower()
            ]

        # ---------------- CHARTS ----------------

        st.subheader("📈 News Analytics")

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:

            category_counts = (
                df["category"]
                .replace("", "Other")
                .value_counts()
                .reset_index()
            )

            category_counts.columns = [
                "Category",
                "Articles"
            ]

            fig_category = px.pie(
                category_counts,
                names="Category",
                values="Articles",
                hole=0.55,
                title="News by Category"
            )

            st.plotly_chart(
                fig_category,
                use_container_width=True
            )

        with chart_col2:

            sentiment_counts = (
                df["sentiment"]
                .str.title()
                .replace("", "Unknown")
                .value_counts()
                .reset_index()
            )

            sentiment_counts.columns = [
                "Sentiment",
                "Articles"
            ]

            fig_sentiment = px.bar(
                sentiment_counts,
                x="Sentiment",
                y="Articles",
                color="Sentiment",
                title="Sentiment Distribution"
            )

            st.plotly_chart(
                fig_sentiment,
                use_container_width=True
            )

        st.markdown("---")

        # ---------------- KEY POINTS ----------------

        st.subheader("💡 Important Key Points")

        key_points = data.get("key_points", [])

        if key_points:

            for point in key_points:
                st.markdown(f"- {point}")

        else:

            st.write("No key points available.")

        st.markdown("---")

        # ---------------- LATEST NEWS ----------------

        st.subheader("🌍 Latest News Articles")

        st.caption(
            f"Showing {len(filtered_df)} matching articles"
        )

        for _, row in filtered_df.iterrows():

            with st.container(border=True):

                st.markdown(
                    f"### {row['title']}"
                )

                st.caption(
                    f"📰 {row['source']} | "
                    f"📅 {row['date']}"
                )

                st.write(row["summary"])

                tag_col1, tag_col2 = st.columns(2)

                tag_col1.markdown(
                    f"**Category:** {row['category']}"
                )

                tag_col2.markdown(
                    f"**Sentiment:** {row['sentiment']}"
                )

                if row["url"].startswith("https://") or row["url"].startswith("http://"):

                    st.markdown(
                        f"[Read Original Article]({row['url']})"
                    )

        st.markdown("---")

        # ---------------- DOWNLOAD REPORT ----------------

        st.subheader("📥 Download News Report")

        report_json = json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        )

        st.download_button(
            label="Download JSON Report",
            data=report_json,
            file_name="ai_news_report.json",
            mime="application/json"
        )

else:

    st.markdown("## 👋 Welcome to your AI News Dashboard")

    st.write(
        "Enter a news topic from the sidebar and click "
        "'Generate News Report' to start."
    )

    st.info(
        "Your AI agents will collect, summarize and analyze news."
    )