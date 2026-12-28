from crewai import Task

from agents import (
    news_collector,
    article_summarizer,
    key_points_extractor,
    sentiment_analyzer,
    final_reporter
)

collect_news_task = Task(
    description="""
    Analyze the following news articles about {topic}.

    NEWS DATA:
    {articles}

    Identify the important news stories.
    Use only the provided information.
    Do not invent facts, dates or sources.
    """,

    expected_output="A structured analysis of the supplied news articles.",
    agent=news_collector
)

summarize_task = Task(
    description="""
    Summarize each news article.

    Include:
    - Main event
    - Important details
    - Relevant context

    Do not invent information.
    """,

    expected_output="Clear summaries of the news articles.",
    agent=article_summarizer,
    context=[collect_news_task]
)

key_points_task = Task(
    description="""
    Extract the most important key points from the news.

    Keep the points short and informative.
    """,

    expected_output="Important news points.",
    agent=key_points_extractor,
    context=[summarize_task]
)

sentiment_task = Task(
    description="""
    Analyze the sentiment of each news article.

    Classify each as:
    Positive, Negative or Neutral.

    Also explain the sentiment briefly.
    Do not confuse negative news with negative writing tone.
    """,

    expected_output="Sentiment classification for the news articles.",
    agent=sentiment_analyzer,
    context=[summarize_task]
)

final_report_task = Task(
    description="""
    Create the final news dashboard data for topic: {topic}.

    Use the results of all previous tasks and the original news data.

    Return ONLY valid JSON. Do not use Markdown code fences.

    Use exactly this structure:

    {
      "topic": "topic name",
      "overall_summary": "short overall summary",
      "overall_sentiment": "Positive, Negative, Neutral or Mixed",
      "key_points": [
        "important point 1",
        "important point 2"
      ],
      "articles": [
        {
          "title": "article title",
          "source": "publisher name",
          "date": "publication date",
          "url": "original URL",
          "category": "Technology",
          "sentiment": "Positive",
          "summary": "short article summary"
        }
      ]
    }

    Allowed categories:
    Technology, Business, Politics, Sports,
    Science, Health, Entertainment, Other.

    Include every supplied article.
    Keep the original source URLs.
    Never invent missing information.
    If a field is unavailable, use an empty string.
    """,

    expected_output="Valid JSON containing dashboard data and article analysis.",
    agent=final_reporter,
    context=[
        collect_news_task,
        summarize_task,
        key_points_task,
        sentiment_task
    ]
)