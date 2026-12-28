import os
from dotenv import load_dotenv
from crewai import Agent, LLM

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")
model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

if not api_key:
    raise ValueError("GEMINI_API_KEY .env file mein missing hai.")

llm = LLM(
    model=f"gemini/{model_name}",
    api_key=api_key,
    temperature=0.2
)

news_collector = Agent(
    role="News Collector",
    goal="Analyze collected news and identify relevant information.",
    backstory="You are an expert news researcher.",
    llm=llm,
    verbose=True
)

article_summarizer = Agent(
    role="Article Summarizer",
    goal="Create accurate and easy-to-understand news summaries.",
    backstory="You are an experienced news summarizer.",
    llm=llm,
    verbose=True
)

key_points_extractor = Agent(
    role="Key Points Extractor",
    goal="Extract important facts from news articles.",
    backstory="You identify the most important information.",
    llm=llm,
    verbose=True
)

sentiment_analyzer = Agent(
    role="Sentiment Analyzer",
    goal="Analyze news sentiment accurately.",
    backstory="You analyze news objectively.",
    llm=llm,
    verbose=True
)

final_reporter = Agent(
    role="Final News Reporter",
    goal="Create structured news analysis in JSON format.",
    backstory="You are a professional news intelligence reporter.",
    llm=llm,
    verbose=True
)