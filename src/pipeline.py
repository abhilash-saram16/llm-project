import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from src.topics import detect_topic

analyzer = SentimentIntensityAnalyzer()

def classify_sentiment(text):
    score = analyzer.polarity_scores(str(text))["compound"]
    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return pd.Series([label, round(score, 3)])

def analyze_feedback(df, selected_column, api_key, model, batch_size):
    data = df.copy()
    data["review"] = data[selected_column].fillna("").astype(str)
    sentiment = data["review"].apply(classify_sentiment)
    data[["sentiment", "sentiment_score"]] = sentiment
    data["is_complaint"] = data["sentiment"].str.lower().eq("negative")
    data["urgency"] = data["sentiment"].apply(
        lambda x: "High" if str(x).lower() == "negative" else "Low"
    )
    data["topic"] = data["review"].apply(detect_topic)
    data["category"] = data["topic"]
    return data
