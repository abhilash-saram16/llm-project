
import pandas as pd
from langchain_groq import ChatGroq


def generate_business_insights(result_df, api_key, model_name):
    """
    Generate business insights from analyzed customer feedback.
    """

    if result_df is None or result_df.empty:
        return "No customer feedback available for analysis."

    if not api_key:
        raise ValueError("Groq API key is missing.")

    # Calculate feedback statistics
    total = len(result_df)

    sentiment_counts = (
        result_df["sentiment"].value_counts().to_dict()
        if "sentiment" in result_df.columns else {}
    )

    category_counts = (
        result_df["category"].value_counts().to_dict()
        if "category" in result_df.columns else {}
    )

    complaint_count = (
        int(result_df["is_complaint"].sum())
        if "is_complaint" in result_df.columns else 0
    )

    urgency_counts = (
        result_df["urgency"].value_counts().to_dict()
        if "urgency" in result_df.columns else {}
    )

    # Extract customer review samples
    review_column = next(
        (
            col for col in result_df.columns
            if col.lower() in [
                "review", "reviewtext", "feedback",
                "customerfeedback", "text", "comment"
            ]
        ),
        None
    )

    if review_column:
        reviews = result_df[review_column].dropna().astype(str)
        review_samples = "\n".join(
            f"- {review[:500]}" for review in reviews.head(50)
        )
    else:
        review_samples = result_df.head(50).to_string(index=False)

    # Prepare business analysis prompt
    prompt = f"""
You are an expert business intelligence analyst.

Analyze the following customer feedback data.

BUSINESS DATA:

Total customer feedback: {total}

Sentiment distribution:
{sentiment_counts}

Feedback categories:
{category_counts}

Total complaints:
{complaint_count}

Urgency distribution:
{urgency_counts}

CUSTOMER REVIEW SAMPLES:
{review_samples}

Generate a detailed business intelligence report with these sections:

1. Executive Summary
2. Overall Customer Sentiment
3. Major Customer Complaints
4. Product Strengths
5. Frequently Reported Problems
6. Product Improvement Opportunities
7. Customer Satisfaction Analysis
8. Business Recommendations
9. Action Plan for the Business

Use clear headings and bullet points.
Give practical recommendations based on the supplied data.
Do not invent statistics or customer opinions.
"""

    # Initialize Groq model using the supplied API key
    llm = ChatGroq(
        model=model_name,
        temperature=0.3,
        api_key=api_key
    )

    # Generate report
    response = llm.invoke(prompt)

    return response.content
