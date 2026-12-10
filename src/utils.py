
import pandas as pd
import re

def generate_business_insights(df):

    # Normalize column names
    df.columns = [
        re.sub(r'[^a-z0-9]', '', str(col).lower())
        for col in df.columns
    ]

    # Possible customer review column names
    review_columns = [
        "review",
        "reviewtext",
        "customerreview",
        "reviews",
        "text",
        "content",
        "reviewbody",
        "feedback",
        "customerfeedback"
    ]

    # Find the review column
    for col in review_columns:
        if col in df.columns:
            df = df.rename(columns={col: "review"})
            return df

    raise ValueError(
        f"Could not identify customer review column. "
        f"Available columns: {list(df.columns)}"
    )
