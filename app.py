import os
import re
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.pipeline import analyze_feedback
from src.insights import generate_business_insights


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Customer Feedback System",
    page_icon="💬",
    layout="wide",
)

st.title("💬 AI-Powered Customer Feedback & Product Intelligence System")
st.caption(
    "Analyze customer opinions, detect complaints, and discover product "
    "improvement opportunities with Groq AI."
)


# ---------------------------------------------------------
# Robust feedback-column detection
# ---------------------------------------------------------
def normalize_column_name(column_name: str) -> str:
    """Normalize a column name for matching (Review Text -> reviewtext)."""
    return re.sub(r"[^a-z0-9]", "", str(column_name).strip().lower())


def find_feedback_column(df: pd.DataFrame):
    """Find common customer-feedback column names, including Amazon formats."""
    if df is None or df.empty or len(df.columns) == 0:
        return None

    # Exact normalized aliases. Amazon datasets commonly use reviewText.
    aliases = [
        "review", "reviewtext", "reviews", "customerreview",
        "customerreviews", "customerfeedback", "feedback",
        "reviewbody", "body", "text", "content", "comment",
        "comments", "message", "verifiedreviews", "reviewdescription",
    ]

    normalized_columns = {
        normalize_column_name(column): column for column in df.columns
    }

    for alias in aliases:
        if alias in normalized_columns:
            return normalized_columns[alias]

    # Fallback: choose the text column with the most non-empty values and
    # a sufficiently high average text length. Avoid selecting IDs/ratings.
    text_columns = df.select_dtypes(include=["object", "string"]).columns.tolist()
    if not text_columns:
        return None

    scored_columns = []
    for column in text_columns:
        values = df[column].dropna().astype(str).str.strip()
        values = values[values.ne("")]
        if values.empty:
            continue
        average_length = values.str.len().mean()
        non_empty_ratio = len(values) / max(len(df), 1)
        # Review text tends to be longer than names, IDs, and short labels.
        score = (average_length * 0.7) + (non_empty_ratio * 10)
        scored_columns.append((score, column))

    if not scored_columns:
        return None
    return max(scored_columns, key=lambda item: item[0])[1]


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    """Read CSV/Excel files with common CSV encoding fallbacks."""
    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        # Reset the stream before each attempt.
        last_error = None
        for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
            try:
                uploaded_file.seek(0)
                return pd.read_csv(uploaded_file, encoding=encoding, low_memory=False)
            except UnicodeDecodeError as exc:
                last_error = exc
        raise ValueError(f"Could not decode this CSV file: {last_error}")

    if filename.endswith((".xlsx", ".xls")):
        uploaded_file.seek(0)
        return pd.read_excel(uploaded_file)

    raise ValueError("Unsupported file type. Please upload CSV or Excel.")


# ---------------------------------------------------------
# Sidebar configuration
# ---------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get an API key from https://console.groq.com/keys",
    )
    model = st.text_input(
        "Groq model",
        value=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    )
    batch_size = st.slider(
        "Feedbacks per AI request",
        min_value=1,
        max_value=20,
        value=10,
    )
    st.info(
        "Your API key is used only for requests made by this app. "
        "Do not upload it to GitHub."
    )


# ---------------------------------------------------------
# Upload and input validation
# ---------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload customer feedback (CSV or Excel)",
    type=["csv", "xlsx", "xls"],
)

if uploaded_file is not None:
    try:
        raw_df = read_uploaded_file(uploaded_file)

        if raw_df.empty:
            st.error("The uploaded file has no rows. Please upload a file with customer reviews.")
            st.stop()

        # Remove completely blank columns, but keep original column names.
        raw_df = raw_df.dropna(axis=1, how="all")
        if len(raw_df.columns) == 0:
            st.error("No usable columns were found in the uploaded file.")
            st.stop()

        st.subheader("1. Preview uploaded data")
        st.dataframe(raw_df.head(10), use_container_width=True)

        detected_column = find_feedback_column(raw_df)
        choices = list(raw_df.columns)

        if detected_column is not None:
            default_index = choices.index(detected_column)
            st.success(f"Detected customer feedback column: **{detected_column}**")
        else:
            default_index = 0
            st.warning(
                "We could not automatically identify the review column. "
                "Please select the column containing customer review text below."
            )

        selected_column = st.selectbox(
            "Select the column containing customer feedback",
            choices,
            index=default_index,
            help=(
                "Choose the column containing full customer comments/reviews. "
                "For Amazon datasets this may be reviewText, review_body, or review."
            ),
        )

        usable_reviews = raw_df[selected_column].fillna("").astype(str).str.strip()
        usable_count = int(usable_reviews.ne("").sum())
        st.caption(f"Usable reviews found: {usable_count:,} / {len(raw_df):,}")

        if st.button(
            "🚀 Analyze customer feedback",
            type="primary",
            use_container_width=True,
        ):
            if not api_key.strip():
                st.error("Enter your Groq API key in the sidebar before starting analysis.")
            elif usable_count == 0:
                st.error(
                    "The selected column contains no usable review text. "
                    "Please select another column."
                )
            else:
                # Remove rows with blank reviews before sending data to the LLM.
                analysis_input = raw_df.loc[usable_reviews.ne("")].copy().reset_index(drop=True)

                with st.spinner("Groq AI is analyzing your customer feedback..."):
                    try:
                        result_df = analyze_feedback(
                            analysis_input,
                            selected_column,
                            api_key.strip(),
                            model.strip(),
                            batch_size,
                        )
                        st.session_state["analysis_result"] = result_df
                        st.session_state["feedback_column"] = selected_column
                        st.session_state["groq_model"] = model.strip()
                        st.session_state.pop("business_report", None)
                        st.success(f"Successfully analyzed {len(result_df):,} customer reviews.")
                    except Exception as exc:
                        st.error(f"Analysis failed: {exc}")

    except Exception as exc:
        st.error(f"Could not read the uploaded file: {exc}")


# ---------------------------------------------------------
# Analysis results
# ---------------------------------------------------------
if "analysis_result" in st.session_state:
    result_df = st.session_state["analysis_result"]

    if result_df.empty:
        st.warning("There are no analyzed reviews to display.")
        st.stop()

    st.divider()
    st.subheader("2. Analysis results")

    total = len(result_df)
    positive = int((result_df["sentiment"] == "Positive").sum())
    negative = int((result_df["sentiment"] == "Negative").sum())
    neutral = int((result_df["sentiment"] == "Neutral").sum())
    complaints = int(result_df["is_complaint"].sum())
    urgent = int((result_df["urgency"] == "High").sum())

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total feedback", f"{total:,}")
    c2.metric("Positive", f"{positive:,}")
    c3.metric("Negative", f"{negative:,}")
    c4.metric("Complaints", f"{complaints:,}")
    c5.metric("High urgency", f"{urgent:,}")

    left, right = st.columns(2)
    with left:
        sentiment_counts = (
            result_df["sentiment"]
            .value_counts()
            .rename_axis("Sentiment")
            .reset_index(name="Count")
        )
        fig = px.pie(
            sentiment_counts,
            names="Sentiment",
            values="Count",
            title="Sentiment distribution",
            hole=0.4,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        category_counts = result_df["category"].value_counts().reset_index()
        category_counts.columns = ["Category", "Count"]
        fig = px.bar(
            category_counts,
            x="Category",
            y="Count",
            title="Feedback by category",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("3. Detailed feedback analysis")
    filters = st.multiselect(
        "Filter by sentiment",
        ["Positive", "Negative", "Neutral"],
        default=["Positive", "Negative", "Neutral"],
    )
    filtered_df = result_df[result_df["sentiment"].isin(filters)]
    st.dataframe(filtered_df, use_container_width=True, height=360)

    st.download_button(
        "⬇️ Download analyzed feedback (CSV)",
        data=result_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="analyzed_customer_feedback.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.subheader("4. AI business insights and recommendations")
    if st.button("Generate AI business report", use_container_width=True):
        with st.spinner("Generating business insights with Groq..."):
            try:
                report = generate_business_insights(
                    result_df,
                    api_key,
                    st.session_state.get(
                        "groq_model", "openai/gpt-oss-120b"
                    ),
                )
                st.session_state["business_report"] = report
            except Exception as exc:
                st.error(f"Could not generate the report: {exc}")

    if st.session_state.get("business_report"):
        st.markdown(st.session_state["business_report"])

else:
    st.info(
        "Upload a CSV or Excel file to begin. The app automatically detects "
        "common review column names such as review, reviewText, feedback, "
        "comment, text, and content."
    )
    sample_path = Path(__file__).parent / "data" / "sample_feedback.csv"
    if sample_path.exists():
        with open(sample_path, "rb") as sample_file:
            st.download_button(
                "Download sample feedback CSV",
                sample_file,
                "sample_feedback.csv",
                "text/csv",
            )
