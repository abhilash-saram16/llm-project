# """
# Groq-only LLM engine for the AI-Powered Customer Feedback & Product
# Intelligence System.

# Install:
#     pip install groq

# Configure your key in .streamlit/secrets.toml:
#     GROQ_API_KEY = "your_groq_api_key"

# Example:
#     from src.llm_engine import predict_feedback

#     result = predict_feedback(
#         "The battery drains quickly and delivery was late."
#     )
#     print(result)
# """

# import json
# import os
# import re
# from typing import Any, Dict

# DEFAULT_MODEL = "llama-3.3-70b-versatile"


# def _get_api_key() -> str:
#     """Read the Groq key from environment variables or Streamlit secrets."""
#     api_key = os.getenv("GROQ_API_KEY")

#     if not api_key:
#         try:
#             import streamlit as st
#             api_key = st.secrets.get("GROQ_API_KEY", "")
#         except Exception:
#             api_key = ""

#     if not api_key:
#         raise ValueError(
#             "GROQ_API_KEY is missing. Add it to environment variables "
#             "or .streamlit/secrets.toml."
#         )

#     return str(api_key).strip()


# def _parse_json(response_text: str) -> Dict[str, Any]:
#     """Parse the JSON returned by Groq, including if it has code fences."""
#     cleaned = response_text.strip()
#     cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
#     cleaned = re.sub(r"\s*```$", "", cleaned)

#     try:
#         result = json.loads(cleaned)
#     except json.JSONDecodeError:
#         match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
#         if not match:
#             raise ValueError("Groq did not return a valid JSON response.")
#         result = json.loads(match.group(0))

#     if not isinstance(result, dict):
#         raise ValueError("Expected a JSON object from Groq.")

#     return result


# def predict_feedback(review: str, model: str = DEFAULT_MODEL) -> Dict[str, Any]:
#     """
#     Analyze one customer review using Groq.

#     Returns sentiment, category, complaint, urgency, summary,
#     product_improvement, and confidence.
#     """
#     if not isinstance(review, str) or not review.strip():
#         raise ValueError("Please provide a non-empty customer review.")

#     try:
#         from groq import Groq
#     except ImportError as exc:
#         raise ImportError("Install the Groq package: pip install groq") from exc

#     instructions = """
# You are a customer-feedback analyst.
# Analyze the customer review and return ONLY one valid JSON object.
# Do not invent details. Use these exact keys:
# {
#   "sentiment": "Positive, Negative, or Neutral",
#   "category": "Product Quality, Price & Value, Delivery, Customer Support, Usability & Features, Battery & Performance, or Other",
#   "complaint": "Main complaint, or None",
#   "urgency": "Low, Medium, or High",
#   "summary": "One-sentence summary of the review",
#   "product_improvement": "A practical product improvement suggestion",
#   "confidence": 0.0
# }
# The confidence must be a number between 0 and 1.
# Do not include Markdown or text outside the JSON.
# """

#     client = Groq(api_key=_get_api_key())
#     response = client.chat.completions.create(
#         model=model,
#         messages=[
#             {"role": "system", "content": instructions},
#             {
#                 "role": "user",
#                 "content": f"Analyze this customer review:\n{review.strip()}",
#             },
#         ],
#         temperature=0.1,
#         response_format={"type": "json_object"},
#     )

#     response_text = response.choices[0].message.content or ""
#     result = _parse_json(response_text)

#     # Fill missing fields so the Streamlit app receives a consistent structure.
#     result.setdefault("sentiment", "Neutral")
#     result.setdefault("category", "Other")
#     result.setdefault("complaint", "None")
#     result.setdefault("urgency", "Low")
#     result.setdefault("summary", "")
#     result.setdefault("product_improvement", "")
#     result.setdefault("confidence", 0.0)

#     result["sentiment"] = str(result["sentiment"]).title()
#     if result["sentiment"] not in {"Positive", "Negative", "Neutral"}:
#         result["sentiment"] = "Neutral"

#     result["urgency"] = str(result["urgency"]).title()
#     if result["urgency"] not in {"Low", "Medium", "High"}:
#         result["urgency"] = "Low"

#     try:
#         result["confidence"] = max(0.0, min(1.0, float(result["confidence"])))
#     except (TypeError, ValueError):
#         result["confidence"] = 0.0

#     result["provider"] = "Groq"
#     result["model"] = model
#     return result


# def predict_feedback_batch(reviews, model: str = DEFAULT_MODEL):
#     """Analyze multiple reviews using Groq, returning a list of dictionaries."""
#     return [predict_feedback(review, model=model) for review in reviews]



import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in .env file")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.3,
    api_key=GROQ_API_KEY
)
