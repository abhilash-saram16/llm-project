# AI-Powered Customer Feedback & Product Intelligence System

A beginner-friendly Streamlit application that analyses customer reviews and turns them into product insights.

## Features
- Upload customer feedback as CSV
- Sentiment classification: Positive, Negative, Neutral
- Sentiment score from VADER
- Rule-based topic detection (price, quality, delivery, support, usability, battery/performance)
- Product improvement recommendations
- Interactive charts and CSV export

## 1. Requirements
- Python 3.10 or newer
- Internet connection for installing packages

## 2. Setup on Windows
Open Command Prompt in this project folder:

```bash
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Run the application

```bash
streamlit run app.py
```

Streamlit will show a local URL, usually http://localhost:8501.

## 4. Input CSV format
The required column is `review`. Optional columns such as `product`, `rating`, and `date` are preserved.

```csv
review,product,rating,date
"Battery life is excellent",Phone,5,2026-11-01
"Delivery was late",Phone,2,2026-11-02
```

If your text column has another name, rename it to `review` before uploading.

## 5. Project structure

```text
customer_feedback_intelligence/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   └── sample_feedback.csv
└── src/
    ├── __init__.py
    ├── pipeline.py
    ├── topics.py
    ├── insights.py
    └── utils.py
```

## 6. How it works
1. Streamlit reads the uploaded CSV.
2. `validate_feedback()` checks the required review column.
3. VADER estimates sentiment polarity.
4. Keyword rules assign each review to a topic.
5. The insights module calculates negative-review share per topic.
6. The dashboard displays metrics, charts, recommendations, and a downloadable CSV.

## 7. Important limitations
This is a working starter implementation, not a production-grade AI system:
- VADER is a general-purpose sentiment baseline and can misunderstand sarcasm, mixed opinions, and domain-specific language.
- Topic assignment uses keywords, so a review can mention multiple aspects but currently receives only one topic.
- Recommendations are generated from simple rules, not a large language model.
- Review results should be checked by a human before business decisions.

## 8. Suggested next upgrades
- Add aspect-based sentiment so one review can have different sentiment for price, quality, and delivery.
- Add multilingual sentiment for Telugu/Hindi/English.
- Add LLM-generated summaries with a securely stored API key.
- Add database storage, authentication, tests, and deployment.
