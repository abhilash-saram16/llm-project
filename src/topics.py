TOPIC_KEYWORDS = {
    "Price & Value": ["price", "expensive", "cheap", "cost", "value", "money"],
    "Product Quality": ["quality", "broken", "defect", "durable", "damage", "material"],
    "Delivery": ["delivery", "shipping", "late", "arrived", "package", "courier"],
    "Customer Support": ["support", "service", "refund", "response", "staff", "help"],
    "Usability & Features": ["easy", "difficult", "feature", "interface", "design", "app", "setup"],
    "Battery & Performance": ["battery", "slow", "fast", "performance", "charge", "speed"],
}

def detect_topic(review):
    text = str(review).lower()
    scores = {topic: sum(word in text for word in words) for topic, words in TOPIC_KEYWORDS.items()}
    best_topic = max(scores, key=scores.get)
    return best_topic if scores[best_topic] > 0 else "Other"
