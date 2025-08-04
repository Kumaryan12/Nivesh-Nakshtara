import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.nn.functional import softmax
import torch

# Load FinBERT model
model_name = "ProsusAI/finbert"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

def get_sentiment(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    outputs = model(**inputs)
    probs = softmax(outputs.logits, dim=1)
    sentiment_score = torch.argmax(probs).item()  # 0: negative, 1: neutral, 2: positive
    return sentiment_score

# Load news CSV
df = pd.read_csv(r"C:\Users\Aryan\nivesh_nak\data\raw\stock_data.csv")
df['date'] = pd.to_datetime(df['date'])
df['sentiment'] = df['headline'].apply(get_sentiment)

# Save output
df.to_csv(r"C:\Users\Aryan\nivesh_nak\data\processed\news_sentiment", index=False)
print("✅ Sentiment file saved at data/processed/news_sentiment.csv")
