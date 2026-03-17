import openai
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv
from fastapi.responses import JSONResponse
import json

load_dotenv()

openai.api_key = os.getenv("openai_api_key")

class Items(BaseModel):
    text: str

class Sentiment(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    confidence: float = Field(..., ge=0, le=1)
    text: str

app = FastAPI()

def get_sentiment(text: str) -> Sentiment:
    response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": "You are a sentiment analysis model. You will be given a text and you will need to analyze the sentiment of the text."},
            {"role": "user", "content": f"Analyze the sentiment of the following text: {text} and return the sentiment, confidence, and text in a JSON format. The sentiment should be one of the following: positive, negative, neutral. The confidence should be a number between 0 and 1. The text should be the original text. Return ONLY a JSON object with no extra text, no markdown, no backticks"}
        ]
    )
    content = response.choices[0].message.content
    parsed = json.loads(content)
    return Sentiment(**parsed)


@app.get("/")
def welcome():
    return {"message": "Welcome to the API, this is a sentiment analysis API"}

@app.post("/analyze", response_model=Sentiment)
def analyze(item: Items):
    try:
        if len(item.text) < 50:
            raise HTTPException(status_code=400, detail="Text must be less than 50 characters")
        sentiment = get_sentiment(item.text)
        return sentiment
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

