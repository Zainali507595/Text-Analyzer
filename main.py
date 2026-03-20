"""
AI Text Analyzer Backend - FastAPI server with Ollama (free local AI)
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests

app = FastAPI()

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ollama settings
OLLAMA_BASE_URL = "http://localhost:11434"
MODEL_NAME = "llama3.2"

class AnalysisRequest(BaseModel):
    text: str
    analysis_type: str  # "sentiment", "summarize", "keywords", "tone"

@app.get("/")
async def root():
    return {"message": "AI Text Analyzer API is running", "status": "online", "model": MODEL_NAME}

def analyze_with_ollama(prompt: str) -> str:
    """Send prompt to Ollama and get response"""
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/chat",
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 500
            }
        },
        timeout=120
    )

    if response.status_code != 200:
        raise Exception(f"Ollama error: {response.text}")

    data = response.json()
    return data["message"]["content"]

def analyze_sentiment(text: str) -> dict:
    """Analyze sentiment of text"""
    prompt = f"""Analyze the sentiment of the following text and provide:
1. Overall sentiment (Positive/Negative/Neutral)
2. Confidence score (0-100%)
3. Brief explanation

Text: {text}

Respond in this format:
**Sentiment:** [Positive/Negative/Neutral]
**Confidence:** [XX]%
**Explanation:** [your explanation]"""

    result = analyze_with_ollama(prompt)
    return {"result": result}

def summarize_text(text: str) -> dict:
    """Summarize the given text"""
    prompt = f"""Create a comprehensive summary of the following text. Include the main points and key takeaways. Be concise but thorough.

Text: {text}

Summary:"""

    result = analyze_with_ollama(prompt)
    return {"result": result}

def extract_keywords(text: str) -> dict:
    """Extract keywords from text"""
    prompt = f"""Extract the top 10-15 most important keywords and key phrases from the following text. Present them as a bulleted list.

Text: {text}

Keywords:"""

    result = analyze_with_ollama(prompt)
    return {"result": result}

def analyze_tone(text: str) -> dict:
    """Analyze the tone of text"""
    prompt = f"""Analyze the tone of this text and provide:
1. Primary tone (e.g., formal, casual, enthusiastic, critical, humorous, etc.)
2. Emotional quality
3. Writing style observations

Text: {text}

Tone Analysis:"""

    result = analyze_with_ollama(prompt)
    return {"result": result}

@app.post("/analyze")
async def analyze_text(request: AnalysisRequest):
    """Analyze text based on selected analysis type"""
    try:
        if not request.text.strip():
            raise HTTPException(status_code=400, detail="Please provide text to analyze")

        if request.analysis_type == "sentiment":
            result = analyze_sentiment(request.text)
        elif request.analysis_type == "summarize":
            result = summarize_text(request.text)
        elif request.analysis_type == "keywords":
            result = extract_keywords(request.text)
        elif request.analysis_type == "tone":
            result = analyze_tone(request.text)
        else:
            raise HTTPException(status_code=400, detail="Invalid analysis type")

        return {
            "result": result["result"],
            "type": request.analysis_type,
            "status": "success"
        }

    except requests.exceptions.ConnectionError:
        raise HTTPException(
            status_code=503,
            detail="Cannot connect to Ollama. Please make sure Ollama is running (ollama serve)"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)