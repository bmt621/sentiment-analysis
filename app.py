from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from typing import Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Sentiment Analysis API",
    description="API for analyzing sentiment of news headlines using Gemma model",
    version="1.0.0"
)

# Request/Response models
class SentimentRequest(BaseModel):
    text: str = Field(..., description="Text to analyze for sentiment", min_length=1)

class SentimentResponse(BaseModel):
    text: str
    sentiment: str
    confidence: Optional[str] = None

# Global variables for model and tokenizer
model = None
tokenizer = None

def load_model():
    """Load the model and tokenizer on startup"""
    global model, tokenizer
    
    try:
        logger.info("Loading model...")
        repo_id = "Mubarak127/gemma-sentiment"
        
        compute_dtype = torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=False,
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            repo_id,
            device_map="auto",
            quantization_config=bnb_config,
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Error loading model: {str(e)}")
        raise

def generate_test_prompt(text: str) -> str:
    """Generate prompt for sentiment analysis"""
    return (
        f"Analyze the sentiment of the news headline enclosed in square brackets. "
        f"Determine if it is positive, neutral, or negative, and return the answer "
        f"as one of the sentiment labels: 'positive', 'neutral', or 'negative'.\n\n"
        f"[{text}] = "
    )

def predict_sentiment(text: str) -> str:
    """Predict sentiment for given text"""
    prompt = generate_test_prompt(text)
    input_ids = tokenizer(prompt, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **input_ids,
        max_new_tokens=50,
        do_sample=False,
        temperature=0.1,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    
    result = tokenizer.decode(outputs[0], skip_special_tokens=True)
    answer = result.split("=")[-1].lower().strip()
    
    if "positive" in answer:
        return "positive"
    elif "negative" in answer:
        return "negative"
    elif "neutral" in answer:
        return "neutral"
    else:
        return "none"

@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model()

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Sentiment Analysis API",
        "status": "active",
        "endpoints": {
            "predict": "/predict",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None and tokenizer is not None
    }

@app.post("/predict", response_model=SentimentResponse)
async def predict(request: SentimentRequest):
    """
    Predict sentiment for the provided text
    
    - **text**: The text to analyze (required)
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        sentiment = predict_sentiment(request.text)
        
        return SentimentResponse(
            text=request.text,
            sentiment=sentiment
        )
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)