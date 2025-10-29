# Sentiment Analysis API

A fine-tuned Gemma-7B model for sentiment analysis of news headlines, deployed as a FastAPI application.

## Overview

This project fine-tunes Google's Gemma-7B model to classify sentiment in news headlines as positive, neutral, or negative. The model is quantized using 4-bit precision for efficient inference and deployed via a REST API.

## Project Structure

```
sentiment-analysis/
├── app.py                                              # FastAPI application
├── inference.py                                        # Model inference script
├── fine-tune-gemma-7b-for-sentiment-analysis.ipynb   # Fine-tuning notebook
├── requirement.txt                                     # Dependencies
└── README.md                                          # This file
```

## Fine-Tuning

The model was fine-tuned on sentiment analysis tasks. To understand the fine-tuning process, refer to `fine-tune-gemma-7b-for-sentiment-analysis.ipynb` which details:
- Dataset preparation
- Training configuration
- Model optimization using QLoRA

## Setup

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)
- 16GB+ RAM

### Installation

```bash
# Clone the repository
git clone https://github.com/bmt621/sentiment-analysis.git
cd sentiment-analysis

# Install dependencies
pip install -r requirement.txt
```

## Usage

### Running Inference

```python
from inference import predict_single, model, tokenizer

result = predict_single("I love this product! It's amazing.", model, tokenizer)
print(result)  # Output: positive
```

### Running the API

```bash
# Start the FastAPI server
python app.py
```

The API will be available at `http://localhost:8000`

### API Endpoints

- **GET** `/` - API information
- **GET** `/health` - Health check
- **POST** `/predict` - Sentiment prediction

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"text": "The economy is showing strong growth"}'
```

### Example Response

```json
{
  "text": "The economy is showing strong growth",
  "sentiment": "positive"
}
```

## Interactive Documentation

Visit `http://localhost:8000/docs` for Swagger UI documentation with interactive API testing.

## Model Details

- **Base Model**: Gemma-7B
- **Fine-tuned Model**: [bmt621/gemma-sentiment](https://huggingface.co/bm621/gemma-sentiment/tree/main)
- **Quantization**: 4-bit (NF4)
- **Task**: Sentiment Classification (positive, neutral, negative)

## License

This project uses the Gemma model, which is subject to Google's terms of use.
