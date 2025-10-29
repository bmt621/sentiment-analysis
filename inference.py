import torch
from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig
)

repo_id = "bmt621/gemma-sentiment"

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

def generate_test_prompt(text):
    return (
        f"Analyze the sentiment of the news headline enclosed in square brackets. "
        f"Determine if it is positive, neutral, or negative, and return the answer "
        f"as one of the sentiment labels: 'positive', 'neutral', or 'negative'.\n\n"
        f"[{text}] = "
    )

def predict_single(text, model, tokenizer):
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
    
    
if __name__ == "__main__":
    predict_single("I love this product! It's amazing.", model=model, tokenizer=tokenizer)