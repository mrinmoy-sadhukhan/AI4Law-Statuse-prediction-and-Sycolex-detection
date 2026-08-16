from unsloth import FastLanguageModel
import torch
import unsloth
unsloth.models.llama.LlamaModel_fast_forward_inference_custom = None 
model, tokenizer = FastLanguageModel.from_pretrained(
    "models/legal_slm_qwen3_4b_lora",
    load_in_4bit=True,
)

#FastLanguageModel.for_inference(model)

inputs = tokenizer(
    "Hello",
    return_tensors="pt",
).to(model.device)

with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=20,use_cache=True # Let the internal native generation handle caching
    )

print(tokenizer.decode(out[0]))