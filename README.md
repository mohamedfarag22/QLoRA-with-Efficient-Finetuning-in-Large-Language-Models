# QLoRA: Efficient Fine-Tuning of Large Language Models

Parameter-efficient fine-tuning of [**`facebook/opt-6.7b`**](https://huggingface.co/facebook/opt-6.7b) using **QLoRA** (4-bit NormalFloat quantization + Low-Rank Adaptation) on the [`Abirate/english_quotes`](https://huggingface.co/datasets/Abirate/english_quotes) dataset. By combining 4-bit double quantization (`bitsandbytes`) with LoRA adapters (`peft`), a 6.7B-parameter decoder LLM is fine-tuned on a single consumer/Colab GPU at a fraction of the memory required for full fine-tuning.

- **Published LoRA Adapter on Hugging Face:** [`mohadfarag1/opt-6.7b-lora`](https://huggingface.co/mohadfarag1/opt-6.7b-lora)

---

## Key Techniques

- **4-Bit NF4 Quantization (`BitsAndBytesConfig`):** Loads `facebook/opt-6.7b` in 4-bit NormalFloat (`nf4`) precision with double quantization enabled and `torch.bfloat16` compute dtype.
- **Gradient Checkpointing & k-bit Preparation:** Uses `prepare_model_for_kbit_training` and gradient checkpointing to minimize VRAM usage.
- **LoRA Adapters (`PEFT`):** Trains lightweight low-rank adapter matrices while keeping base model weights frozen.
- **Hub Integration:** Pushes trained adapters directly to Hugging Face Hub and reloads them with `PeftModel` for inference.

---

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── qlora_opt_6_7b_finetuning.ipynb   # End-to-end QLoRA training & inference notebook
└── docs/
    └── QLoRA.docx                        # Conceptual notes & reference documentation
```

---

## Quick Start

### 1. Install Dependencies

> A CUDA-enabled GPU (e.g., NVIDIA T4 / A100 on Google Colab or local workstation) is required for `bitsandbytes` 4-bit training.

```bash
pip install -r requirements.txt
```

### 2. Run Fine-Tuning

Open [`notebooks/qlora_opt_6_7b_finetuning.ipynb`](notebooks/qlora_opt_6_7b_finetuning.ipynb) in Jupyter or Google Colab and execute the cells sequentially to:

1. Load `facebook/opt-6.7b` with 4-bit NF4 quantization.
2. Prepare the model for k-bit training and attach LoRA adapters.
3. Tokenize and train on `Abirate/english_quotes` using Hugging Face `Trainer`.
4. Authenticate with Hugging Face Hub and push the adapter weights.

### 3. Run Inference with the Published Adapter

```python
import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

peft_model_id = "mohadfarag1/opt-6.7b-lora"
config = PeftConfig.from_pretrained(peft_model_id)

base_model = AutoModelForCausalLM.from_pretrained(
    config.base_model_name_or_path,
    load_in_8bit=True,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(config.base_model_name_or_path)
model = PeftModel.from_pretrained(base_model, peft_model_id)

prompt = "Two things are infinite:"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
outputs = model.generate(**inputs, max_new_tokens=30)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

---

## References

- **Base Model:** [`facebook/opt-6.7b`](https://huggingface.co/facebook/opt-6.7b)
- **Fine-Tuned Adapter:** [`mohadfarag1/opt-6.7b-lora`](https://huggingface.co/mohadfarag1/opt-6.7b-lora)
- **Dataset:** [`Abirate/english_quotes`](https://huggingface.co/datasets/Abirate/english_quotes)
