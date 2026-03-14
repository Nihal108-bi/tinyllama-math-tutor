# 🧠 TinyLlama Math & ML Tutor

**A two-stage fine-tuned educational LLM** specialized in Mathematics and Machine Learning.

Built on **TinyLlama-1.1B** using **LoRA + QLoRA** for efficient training.

---

## ✨ Project Overview

This project demonstrates a complete **domain-specific instruction-tuned** model that can explain complex mathematical and machine learning concepts in a clear, step-by-step, educational style.

### Two-Stage Training Pipeline

| Stage | Type                    | Dataset Used                                      | Purpose |
|-------|-------------------------|---------------------------------------------------|--------|
| 1     | Domain Adaptation       | *Mathematics of Machine Learning* by **Tivadar Danka** | Inject deep mathematical knowledge (Linear Algebra, Calculus, Probability) |
| 2     | Instruction Tuning      | `openai/gsm8k` (Grade School Math)                | Teach step-by-step reasoning and natural instruction following |

This two-stage approach gives the model **strong domain expertise + excellent instruction-following ability**.

---

## 🚀 Features

- Clear, educational explanations of math and ML topics
- Step-by-step reasoning
- Strong performance on Linear Algebra, Calculus, Probability & Statistics
- Lightweight (runs on consumer GPUs)
- Fully open-source with live demo

---

## 📊 Model Details

- **Base Model**: TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T
- **Fine-tuning Method**: QLoRA (4-bit NF4 + LoRA)
- **LoRA Rank (r)**: 8
- **Trainable Parameters**: ~1.2M (only 0.1% of total parameters)
- **Adapter Size**: 4.52 MB
- **Framework**: Hugging Face Transformers + PEFT + bitsandbytes

---

## 🎯 Live Demo

Try the interactive version here:  
**[🔗 TinyLlama Math Tutor Space](https://huggingface.co/spaces/Nihal108-bi/tinylama-math-tutor_by_mrnj)**

---

## 📦 Hugging Face Model

**Model Card**:  
**[Nihal108-bi/tinyllama-math-instruct-lora](https://huggingface.co/Nihal108-bi/tinyllama-math-instruct-lora)**

---

## ⚡ Quick Inference (Copy-Paste)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load model
repo = "Nihal108-bi/tinyllama-math-instruct-lora"
base = "TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"

tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto", torch_dtype="auto")
model = PeftModel.from_pretrained(model, repo)

# Generate
prompt = "[INST]Explain gradient descent with a simple example[/INST]"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
outputs = model.generate(**inputs, max_new_tokens=300, temperature=0.7, top_p=0.9)


```
📚 Training Details

Stage 1: Non-instruction fine-tuning on full textbook content
Stage 2: Instruction tuning using GSM8K dataset
Hardware: Google Colab (T4 GPU)
Method: QLoRA (4-bit quantization + LoRA)
Training Time: ~1 hour per stage


⚠️ Limitations

Small 1.1B model → may hallucinate on very advanced research topics
Best performance on mathematics and core ML concepts
Not optimized for general conversation or coding


📜 License
This project is licensed under Apache 2.0.
The base model (TinyLlama) and datasets follow their respective licenses.

🙌 Credits & Acknowledgments

Fine-tuned by: Nihal Jaiswal
Base Model: TinyLlama Team
Domain Dataset: Tivadar Danka – Mathematics of Machine Learning
Instruction Dataset: OpenAI GSM8K
Tools: Hugging Face, PEFT, bitsandbytes, Gradio


⭐ Star & Contribute
If you find this project helpful, please give it a star ⭐!
Contributions, feedback, and suggestions are always welcome.

Made with ❤️ for students, educators, and ML enthusiasts.
