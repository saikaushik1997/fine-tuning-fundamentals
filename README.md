# fine-tuning-fundamentals

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange)
![Unsloth](https://img.shields.io/badge/Unsloth-2026.3-green)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-yellow)

Fine-tuning Llama 3.2 3B on the Alpaca instruction dataset using LoRA and Unsloth. Covers the full pipeline from loading a quantized base model to pushing a fine-tuned adapter to HuggingFace Hub.

**Kaggle Notebook:** https://www.kaggle.com/code/saikaushik97/notebookae99c57cea  
**Fine-tuned Model:** https://huggingface.co/saikaushik1997/llama-3.2-3b-alpaca-lora

---

## Key Concepts

**Transformers**  
A transformer is a stack of identical layers, each doing two things in sequence — attention and feed-forward. Attention figures out relationships between tokens ("cat" is the subject of "sat"). Feed-forward transforms those relationships using stored knowledge. Residual connections add the input back after each sublayer, allowing gradients to flow cleanly through 32+ layers during training.

**Attention layers (q_proj, k_proj, v_proj, o_proj)**  
Each token generates a Query ("what am I looking for?"), Key ("what do I contain?"), and Value ("what do I pass forward?"). Attention scores are computed as Query · Key, then applied to Values to produce the attended output. `o_proj` combines the multi-head outputs back into a single vector.

**Feed-forward layers (gate_proj, up_proj, down_proj)**  
After attention establishes context, the feed-forward network processes each token independently. It expands the representation to a higher dimension, applies a gating mechanism (SwiGLU), then compresses back. Research shows factual knowledge is primarily stored here — attention figures out context, feed-forward retrieves knowledge.

**Full fine-tuning vs LoRA**  
Full fine-tuning updates every parameter in the model — infeasible for 3B+ parameter models on consumer hardware. LoRA (Low Rank Adaptation) freezes the original weights entirely and adds small trainable adapter matrices alongside each target layer. We trained 24M parameters out of 3.2B (0.75%) — same behavioral improvement, a fraction of the compute.

**LoRA rank (r=16)**  
The rank controls the size of the adapter matrices. A rank of 16 means each adapter is decomposed into two matrices of shape (d × 16) and (16 × d) instead of (d × d). Higher rank = more expressive adapters = more parameters = slower training. r=16 is the standard starting point — sufficient expressiveness without over-parameterizing for a short training run.

**4-bit quantization**  
The base model is loaded in 4-bit precision using bitsandbytes, compressing weights from 32-bit floats to 4-bit integers. This cuts VRAM usage by ~75%, making a 3B model trainable on a single T4 GPU (15GB VRAM). The slight precision loss has minimal impact on fine-tuning quality.

**Gradient accumulation**  
Effective batch size = per_device_batch_size × gradient_accumulation_steps = 4 × 4 = 16. Rather than fitting 16 examples in VRAM simultaneously, gradients are accumulated over 4 forward passes of 4 examples each before a single weight update. Same mathematics, significantly less memory.

**Alpaca prompt format**  
The model is trained on a consistent template — instruction, input, response — with an EOS token appended. Consistency is critical: the model learns that anything after `### Response:` is where it should generate its answer, and the EOS token teaches it when to stop.

**SFT (Supervised Fine-Tuning)**  
Training on labeled input-output pairs using standard cross-entropy loss. The model learns to predict the response tokens given the instruction and input. SFT is the foundational fine-tuning method before more advanced techniques like RLHF or DPO.

---

## Training Results

| Step | Training Loss |
|------|--------------|
| 10   | 1.6229       |
| 50   | 1.0760       |
| 100  | 1.0209       |

Loss dropped from 1.62 → 1.02 over 100 steps (~11 minutes on 2x T4). 100 steps is a short demonstration run — a full fine-tune would run 3-4 epochs (~10,000 steps).

**Config:**
- Base model: `unsloth/llama-3.2-3b-instruct`
- Dataset: `yahma/alpaca-cleaned` (51,760 examples)
- LoRA rank: 16, alpha: 16
- Quantization: 4-bit
- Optimizer: AdamW 8-bit
- Learning rate: 2e-4
- Steps: 100

---

## Stack

| Component | Tool |
|-----------|------|
| Base model | Llama 3.2 3B Instruct |
| Fine-tuning framework | Unsloth + TRL |
| LoRA implementation | PEFT |
| Dataset | yahma/alpaca-cleaned |
| Training hardware | Kaggle 2x T4 |
| Model hosting | HuggingFace Hub |

---

## What I Would Do Next

**Full training run**  
100 steps covers ~3% of one epoch. A full fine-tune over 3 epochs would produce a significantly more capable model. With 2x T4 on Kaggle this would take ~8-10 hours.

**Domain-specific fine-tuning**  
Fine-tune on a domain-specific dataset rather than general instruction following — for example, fine-tuning on biomedical QA pairs to produce a model specialized for scientific research assistance.

**DPO (Direct Preference Optimization)**  
SFT teaches the model to mimic the training examples. DPO goes further — training the model to prefer good responses over bad ones using preference pairs. More aligned outputs, especially for open-ended generation tasks.

**Evaluation**  
Add quantitative evaluation using benchmarks like MMLU or HellaSwag to measure whether fine-tuning improved or degraded general capability alongside task-specific performance.

**Merging LoRA adapters**  
LoRA adapters can be merged back into the base model weights for faster inference — no adapter overhead at serving time. Worth doing before deploying a fine-tuned model to production.
