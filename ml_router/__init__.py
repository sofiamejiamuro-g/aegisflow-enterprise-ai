"""LAB 04 (`ml_router`): Open-Source Multilingual Financial Intent & Risk Router.

Complements AegisFlow's managed Vertex AI Gemini stack (Modules 1-3) with a hands-on
open-source ML engineering pipeline closing Build-vs-Buy routing decisions:
  1. `dataset_builder.py`   -> Zero-PII ES/PT/EN/Spanglish routing corpus (630 stratified
                               examples exported to JSONL & Hugging Face `DatasetDict`).
  2. `train_qlora.py`       -> Hugging Face `transformers` + `peft` (4-bit NF4 QLoRA) +
                               `trl` (`SFTTrainer`) + Weights & Biases (`wandb`) fine-tuning.
  3. `benchmark_serving.py` -> Self-hosted vLLM (L4 GPU) vs. measured Gemini 3.8 Flash +
                               Context Cache Build-vs-Buy Break-Even QPS & serving benchmark.
"""
