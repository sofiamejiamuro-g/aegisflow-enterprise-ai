"""LAB 04 — Step 2: Hugging Face QLoRA Fine-Tuning & Weights & Biases (`wandb`) Pipeline.

What this module does:
  Fine-tunes a compact open-weight LLM (default: `Qwen/Qwen2.5-1.5B-Instruct`, or
  `google/gemma-3-1b-it` via `--base-model`) to route multilingual ES/PT/EN financial
  operations requests into strict JSON (`route`, `risk_tier`, `requires_hitl`).

How QLoRA fits an LLM fine-tune onto ONE cheap T4/L4 GPU (~10 min, < $1):
  1. **Q (4-bit NF4 Quantization via `bitsandbytes`):** Compresses the frozen base model
     weights from 16-bit floats (2 bytes/param) down to 4-bit NormalFloat (0.5 bytes/param)
     with double quantization — cutting model VRAM ~4x!
  2. **LoRA (Low-Rank Adaptation via Hugging Face `peft`):** Keeps the 4-bit base model
     100% frozen and attaches tiny trainable adapter pairs `(A, B)` of rank `r=16` onto the
     attention & MLP projection layers (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
     `up_proj`, `down_proj`) — updating ONLY ~1.2% of parameters!
  3. **SFTTrainer (`trl`) + Weights & Biases (`wandb`):** Runs supervised chat fine-tuning
     while streaming live training loss, validation loss, and Base-vs-QLoRA Macro F1 tables
     directly to W&B.

Execution Modes:
  # 1. Instant $0 CPU dry-run (validates dataset, chat schema, QLoRA parameter/VRAM math):
  python -m ml_router.train_qlora --dry-run

  # 2. Full GPU fine-tune + W&B logging (run on Colab / Colab Enterprise / Vertex L4 GPU):
  python -m ml_router.train_qlora --train --base-model Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import inspect
import json
import os
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ml_router.dataset_builder import (
    DEFAULT_DATASET_DIR,
    ROUTER_LABELS,
    build_stratified_dataset,
    export_dataset_jsonl,
)

DEFAULT_ADAPTER_DIR = Path("ml_router/artifacts/adapter")
DEFAULT_TRAINING_REPORT = Path("ml_router/artifacts/qlora_training_report.json")


# ---------------------------------------------------------------------------
# 1. STRICT PYDANTIC CONTRACTS (Hyperparameters, Footprint Math & Eval Metrics)
# ---------------------------------------------------------------------------
class QLoRAConfig(BaseModel):
    """Typed QLoRA hyperparameter contract shared across dry-run math & live GPU training."""

    # Ungated 1.5B multilingual model (works on Colab without manual license gating);
    # swap to `google/gemma-3-1b-it` or `google/gemma-2-2b-it` with an HF token if desired.
    base_model: str = Field(default="Qwen/Qwen2.5-1.5B-Instruct", min_length=3)

    # LoRA Rank (`r`): inner bottleneck dimension of adapters A (d x r) and B (r x d).
    # Higher `r` = more capacity (more params); `r=16` is the sweet spot for intent routing.
    lora_r: int = Field(default=16, ge=4, le=128)

    # LoRA Scaling Factor (`lora_alpha`): effective update scale is `lora_alpha / lora_r` (here 2.0).
    lora_alpha: int = Field(default=32, ge=4, le=256)
    lora_dropout: float = Field(default=0.05, ge=0.0, le=0.5)

    # All 7 linear projections in each Transformer block (attention + gated MLP).
    # Adapting both attention AND MLP projections outperforms attention-only LoRA on JSON tasks.
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )

    # 4-bit NormalFloat (NF4) + Double Quantization settings for `bitsandbytes`
    load_in_4bit: bool = True
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True
    bnb_4bit_compute_dtype: Literal["bfloat16", "float16"] = "bfloat16"

    # Supervised Fine-Tuning (`SFTTrainer`) schedule
    learning_rate: float = Field(default=2e-4, gt=0.0)
    num_train_epochs: int = Field(default=3, ge=1, le=20)
    per_device_train_batch_size: int = Field(default=4, ge=1)
    gradient_accumulation_steps: int = Field(default=4, ge=1)
    max_seq_length: int = Field(default=384, ge=128, le=4096)
    seed: int = Field(default=42)
    wandb_project: str = Field(default="aegisflow-qlora-router")


class QLoRAFootprintEstimate(BaseModel):
    """Analytical parameter & GPU VRAM compression proof for QLoRA vs. Full FP16 Fine-Tuning."""

    base_model: str
    base_params_millions: float
    trainable_lora_params_millions: float
    trainable_pct: float
    full_fp16_weights_gb: float
    qlora_4bit_weights_gb: float
    vram_compression_ratio: float
    estimated_peak_training_vram_gb: float
    fits_single_t4_16gb: bool
    fits_single_l4_24gb: bool


class ClassificationMetrics(BaseModel):
    """Pure-Python accuracy, Macro F1, and per-class F1 breakdown across all 7 routes."""

    total_examples: int = Field(..., ge=0)
    accuracy: float = Field(..., ge=0.0, le=1.0)
    macro_f1: float = Field(..., ge=0.0, le=1.0)
    json_parse_rate: float = Field(..., ge=0.0, le=1.0)
    per_class_f1: dict[str, float] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 2. DETERMINISTIC ANALYTICAL HELPERS (100% Unit-Testable Offline at $0)
# ---------------------------------------------------------------------------
# Known transformer geometry presets `(total_params_M, num_layers, hidden_size, intermediate_size)`
_MODEL_ARCH_SPECS: dict[str, tuple[float, int, int, int]] = {
    "qwen2.5-1.5b": (1543.0, 28, 1536, 8960),
    "gemma-3-1b": (1000.0, 26, 1152, 6912),
    "gemma-2-2b": (2614.0, 26, 2304, 9216),
    "llama-3.2-1b": (1236.0, 16, 2048, 8192),
}


def estimate_qlora_footprint(cfg: QLoRAConfig) -> QLoRAFootprintEstimate:
    """Compute exact LoRA trainable parameter count and 4-bit NF4 VRAM savings analytically.

    Math for one linear layer of shape `(d_out, d_in)` adapted with rank `r`:
      - LoRA matrix A has `(r * d_in)` parameters; matrix B has `(d_out * r)` parameters.
      - Total trainable adapter params for that projection = `r * (d_in + d_out)`.
    """
    model_lower = cfg.base_model.lower()
    base_m, layers, hidden, intermediate = (1543.0, 28, 1536, 8960)
    for key, spec in _MODEL_ARCH_SPECS.items():
        if key in model_lower:
            base_m, layers, hidden, intermediate = spec
            break

    # Count trainable LoRA parameters across all selected target modules per transformer layer
    params_per_layer = 0
    for mod in cfg.target_modules:
        if mod in {"q_proj", "k_proj", "v_proj", "o_proj"}:
            # Attention projections map roughly hidden -> hidden (GQA k/v are smaller; upper-bound estimate)
            params_per_layer += cfg.lora_r * (hidden + hidden)
        else:
            # Gated MLP projections map hidden <-> intermediate
            params_per_layer += cfg.lora_r * (hidden + intermediate)

    lora_params_m = (params_per_layer * layers) / 1_000_000.0
    trainable_pct = (lora_params_m / (base_m + lora_params_m)) * 100.0

    # Memory math:
    # - FP16 weights = 2 bytes/param; 4-bit NF4 weights ≈ 0.55 bytes/param (incl. quant scales)
    full_fp16_gb = (base_m * 1e6 * 2.0) / (1024**3)
    qlora_4bit_gb = (base_m * 1e6 * 0.55) / (1024**3)
    compression = full_fp16_gb / max(qlora_4bit_gb, 1e-6)

    # Peak training VRAM = 4-bit frozen base + LoRA FP32 optimizer states (~16 bytes/LoRA param)
    # + activations/KV cache headroom (~1.8 GB with gradient checkpointing at seq_len=384)
    lora_opt_gb = (lora_params_m * 1e6 * 16.0) / (1024**3)
    peak_vram_gb = qlora_4bit_gb + lora_opt_gb + 1.8

    return QLoRAFootprintEstimate(
        base_model=cfg.base_model,
        base_params_millions=round(base_m, 1),
        trainable_lora_params_millions=round(lora_params_m, 2),
        trainable_pct=round(trainable_pct, 2),
        full_fp16_weights_gb=round(full_fp16_gb, 2),
        qlora_4bit_weights_gb=round(qlora_4bit_gb, 2),
        vram_compression_ratio=round(compression, 2),
        estimated_peak_training_vram_gb=round(peak_vram_gb, 2),
        fits_single_t4_16gb=peak_vram_gb < 14.5,
        fits_single_l4_24gb=peak_vram_gb < 22.0,
    )


def parse_predicted_route(raw_text: str) -> str | None:
    """Extract the predicted `route` string from a model's JSON response (tolerant of fences)."""
    cleaned = raw_text.strip()
    # Grab the first `{...}` JSON object in case the model wrapped output in markdown fences
    match = re.search(r"\{[^{}]*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    route = obj.get("route")
    return str(route) if isinstance(route, str) else None


def compute_classification_metrics(
    y_true: list[str],
    y_pred: list[str | None],
    labels: tuple[str, ...] = ROUTER_LABELS,
) -> ClassificationMetrics:
    """Compute exact Accuracy, JSON parse rate, per-class F1, and Macro F1 in pure Python.

    Why Macro F1 instead of only Accuracy?
      Macro F1 averages F1 equally across ALL 7 classes — so failing badly on critical classes
      like `prompt_injection` or `acl_probe` immediately drags down Macro F1!
    """
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    total = len(y_true)
    if total == 0:
        return ClassificationMetrics(total_examples=0, accuracy=0.0, macro_f1=0.0, json_parse_rate=0.0)

    parsed_count = sum(1 for pred in y_pred if pred is not None)
    correct = sum(1 for truth, pred in zip(y_true, y_pred, strict=True) if truth == pred)

    per_class: dict[str, float] = {}
    for cls in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred, strict=True) if t == cls and p != cls)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        per_class[cls] = round(f1, 4)

    macro_f1 = sum(per_class.values()) / max(1, len(labels))
    return ClassificationMetrics(
        total_examples=total,
        accuracy=round(correct / total, 4),
        macro_f1=round(macro_f1, 4),
        json_parse_rate=round(parsed_count / total, 4),
        per_class_f1=per_class,
    )


# ---------------------------------------------------------------------------
# 3. CPU DRY-RUN VALIDATOR ($0 Offline CI & Pre-GPU Sanity Check)
# ---------------------------------------------------------------------------
def run_dry_run(
    cfg: QLoRAConfig,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
) -> dict[str, Any]:
    """Validate dataset generation, JSON chat schemas, and QLoRA VRAM math on CPU ($0)."""
    splits = build_stratified_dataset(examples_per_class=90, seed=cfg.seed)
    paths = export_dataset_jsonl(splits, output_dir=dataset_dir)

    # Validate every generated JSONL line parses cleanly and has valid assistant target JSON
    total_validated = 0
    for path in paths.values():
        for line in path.read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            msgs = rec["messages"]
            assert len(msgs) == 3 and msgs[0]["role"] == "system" and msgs[2]["role"] == "assistant"
            parsed_route = parse_predicted_route(msgs[2]["content"])
            assert parsed_route == rec["route_label"]
            total_validated += 1

    footprint = estimate_qlora_footprint(cfg)
    return {
        "mode": "dry_run",
        "validated_examples": total_validated,
        "dataset_paths": {k: str(v) for k, v in paths.items()},
        "footprint": footprint.model_dump(),
        "config": cfg.model_dump(),
    }


# ---------------------------------------------------------------------------
# 4. LIVE GPU QLORA TRAINING PIPELINE (Hugging Face + PEFT + TRL + W&B)
# ---------------------------------------------------------------------------
def _evaluate_model_on_test_split(
    model: Any,
    tokenizer: Any,
    test_records: list[dict[str, Any]],
) -> tuple[ClassificationMetrics, list[dict[str, Any]]]:
    """Run deterministic greedy decoding (`do_sample=False`) on the held-out test split."""
    import torch  # type: ignore[import-not-found]

    y_true: list[str] = []
    y_pred: list[str | None] = []
    sample_rows: list[dict[str, Any]] = []

    model.eval()
    # Re-enable KV cache during inference evaluation for ~3x faster generation on T4/L4 GPUs
    if hasattr(model, "config"):
        model.config.use_cache = True
    for rec in test_records:
        # Feed ONLY system + user messages; let the model generate the assistant JSON!
        prompt_msgs = rec["messages"][:2]
        prompt_text = tokenizer.apply_chat_template(
            prompt_msgs,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
        raw_reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        pred_route = parse_predicted_route(raw_reply)

        y_true.append(rec["route_label"])
        y_pred.append(pred_route)
        sample_rows.append(
            {
                "example_id": rec["example_id"],
                "language": rec["language"],
                "expected_route": rec["route_label"],
                "predicted_route": pred_route or "INVALID_JSON",
                "raw_output": raw_reply[:200],
            }
        )

    return compute_classification_metrics(y_true, y_pred), sample_rows


def run_qlora_training(
    cfg: QLoRAConfig,
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    report_path: Path = DEFAULT_TRAINING_REPORT,
    use_wandb: bool = True,
) -> dict[str, Any]:
    """Execute full 4-bit NF4 QLoRA fine-tuning on GPU with Base-vs-QLoRA W&B logging.

    Run this on a T4 or L4 GPU (Google Colab, Vertex AI Colab Enterprise, or GCP L4 VM)
    after installing `pip install -r requirements-ml.txt bitsandbytes`.
    """
    # Lazy imports keep serving/CI containers free of heavyweight GPU ML libraries
    import torch  # type: ignore[import-not-found]
    import transformers  # type: ignore[import-not-found]
    from datasets import load_dataset  # type: ignore[import-not-found]
    from peft import LoraConfig, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    # Step 1: Ensure our deterministic stratified 630-example dataset exists on disk
    if not (dataset_dir / "train.jsonl").exists():
        splits = build_stratified_dataset(examples_per_class=90, seed=cfg.seed)
        export_dataset_jsonl(splits, output_dir=dataset_dir)

    hf_ds = load_dataset(
        "json",
        data_files={
            "train": str(dataset_dir / "train.jsonl"),
            "validation": str(dataset_dir / "validation.jsonl"),
            "test": str(dataset_dir / "test.jsonl"),
        },
    )
    test_records = [
        json.loads(line)
        for line in (dataset_dir / "test.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Step 2: Initialize Weights & Biases experiment run (records hyperparameters + loss curves)
    wandb_mod: Any = None
    if use_wandb:
        import wandb as _wandb  # type: ignore[import-not-found]

        wandb_mod = _wandb
        wandb_mod.init(
            project=cfg.wandb_project,
            name=f"qlora-{cfg.base_model.split('/')[-1]}-r{cfg.lora_r}",
            mode=os.environ.get("WANDB_MODE", "online"),
            config=cfg.model_dump(),
        )

    try:
        # Step 3: Load tokenizer + 4-bit NF4 quantized base model (`bitsandbytes`)
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        use_cuda = torch.cuda.is_available()
        # Hardware-aware precision selection:
        # `torch.cuda.is_bf16_supported()` can return True via emulation on NVIDIA T4 (sm_75),
        # causing `trl`'s fused GEMM kernels to crash (`compute capability >= 8.0` required for
        # native bf16). Checking `get_device_capability(0)[0] >= 8` selects bf16 on L4/A100/H100
        # and native fp16 on T4 GPUs cleanly!
        major_cc = torch.cuda.get_device_capability(0)[0] if use_cuda else 0
        supports_native_bf16 = use_cuda and major_cc >= 8
        compute_dtype = (
            torch.bfloat16
            if (supports_native_bf16 and cfg.bnb_4bit_compute_dtype == "bfloat16")
            else torch.float16
        )

        quant_config = (
            BitsAndBytesConfig(
                load_in_4bit=cfg.load_in_4bit,
                bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
                bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
                bnb_4bit_compute_dtype=compute_dtype,
            )
            if use_cuda and cfg.load_in_4bit
            else None
        )

        # `transformers 5.x` renamed `torch_dtype=` -> `dtype=` (passed via `**kwargs`, so check
        # major version directly!). Using the deprecated name lets Qwen2.5 default to `bfloat16`,
        # crashing fp16 GradScaler on T4!
        tf_major = int(str(getattr(transformers, "__version__", "4")).split(".")[0])
        target_dtype = compute_dtype if use_cuda else torch.float32
        dtype_kwarg = {"dtype": target_dtype} if tf_major >= 5 else {"torch_dtype": target_dtype}
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            quantization_config=quant_config,
            device_map="auto" if use_cuda else None,
            **dtype_kwarg,
        )

        # Step 4: Honest "BEFORE" benchmark — evaluate frozen zero-shot Base Model on test.jsonl
        print("\nEvaluating ZERO-SHOT Base Model on held-out test split (63 cases)...")
        base_metrics, base_samples = _evaluate_model_on_test_split(model, tokenizer, test_records)
        print(
            f"   [BEFORE] Base Accuracy={base_metrics.accuracy:.1%} | "
            f"Macro F1={base_metrics.macro_f1:.3f} | JSON Parse={base_metrics.json_parse_rate:.1%}"
        )

        # Step 5: Prepare 4-bit base weights + define PEFT LoRA adapter (`r=16`, `alpha=32`)
        if quant_config is not None:
            model = prepare_model_for_kbit_training(model)

        # On pre-Ampere GPUs (e.g., NVIDIA T4 sm_75), ensure ZERO leftover bfloat16 tensors exist
        # so PyTorch AMP `GradScaler` (`fp16=True`) never raises `not implemented for 'BFloat16'`.
        if use_cuda and not supports_native_bf16:
            for param in model.parameters():
                if param.dtype == torch.bfloat16:
                    param.data = param.data.to(
                        torch.float32 if param.requires_grad else torch.float16
                    )

        peft_config = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=cfg.target_modules,
        )

        # Step 6: Supervised Fine-Tuning via `trl.SFTTrainer` (streams live loss to W&B!)
        # Build version-resilient kwargs across `transformers 4.x/5.x` and `trl 0.12–0.2x+`:
        # - `transformers 5.x` removed `warmup_ratio` in favor of `warmup_steps`
        # - `trl 0.15+` renamed `max_seq_length` -> `max_length` and `tokenizer` -> `processing_class`
        adapter_dir.mkdir(parents=True, exist_ok=True)
        sft_fields = set(SFTConfig.__dataclass_fields__.keys())
        sft_kwargs: dict[str, Any] = {
            "output_dir": str(adapter_dir / "checkpoints"),
            "num_train_epochs": cfg.num_train_epochs,
            "per_device_train_batch_size": cfg.per_device_train_batch_size,
            "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
            "learning_rate": cfg.learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 10,  # Universally supported across transformers 4.x and 5.x
            "logging_steps": 5,
            "save_strategy": "epoch",
            "bf16": (compute_dtype == torch.bfloat16 and use_cuda),
            "fp16": (compute_dtype == torch.float16 and use_cuda),
            "seed": cfg.seed,
            "report_to": "wandb" if use_wandb else "none",
        }
        if "eval_strategy" in sft_fields:
            sft_kwargs["eval_strategy"] = "epoch"
        elif "evaluation_strategy" in sft_fields:
            sft_kwargs["evaluation_strategy"] = "epoch"
        if "max_length" in sft_fields:
            sft_kwargs["max_length"] = cfg.max_seq_length
        elif "max_seq_length" in sft_fields:
            sft_kwargs["max_seq_length"] = cfg.max_seq_length

        sft_args = SFTConfig(**sft_kwargs)

        trainer_params = inspect.signature(SFTTrainer.__init__).parameters
        tok_kwarg = (
            {"processing_class": tokenizer}
            if "processing_class" in trainer_params
            else {"tokenizer": tokenizer}
        )
        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=hf_ds["train"],
            eval_dataset=hf_ds["validation"],
            peft_config=peft_config,
            **tok_kwarg,
        )
        if use_cuda and not supports_native_bf16:
            # Final defense-in-depth on T4: ensure all trainable LoRA params are fp32 (never bf16)
            for param in trainer.model.parameters():
                if param.requires_grad and param.dtype != torch.float32:
                    param.data = param.data.to(torch.float32)
                elif not param.requires_grad and param.dtype == torch.bfloat16:
                    param.data = param.data.to(torch.float16)
        trainer.model.print_trainable_parameters()
        train_output = trainer.train()

        # Save the tiny trained LoRA adapter (~30 MB safetensors) + tokenizer
        trainer.model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        # Step 7: Honest "AFTER" benchmark — evaluate QLoRA-tuned router on the exact same test split!
        print("\nEvaluating QLORA Fine-Tuned Router on held-out test split (63 cases)...")
        tuned_metrics, tuned_samples = _evaluate_model_on_test_split(
            trainer.model, tokenizer, test_records
        )
        print(
            f"   [AFTER]  QLoRA Accuracy={tuned_metrics.accuracy:.1%} | "
            f"Macro F1={tuned_metrics.macro_f1:.3f} | JSON Parse={tuned_metrics.json_parse_rate:.1%}"
        )

        result = {
            "base_model": cfg.base_model,
            "train_loss": round(float(train_output.training_loss), 4),
            "footprint": estimate_qlora_footprint(cfg).model_dump(),
            "base_metrics": base_metrics.model_dump(),
            "qlora_metrics": tuned_metrics.model_dump(),
            "accuracy_lift_pp": round((tuned_metrics.accuracy - base_metrics.accuracy) * 100.0, 2),
            "macro_f1_lift": round(tuned_metrics.macro_f1 - base_metrics.macro_f1, 4),
            "adapter_dir": str(adapter_dir),
        }

        if wandb_mod is not None:
            # Log summary lift scalars + side-by-side Base vs. QLoRA prediction table to W&B
            comparison_table = wandb_mod.Table(
                columns=["example_id", "language", "expected", "base_pred", "qlora_pred"],
                data=[
                    [
                        b["example_id"],
                        b["language"],
                        b["expected_route"],
                        b["predicted_route"],
                        t["predicted_route"],
                    ]
                    for b, t in zip(base_samples, tuned_samples, strict=True)
                ],
            )
            wandb_mod.log(
                {
                    "eval/base_accuracy": base_metrics.accuracy,
                    "eval/base_macro_f1": base_metrics.macro_f1,
                    "eval/qlora_accuracy": tuned_metrics.accuracy,
                    "eval/qlora_macro_f1": tuned_metrics.macro_f1,
                    "eval/accuracy_lift_pp": result["accuracy_lift_pp"],
                    "eval/base_vs_qlora_predictions": comparison_table,
                }
            )

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        if wandb_mod is not None:
            wandb_mod.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AegisFlow LAB 04 — Hugging Face QLoRA Router Trainer")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="Run $0 CPU validation (build 630-case dataset + verify QLoRA parameter/VRAM math)",
    )
    group.add_argument(
        "--train",
        action="store_true",
        help="Run full 4-bit NF4 QLoRA GPU fine-tune + W&B logging",
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args()

    config = QLoRAConfig(
        base_model=args.base_model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        num_train_epochs=args.epochs,
    )

    if args.dry_run:
        summary = run_dry_run(config)
        fp = summary["footprint"]
        print("\n✅ LAB 04 QLoRA Dry-Run Validation Passed ($0 CPU)!")
        print(f"   Validated Examples : {summary['validated_examples']} (train/val/test JSONL)")
        print(f"   Base Model         : {fp['base_model']} ({fp['base_params_millions']}M params)")
        print(
            f"   Trainable LoRA     : {fp['trainable_lora_params_millions']}M params "
            f"({fp['trainable_pct']}% of total weights)"
        )
        print(
            f"   4-bit NF4 VRAM     : {fp['qlora_4bit_weights_gb']} GB vs. "
            f"{fp['full_fp16_weights_gb']} GB FP16 ({fp['vram_compression_ratio']}x compression)"
        )
        print(
            f"   Peak Training VRAM : ~{fp['estimated_peak_training_vram_gb']} GB "
            f"(Fits T4 16GB={fp['fits_single_t4_16gb']} | Fits L4 24GB={fp['fits_single_l4_24gb']})"
        )
    else:
        run_qlora_training(config, use_wandb=not args.no_wandb)
