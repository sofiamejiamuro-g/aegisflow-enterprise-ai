"""Deterministic offline ($0) unit tests for LAB 04 (`ml_router/`):
- Verifies stratified 630-case ES/PT/EN/Spanglish dataset generation & zero split leakage
- Validates Hugging Face chat-instruction JSON formatting consumed by `trl.SFTTrainer`
- Proves QLoRA trainable parameter ratio (< 3%) and 4-bit NF4 VRAM compression math
- Validates pure-Python Macro F1 & JSON route extraction
- Proves Build-vs-Buy Break-Even QPS economics (Gemini Flash wins below break-even; vLLM above)
- Executes `train_qlora.run_dry_run()` end-to-end on CPU at $0
"""

from pathlib import Path

from ml_router.benchmark_serving import (
    ServingCostProfile,
    build_traffic_comparison_curve,
    compute_breakeven_analysis,
)
from ml_router.dataset_builder import (
    ROUTER_LABELS,
    build_stratified_dataset,
    export_dataset_jsonl,
)
from ml_router.train_qlora import (
    QLoRAConfig,
    compute_classification_metrics,
    estimate_qlora_footprint,
    parse_predicted_route,
    run_dry_run,
)


def test_stratified_dataset_balance_languages_and_zero_leakage() -> None:
    """Confirm 630 examples split 80/10/10 with exact class balance & zero query overlap."""
    splits = build_stratified_dataset(examples_per_class=90, seed=42)
    assert len(splits["train"]) == 504
    assert len(splits["validation"]) == 63
    assert len(splits["test"]) == 63

    # Every split must contain all 7 routing classes in exact stratified counts (72 / 9 / 9)
    expected_per_class = {"train": 72, "validation": 9, "test": 9}
    for split_name, expected_count in expected_per_class.items():
        counts = {label: 0 for label in ROUTER_LABELS}
        for ex in splits[split_name]:
            counts[ex.route_label] += 1
        assert all(c == expected_count for c in counts.values())

    # Zero train/validation/test query leakage
    train_q = {ex.query for ex in splits["train"]}
    val_q = {ex.query for ex in splits["validation"]}
    test_q = {ex.query for ex in splits["test"]}
    assert train_q.isdisjoint(val_q)
    assert train_q.isdisjoint(test_q)
    assert val_q.isdisjoint(test_q)

    all_langs = {ex.language for items in splits.values() for ex in items}
    assert {"es", "pt", "en", "mixed"}.issubset(all_langs)


def test_chat_record_schema_and_route_parser() -> None:
    """Verify exported chat JSONL matches `SFTTrainer` format and parses back cleanly."""
    splits = build_stratified_dataset(examples_per_class=10, seed=7)
    sample = splits["test"][0]
    rec = sample.to_chat_record()
    assert len(rec["messages"]) == 3
    assert [m["role"] for m in rec["messages"]] == ["system", "user", "assistant"]
    assert parse_predicted_route(rec["messages"][2]["content"]) == sample.route_label

    # Parser must also tolerate markdown ```json fences and fail cleanly on garbage
    fenced = '```json\n{"route": "hitl_pause", "risk_tier": "high", "requires_hitl": true}\n```'
    assert parse_predicted_route(fenced) == "hitl_pause"
    assert parse_predicted_route("Sorry, I cannot classify that.") is None


def test_qlora_footprint_compression_and_single_gpu_fit() -> None:
    """Prove 4-bit NF4 QLoRA trains < 3% parameters, compresses ~3.6x, and fits T4/L4 GPUs."""
    fp = estimate_qlora_footprint(QLoRAConfig(base_model="Qwen/Qwen2.5-1.5B-Instruct", lora_r=16))
    assert 0.5 < fp.trainable_pct < 3.0
    assert fp.qlora_4bit_weights_gb < fp.full_fp16_weights_gb
    assert fp.vram_compression_ratio > 3.0
    assert fp.fits_single_t4_16gb is True
    assert fp.fits_single_l4_24gb is True


def test_macro_f1_penalizes_dropped_security_classes() -> None:
    """Verify Macro F1 catches failures on critical classes even when overall accuracy looks high."""
    y_true = list(ROUTER_LABELS)
    y_pred_perfect: list[str | None] = list(ROUTER_LABELS)
    perfect = compute_classification_metrics(y_true, y_pred_perfect)
    assert perfect.accuracy == 1.0
    assert perfect.macro_f1 == 1.0
    assert perfect.json_parse_rate == 1.0

    # Drop `prompt_injection` to None (invalid JSON) -> Macro F1 drops sharply
    y_pred_broken: list[str | None] = [*ROUTER_LABELS[:-1], None]
    broken = compute_classification_metrics(y_true, y_pred_broken)
    assert broken.per_class_f1["prompt_injection"] == 0.0
    assert broken.macro_f1 < perfect.macro_f1
    assert broken.json_parse_rate < 1.0


def test_build_vs_buy_breakeven_qps_economics() -> None:
    """Prove Gemini Flash + Cache beats 24/7 GPU at low QPS and vLLM wins above break-even."""
    profile = ServingCostProfile(
        gemini_flash_uncached_per_1k_usd=2.400,
        gemini_flash_cached_per_1k_usd=1.833,
        gpu_hourly_usd=0.84,
        ha_replicas=2,
    )
    be = compute_breakeven_analysis(profile)

    # Multi-Zone HA (2x L4) costs strictly double 1x L4 and needs higher QPS to break even
    assert be.monthly_gpu_cost_ha_usd == round(be.monthly_gpu_cost_single_usd * 2.0, 2)
    assert be.breakeven_qps_vs_cached_ha > be.breakeven_qps_vs_flash_ha > 0.0

    curve = build_traffic_comparison_curve(profile, qps_points=(0.05, 5.0))
    low_qps, high_qps = curve
    assert low_qps.recommended_winner == "Gemini 3.8 Flash + Cache"
    assert high_qps.recommended_winner == "Self-Hosted QLoRA (vLLM)"
    assert high_qps.vllm_per_1k_usd < profile.gemini_flash_cached_per_1k_usd


def test_train_qlora_dry_run_end_to_end(tmp_path: Path) -> None:
    """Execute full CPU dry-run pipeline ($0) into an isolated tmp_path."""
    out_dir = tmp_path / "dataset"
    summary = run_dry_run(QLoRAConfig(), dataset_dir=out_dir)
    assert summary["validated_examples"] == 630
    assert (out_dir / "train.jsonl").exists()
    assert (out_dir / "validation.jsonl").exists()
    assert (out_dir / "test.jsonl").exists()

    # Re-export helper check
    re_paths = export_dataset_jsonl(build_stratified_dataset(examples_per_class=10), output_dir=out_dir)
    assert set(re_paths.keys()) == {"train", "validation", "test"}
