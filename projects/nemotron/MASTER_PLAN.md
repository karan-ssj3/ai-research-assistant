# Master Plan — NVIDIA Nemotron Reasoning Challenge
## Fine-tuning Nemotron-3-Nano-30B with LoRA

---

## Status Checkpoint — Feature Branch `feature/first_train_run_kb`

**Date:** Apr 28, 2026 | **Session:** Kaggle notebook exceeded 12-hour limit during training

### Completed Tasks
✅ **Tasks 1–6:** Environment, EDA, split, SFT formatting, LoRA config, model loading  
✅ **One-batch sanity check:** Passed (loss=0.1192, batch shape (4, 372))  
⏳ **Task 7 (Training):** Launched but did not complete (session limit reached after ~100 steps)  
❌ **Tasks 8–9:** Evaluation and submission pending

### Key Implementation Notes
- **TRL unavailable on Kaggle:** Used `HF Trainer` with manual assistant-only label masking instead of TRL's `SFTTrainer`
- **Disk space fixed:** `save_only_model=True` + `save_total_limit=1` prevents optimizer-save disk exhaustion
- **Fallback reasoning traces:** Currently using category-specific traces, not teacher-generated (placeholder)
- **Dataset ready:** 8,075 train / 1,425 val examples, all tokenized, max sequence 391 tokens

### Next Session Actions
1. Resume training from last checkpoint in `/kaggle/working/checkpoints/`
2. Monitor for completion (~4–7 hours estimated)
3. Run validation accuracy evaluation (Task 8)
4. Package adapter for submission (Task 9)

---

## Competition Constraints (hard rules)

| Constraint | Value |
|---|---|
| Model | Nemotron-3-Nano-30B-A3B (Mamba/SSM hybrid, bf16) |
| Max LoRA rank | r = 32 |
| Submit | Adapter weights only (zipped .safetensors) |
| Hardware | Single GPU, 102GB VRAM |
| Scoring | Exact string match OR relative error < 0.1% |
| Answer extraction | Looks for `\boxed{...}` first, falls back to last number in text |

---

## TASK 1 — Environment Setup

**Why:** Kaggle's Blackwell GPU requires Triton and CUTLASS patches before torch/transformers can run. Skipping this causes silent failures mid-notebook.

### Subtasks
- 1.1 Patch Triton compiler (`ptxas-blackwell` → `/tmp/`)
- 1.2 Add CUTLASS DSL to `sys.path`
- 1.3 Import and version-check all dependencies (torch, transformers, peft, mamba_ssm, trl)
- 1.4 Define all global constants in one cell:
  - `MODEL_PATH`, `TRAIN_CSV`, `TEST_CSV`, `WORKING`
  - `MAX_NEW_TOKENS = 512`, `PROMPT_BUDGET = 512`
  - `LORA_R = 32`, `LORA_ALPHA = 64`, `LORA_DROPOUT = 0.0`
  - `LR = 1e-4`, `BATCH_SIZE = 4`, `GRAD_ACCUM = 2`, `EPOCHS = 3`

> **Why a single constants cell:** Every downstream cell references these. Defining them once prevents the class of bug where one cell uses `LR=1e-4` and another accidentally hardcodes `1e-5`.

---

## TASK 2 — Data Loading & EDA

**Why:** You need to know category distribution, token lengths, and answer types before making any formatting decisions. Building on wrong assumptions wastes GPU hours.

### Subtasks
- 2.1 Load `train.csv` and `test.csv`; check shape, nulls, duplicates
- 2.2 Categorize all prompts into 6 types: cipher, bit_manip, algebraic, unit_conversion, numeral_system, word_problem
- 2.3 Compute raw and chat-templated token lengths — confirm all fit within `PROMPT_BUDGET=512`
- 2.4 Analyze answer types (numeric vs. text) and value distributions per category
- 2.5 Plot category distribution bar chart and token length histogram

**Best method:** Regex-based multi-label categorizer with priority ordering (cipher > bit_manip > algebraic > unit_conversion > numeral_system > word_problem). Target 0% "other".

---

## TASK 3 — Stratified Train/Val Split

**Why:** Cipher (26%) dominates; word_problem is only 6%. A random split risks having zero word_problem examples in validation. Stratification guarantees each category appears at its true proportion in both splits.

### Subtasks
- 3.1 `train_test_split` with `stratify=df['category']`, `test_size=0.15`, `random_state=42`
- 3.2 Verify category ratios match across train and val (< 0.5% deviation acceptable)
- 3.3 Save both splits as `.parquet` for fast reloading

**Expected result:** ~8,075 train / ~1,425 val.

---

## TASK 4 — Training Data Formatting *(most critical — entirely missing from baseline)*

**Why:** The model learns to reproduce outputs that match your training targets exactly. Wrong format = scorer cannot extract answers = zero score even if reasoning is correct.

### 4.1 Design the system prompt
The default chat template has an empty system prompt. Fill it:
```
You are a precise reasoning assistant solving Alice's Wonderland puzzles.
Think step-by-step inside <think></think> tags.
Always end your response with your final answer as: \boxed{answer}
```

### 4.2 Wrap all CSV answers in `\boxed{}`
The scorer's first extraction step looks for `\boxed{...}`. Training targets must match inference-time output format.
```
CSV: 42        →  target: \boxed{42}
CSV: XCIX      →  target: \boxed{XCIX}
CSV: 01001011  →  target: \boxed{01001011}
```

### 4.3 Standardized format — `messages` column + `apply_chat_template`

**Decision:** We do NOT hand-build prompt/completion strings. We store each example as a list of role-tagged messages and let `tokenizer.apply_chat_template()` produce the final token sequence.

**Why:**
- Inserts the correct model-specific special tokens (BOS/EOS, role markers).
- Auto-prefills the assistant turn with `<think>` exactly the way Nemotron was post-trained.
- Same primitive used at train and inference time → zero format drift.
- Portable: swap base models without rewriting the pipeline.

**Build `df_sft` with a `messages` column:**
```python
SYSTEM = ("You are a precise reasoning assistant solving Alice's Wonderland puzzles. "
          "Think step-by-step inside <think></think> tags. "
          "Always end with: \\boxed{answer}")

SCORER_WRAPPER = "Solve the following problem. Place your final answer in \\boxed{}.\n\n"

def to_messages(prompt, trace, answer):
    return [
        {"role": "system",    "content": SYSTEM},
        {"role": "user",      "content": SCORER_WRAPPER + prompt},
        {"role": "assistant", "content": f"<think>\n{trace}\n</think>\n\n\\boxed{{{answer}}}"},
    ]

df_sft["messages"] = [to_messages(p, t, a)
                      for p, t, a in zip(df_train["prompt"], traces, df_train["answer"])]
```

`df_train` stays raw and immutable. `df_sft` is the derived training artifact, rebuildable from scratch.

### 4.4 Label masking via `assistant_only_loss=True`
Loss must be computed only on the assistant turn's tokens. We do NOT write a custom collator — TRL handles it:
```python
from trl import SFTTrainer, SFTConfig

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(..., assistant_only_loss=True),
    train_dataset=Dataset.from_pandas(df_sft[["messages"]]),
    eval_dataset=Dataset.from_pandas(df_sft_val[["messages"]]),
    processing_class=tokenizer,
)
```
`assistant_only_loss=True` finds assistant token spans through the chat template and sets every other token's label to `-100`.

### 4.5 Inference uses the same primitive
```python
inputs = tokenizer.apply_chat_template(
    [{"role": "system", "content": SYSTEM},
     {"role": "user",   "content": SCORER_WRAPPER + prompt}],
    add_generation_prompt=True,    # appends assistant opener (incl. <think>)
    return_tensors="pt",
)
```
Same SYSTEM and SCORER_WRAPPER as training → no train/eval skew.

---

## TASK 5 — LoRA Configuration

**Why:** Config choices directly control how strongly the model adapts and whether training is numerically stable.

### 5.1 Fix lora_alpha
`lora_alpha / r` = effective learning scale. Baseline has `alpha=16, r=32` → scale = **0.5** (updates halved before applying).
- **Use `alpha=64`** → scale = 2.0. Empirically proven better at r=32 for reasoning tasks.

### 5.2 Enable rsLoRA
rsLoRA uses `alpha / sqrt(r)` scaling instead of `alpha / r`, stabilizing gradient magnitudes at high ranks. Zero inference overhead.
- **Set `use_rslora=True`**

### 5.3 Drop dropout to 0.0
LoRA dropout hurts SFT performance. The low-rank structure is itself sufficient regularization.
- **Set `lora_dropout=0.0`** (baseline had 0.05)

### 5.4 Target modules
Keep the existing regex: `.*\.(in_proj|out_proj|up_proj|down_proj)$`
These are the Mamba/SSM projection layers. Transformer-style `q/k/v/o_proj` do not exist in this architecture.

### 5.5 Final config
```python
LoraConfig(
    r=32,
    lora_alpha=64,
    target_modules=r".*\.(in_proj|out_proj|up_proj|down_proj)$",
    lora_dropout=0.0,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    use_rslora=True,
)
```

---

## TASK 6 — Model Loading & Memory Optimization

**Why:** 31.6B params in bf16 ≈ 63GB. Add LoRA adapter params, optimizer states (Adam stores 2 fp32 copies per trainable param), and activations — you are near the 102GB ceiling. Optimization is required to fit a useful batch size.

### Subtasks
- 6.1 Load base model: `torch_dtype=torch.bfloat16`, `device_map={"": "cuda:0"}`
- 6.2 Apply LoRA: `model = get_peft_model(base_model, lora_config)`
- 6.3 Enable gradient checkpointing:
  ```python
  model.enable_input_require_grads()
  model.gradient_checkpointing_enable()
  ```
  Trades ~25% compute for significantly lower peak activation memory. Enables larger effective batch sizes.
- 6.4 Keep LoRA adapter params in float32 for numerical stability (base stays bf16)

---

## TASK 7 — Training Loop

**Why:** This is what actually teaches the model. Without it, you submit a zero-initialized adapter — identical to random noise applied on top of the base model.

### 7.1 Actual Implementation: HF Trainer (not TRL)
On Kaggle, `trl` package is unavailable. Instead, use `HF Trainer` with manual label masking.

#### TrainingArguments
```python
TrainingArguments(
    output_dir=CHECKPOINT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=2,        # effective batch = 8
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.1,
    bf16=True,
    gradient_checkpointing=True,
    logging_steps=20,
    eval_strategy="steps",
    eval_steps=100,
    save_strategy="steps",
    save_steps=500,                       # reduced to save VRAM
    save_total_limit=1,                   # keep only latest checkpoint
    save_only_model=True,                 # skip optimizer save (disk safety)
    report_to="none",
    remove_unused_columns=False,
    dataloader_num_workers=0,
)
```

#### Label Masking Strategy
Tokenize each example with `messages` column and manually mask prompt tokens:
```python
def tokenize_sft_messages(messages):
    # Build full text via chat template
    full_text = tokenizer.apply_chat_template(messages, add_generation_prompt=False)
    
    # Build prompt-only text (system + user, no assistant)
    prompt_msgs = [m for m in messages if m["role"] != "assistant"]
    prompt_text = tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True)
    
    # Tokenize both
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    full_ids = tokenizer(full_text, add_special_tokens=False, truncation=True, max_length=MAX_SEQ_LENGTH)["input_ids"]
    
    # Mask prompt tokens as -100 (ignored by loss)
    labels = full_ids.copy()
    labels[:len(prompt_ids)] = [-100] * len(prompt_ids)
    
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }

train_dataset = Dataset.from_list([tokenize_sft_messages(msg) for msg in df_sft_tr["messages"]])
val_dataset = Dataset.from_list([tokenize_sft_messages(msg) for msg in df_sft_val["messages"]])
```

#### DataCollator
Use `DataCollatorForSeq2Seq` to handle variable-length sequences:
```python
from transformers import DataCollatorForSeq2Seq

data_collator = DataCollatorForSeq2Seq(
    tokenizer=tokenizer,
    padding=True,
    label_pad_token_id=-100,
    return_tensors="pt",
)
```

#### Trainer
```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    data_collator=data_collator,
    processing_class=tokenizer,
)

trainer.train()
```

### 7.2 Why this differs from the baseline plan
| Aspect | Original Plan | Actual Implementation | Reason |
|---|---|---|---|
| Trainer | TRL SFTTrainer | HF Trainer | TRL not installed on Kaggle |
| Label masking | `assistant_only_loss=True` | Manual tokenization + -100 mask | No TRL available |
| Compute metrics | Custom `is_correct()` function | Eval loss only | Can add later; training itself works |
| Eval strategy | `eval_strategy="steps"` | `eval_strategy="steps"` | Same |
| Save strategy | `save_steps=100` | `save_steps=500, save_only_model=True` | Disk safety + VRAM optimization |

### 7.3 Multi-task sampling (future optimization)
Cipher (26%) dominates. Naive sampling over-trains cipher and under-trains word_problem (6%).
- **Current:** Equal sampling (works, but may be suboptimal)
- **Future:** Oversample minority categories OR use `WeightedRandomSampler`
- **Monitoring:** Log per-category accuracy every eval step to catch drift

---

## TASK 8 — Evaluation

**Why:** Loss going down does not guarantee accuracy going up on reasoning tasks. You need to know your actual score before submitting.

### Subtasks
- 8.1 Run `generate()` on full val set (1,425 examples)
- 8.2 Apply `is_correct()` to each prediction vs. ground truth
- 8.3 Report overall accuracy AND per-category breakdown
- 8.4 Inspect failure cases: is the failure in reasoning, output format, or answer extraction?
- 8.5 If a category is weak, increase its representation in the training mix

---

## TASK 9 — Submission Packaging

**Why:** Kaggle loads your adapter weights programmatically. The zip must contain exactly the right files with the right names.

### Subtasks
- 9.1 `model.save_pretrained(ADAPTER_PATH)` — saves adapter weights only
- 9.2 `tokenizer.save_pretrained(ADAPTER_PATH)` — saves tokenizer
- 9.3 Verify `adapter_config.json` has `"r": 32` (competition limit)
- 9.4 Zip: `adapter_config.json + adapter_model.safetensors + tokenizer.*`
- 9.5 Confirm zip size is within Kaggle's submission limit

---

## Decision Summary — Baseline vs. This Plan

| Decision | Baseline | This Plan | Reason |
|---|---|---|---|
| `lora_alpha` | 16 | **64** | Scale 0.5 → 2.0; stronger updates |
| `use_rslora` | False | **True** | Stabilizes gradients at r=32 |
| `lora_dropout` | 0.05 | **0.0** | Dropout hurts SFT; remove it |
| System prompt | Empty | **Reasoning + `\boxed{}`** | Steers output format |
| Answer targets | Raw CSV | **`\boxed{answer}`** | Matches scorer extraction |
| CoT in targets | No | **Yes (`<think>` traces)** | Proven accuracy improvement |
| Training loop | Missing | **SFTTrainer** | Required to actually train |
| Label masking | Missing | **Masked on prompt** | Removes noise from loss |
| Gradient checkpointing | Missing | **Enabled** | Fits 30B model at useful batch size |
| Eval metric | Loss only | **`is_correct()` accuracy** | Aligns with competition scorer |
| `MAX_NEW_TOKENS` | Undefined | **512** | Prevents generate() crash |
