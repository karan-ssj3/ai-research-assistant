# Knowledge Base — Understanding the Nemotron Fine-tuning Challenge
## The WHY and HOW behind everything

---

## 1. What is fine-tuning, really?

Think of a pretrained LLM like a brilliant intern who has read the entire internet. They know everything — history, math, coding, logic — but they've never worked at your specific company. Fine-tuning is onboarding: you show them hundreds of examples of exactly how YOUR company wants work done, and they adjust their habits accordingly.

The key insight: **you are not teaching the model new knowledge. You are steering behavior it already has.**

When you fine-tune Nemotron to solve Alice's Wonderland puzzles, the model already knows how to do XOR operations, base conversions, and unit math. You're teaching it:
- To recognize that THIS format of prompt needs THAT style of reasoning
- To always wrap its final answer in `\boxed{}`
- To show its work step-by-step before answering

---

## 2. Why LoRA instead of fine-tuning the whole model?

### The full fine-tuning problem
Nemotron has 31.6 billion parameters. In bf16 (2 bytes per param), just storing the weights takes ~63GB. Now add:
- **Gradient storage** during backward pass: another ~63GB
- **Adam optimizer states** (2 fp32 copies of every trainable param): ~250GB

Total: ~376GB. You have 102GB. Full fine-tuning is physically impossible here.

### What LoRA does
LoRA (Low-Rank Adaptation) is a clever approximation. Instead of updating the full weight matrix `W` (size d×d), it learns two small matrices:
- `A` of size (d × r) — maps into a low-dimensional space
- `B` of size (r × d) — maps back out

The actual update applied to the model is `B × A`, which has the same shape as `W` but was computed through a bottleneck of rank r. With r=32 and d=4096, you're learning 2 × (4096 × 32) = 262,144 parameters instead of 4096² = 16,777,216. That's **64× fewer**.

**The analogy:** Imagine a full-resolution painting vs. a low-rank SVD compression of it. You can't represent every pixel perfectly, but you can capture the most important patterns. LoRA bets that "what the model needs to learn for this task" lives in a low-dimensional subspace of weight-space.

### Why this works
Research has found that the changes needed to fine-tune a model for a specific task tend to have low intrinsic rank. The model doesn't need to globally reshape all 31.6B parameters — it just needs targeted nudges in specific layers.

---

## 3. The Mamba/SSM architecture — why it matters

Most LLMs (GPT-4, Llama, Mistral) are Transformers. Nemotron-3-Nano is a **hybrid**: some layers are standard Transformer attention, but many use **Mamba/SSM (State Space Model)** layers instead.

### What's different about SSM layers?
Transformers use self-attention: every token attends to every other token. This is powerful but expensive — it scales quadratically with sequence length (2× longer sequence = 4× more compute).

SSMs instead maintain a **hidden state** (like a running summary) that gets updated as each token is processed. They process sequences in linear time and don't need a KV cache at inference.

Think of it like this:
- **Transformer attention** = a student re-reading the entire test before answering each question
- **Mamba SSM** = a student building up a mental model as they read, using that running summary to answer

### Why it matters for LoRA
Transformers have explicit `q_proj`, `k_proj`, `v_proj`, `o_proj` layers (the attention matrices). Mamba layers have different projections: `in_proj`, `out_proj`, `up_proj`, `down_proj`. The baseline's LoRA target regex correctly targets these Mamba-specific layer names. If you used the transformer targets, the LoRA adapters would find nothing to attach to.

### The tradeoff for reasoning
SSMs are faster and more memory-efficient, but they can struggle with tasks that require precisely copying information from earlier in the context (like pattern matching in cipher puzzles). Nemotron's hybrid design — using both SSM and attention layers — is specifically designed to get the best of both.

---

## 4. Why data formatting is the single most important step

Here's a mental model: **the model learns to predict the next token given all previous tokens.** Loss = how surprised the model was by each token in the completion.

If your training target for a cipher puzzle is just `\boxed{01001011}`, the model learns:
> "After seeing a puzzle, produce `\boxed{<8-bit binary string>}`"

If your training target includes chain-of-thought:
```
<think>
The rule maps each bit: 0→1, 1→0 (NOT), then shift left by 1.
Input: 00101111
NOT:   11010000
Shift: 10100001... wait, let me recheck.
</think>
\boxed{11010000}
```

The model learns:
> "After seeing a puzzle, reason through it step by step, verify your work, then produce a boxed answer"

The CoT version produces dramatically better answers on new puzzles because the model has learned the **reasoning process**, not just the input-output mapping.

### The label masking detail
The loss is summed over ALL tokens in the sequence. If you include the prompt in the loss computation, you're training the model to be surprised when it doesn't predict the question it was asked — which is meaningless signal. Masking the prompt tokens (setting their labels to -100, which PyTorch ignores) means the model only learns from the completion tokens: its own reasoning and the final answer.

---

## 4.5 Implementation Reality: Manual Label Masking on Kaggle

On the Kaggle competition platform, TRL (Training Reinforcement Learning) is not installed. Rather than adding it as a dependency, we implement label masking manually using HF Trainer.

### The approach
Each training example is tokenized with three steps:
1. **Tokenize the full chat sequence** (system + user + assistant)
2. **Tokenize the prompt-only sequence** (system + user, with `add_generation_prompt=True`)
3. **Create labels by masking the prompt:** Copy the full token IDs as labels, then set the first `len(prompt_ids)` tokens to `-100`

During training, PyTorch's cross-entropy loss ignores tokens with label `-100`, so only the assistant response is trained.

### Why this works
The chat template's `add_generation_prompt=True` parameter adds the exact tokens that introduce the assistant turn (including the special `<think>` prefix that Nemotron was post-trained with). Because we tokenize both sequences identically, the alignment is exact: the prompt tokens appear at the same byte offsets in both sequences, so masking by index is safe.

**Verification:** Before training, confirm `full_text.startswith(prompt_text)` — if it doesn't, the masking boundary is wrong.

### Advantage
No external dependency, fully transparent, and **identical results to TRL's `assistant_only_loss=True`**. The manual approach is actually more debuggable because you can inspect the exact masked sequence.

---

## 5. Why lora_alpha matters (and why the baseline gets it wrong)

When the model makes a forward pass, the LoRA contribution to any layer is:
```
output = W_frozen(x) + (lora_alpha / r) × B(A(x))
```

The `(lora_alpha / r)` term is a scalar multiplier on the LoRA update. With the baseline's `alpha=16, r=32`:
```
scale = 16/32 = 0.5
```

Every LoRA update is halved before being applied. The model is "whispering" its adjustments instead of speaking clearly. Training still works, but converges slowly and may not fully adapt.

With `alpha=64, r=32`:
```
scale = 64/32 = 2.0
```

LoRA updates are doubled. The adapters have a louder voice in the model's output.

### rsLoRA
Standard LoRA scale = `alpha / r`. As r grows, this gets smaller (you get quieter). rsLoRA uses `alpha / sqrt(r)` instead. At r=32: `sqrt(32) ≈ 5.7` instead of `32`. Much larger effective scale, and it stays stable as rank increases. This is why rsLoRA is recommended at high ranks.

---

## 6. What the training loop is actually doing

Every training step:
1. Take a batch of (puzzle prompt + CoT completion) examples
2. Feed the full sequence through the model
3. Compute cross-entropy loss only on completion tokens: "how surprised was the model by each token of the answer?"
4. Backpropagate gradients through the LoRA adapters (the frozen base model layers don't accumulate gradients)
5. Adam optimizer nudges the adapter weights in the direction that reduces loss

After 8,075 examples × 3 epochs = ~24,000 gradient steps, the adapters have been shaped to make the model produce answers that look like your training targets.

### Why cosine LR with warmup?
- **Warmup:** At the start, the adapters are random noise. If you use a large learning rate immediately, you overshoot good values immediately. Warmup starts with a tiny LR (1/warmup_steps of the target) and linearly ramps up. This lets the adapters "find their bearings" before taking large steps.
- **Cosine decay:** After warmup, the LR smoothly decays following a cosine curve. The model takes large steps early (when far from a good solution) and small, precise steps late (when fine-tuning the details). This consistently outperforms constant or step-decay schedules.

### Why gradient accumulation?
You want an effective batch size of 8 (more gradient signal per step = more stable training). But a batch of 8 sequences each 1024 tokens long might not fit in VRAM at once. Gradient accumulation processes batches of 4 and accumulates their gradients before taking one optimizer step — simulating a batch of 8 without needing the memory for 8 at once.

---

## 7. What gradient checkpointing does

During the forward pass, PyTorch stores all intermediate activations so it can compute gradients during the backward pass. For a 31.6B model with long sequences, these activations alone can consume 20-40GB.

Gradient checkpointing discards most activations after the forward pass, then **recomputes them on demand** during the backward pass. You pay for each activation twice in compute, but only need to store a small fraction at any moment.

**Analogy:** Instead of memorizing your entire work-through of a math problem, you just memorize the key "checkpoints" and re-derive the rest when needed. Slower, but uses far less "working memory."

---

## 8. Why the scoring function matters for training decisions

The competition scores with:
1. Exact string match (case-insensitive, normalized)
2. Relative error < 0.1% for numeric answers

This has direct implications:
- If the model outputs `\boxed{42.00}` and the answer is `42`, it passes (normalized float == int)
- If the model outputs `\boxed{42}` followed by extra text and the answer is `42`, it passes (correct `\boxed{}` extraction)
- If the model outputs `the answer is 42` (no `\boxed{}`), it falls back to last-number extraction — still passes, but fragile
- If the model outputs a long explanation with `42` buried in the middle, the last-number fallback may pick the wrong number

This is why the system prompt must explicitly instruct the model to always use `\boxed{}`. The scorer is strict about extraction but forgiving about precision. Design your training targets to consistently trigger the extraction path.

---

## 9. The 6 puzzle types — what each one tests

| Category | What the model must understand | Answer format | Example answer | Key challenge |
|---|---|---|---|---|
| **Bit Manipulation** | Parse binary, apply XOR/AND/OR/shift operations | 8-bit binary string | `10010111` | Binary arithmetic + rule identification |
| **Numeral System** | Convert to/from Roman numerals or other bases | Roman numeral string | `XCIX`, `LXVII` | Memorized encoding rules |
| **Unit Conversion** | Infer a hidden conversion factor from examples | Decimal number | `16.65`, `154.62` | Linear regression from 2-3 data points |
| **Algebraic** | Solve for variables in equations | Decimal number | `43.43`, `91.84` | Symbolic manipulation |
| **Cipher** | Identify a hidden symbol-transformation rule from examples | Arbitrary symbol string | `@&`, `[]|`, `\&[[` | Pattern induction — format is unpredictable |
| **Word Problem** | Reason about actions/events described in natural language | Short text phrase | `cat imagines book` | Language understanding — format is unpredictable |

**Critical point:** The model does not need to convert or normalize the answer format. Each puzzle prompt already demonstrates the expected format through its input→output examples. The model's job is to apply the same pattern to the new input and output in the same form.

For training targets, wrap the raw CSV answer directly into `\boxed{}` — no transformation needed:
- `\boxed{10010111}` — binary string as-is
- `\boxed{XCIX}` — Roman numeral as-is
- `\boxed{16.65}` — decimal as-is
- `\boxed{cat imagines book}` — text phrase as-is

**Hardest categories:** Cipher and Word Problem — because the answer format is not fixed. Bit manipulation always outputs 8-bit binary; Roman numerals always output a known alphabet. But cipher outputs could be any combination of symbols, and word problem outputs are free-form phrases. The model must infer format purely from the in-context examples.

Each category needs slightly different reasoning skills. Training on all categories together forces the model to generalize its reasoning process rather than memorizing category-specific tricks.

---

## 10. Why validation accuracy beats validation loss

Cross-entropy loss measures: "on average, how many bits did it take to encode the completion?" This is a proxy for model quality, but it's not what the competition cares about.

A model could have low loss by producing grammatically perfect but numerically wrong answers. Example:
- Target: `\boxed{42}`
- Prediction: `\boxed{43}` — loss is very low (43 is a plausible next token after `\boxed{4`), but `is_correct()` returns False

Conversely, a model could have slightly higher loss but near-perfect `is_correct()` accuracy if it learns to produce clean boxed answers every time.

Always track both, but save checkpoints based on `is_correct()` accuracy. The checkpoint you submit should be the one with the highest val accuracy, not lowest val loss.

---

## 11. The submission mechanic — why only adapter weights?

The base model (Nemotron-3-Nano-30B) is provided to Kaggle separately. When scoring, Kaggle:
1. Loads the base model from their model repository
2. Loads your adapter from your submission zip
3. Merges them: `output = base_model(x) + adapter(x)`
4. Runs your merged model against the test set

You never submit the base model weights (63GB+). You only submit the adapter (~3.5GB). This is the entire business case for LoRA in competitions: full fine-tuning would require submitting the whole model.

The submission zip must contain exactly:
- `adapter_config.json` — tells PEFT the LoRA hyperparameters
- `adapter_model.safetensors` — the learned adapter weights
- `tokenizer.json` + `tokenizer_config.json` + `chat_template.jinja`

The `adapter_config.json` must have `"r": 32` — anything higher violates competition rules and will be rejected.

---

## 12. Checkpoint Status — What We've Proven Works

As of Apr 28, 2026, we've validated every step from environment setup through one-batch training:

### What works
- ✅ Triton/CUTLASS patching on Kaggle Blackwell GPU
- ✅ Nemotron-3-Nano loads in bf16 (31.6B params → 63GB)
- ✅ LoRA adapter attachment (880M trainable params, ~2.7% of base)
- ✅ Gradient checkpointing + gradient accumulation fit a 30B model at batch size 8 effective
- ✅ Manual label masking produces correct token sequences (verified via startswith check)
- ✅ One-batch forward pass and loss computation (loss=0.1192, batch shape (4, 372) valid)
- ✅ Tokenization: all 8,075 train + 1,425 val examples ready, max sequence 391 tokens

### What we learned
- **TRL unavailable on Kaggle:** Manual masking is a clean alternative; use HF Trainer + DataCollatorForSeq2Seq
- **Disk safety:** `save_only_model=True` + `save_total_limit=1` prevents the optimizer-save disk exhaustion error that crashed the first attempt
- **VRAM is tight:** 102GB is enough, but requires gradient checkpointing. Peak VRAM during training ~74.55GB allocated (sanity check)
- **Fallback traces are functional:** Category-specific reasoning traces (not teacher-generated) allow the pipeline to train end-to-end. Replacement with teacher traces is a future optimization.

### Known limitations
- **Reasoning traces:** Currently using fallback category-specific traces, not high-quality teacher-generated traces. This is a placeholder that makes the training loop runnable but likely limits final accuracy.
- **No custom eval metric:** Currently using eval loss only. A custom `compute_metrics()` function that applies `is_correct()` scoring would be better but is not blocking (can be added in evaluation phase).
- **Balanced sampling only:** Not yet using weighted sampling for category imbalance (cipher 26%, word_problem 6%). Equal sampling works but may be suboptimal.

### Ready for next session
Training can resume from `/kaggle/working/checkpoints/` on the next Kaggle session. Estimated remaining time: ~4–7 hours to complete 3 epochs (3,030 total steps). After training completes, run Task 8 (validation evaluation) and Task 9 (submission packaging).
