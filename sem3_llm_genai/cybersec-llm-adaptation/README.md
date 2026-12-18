# Domain LLM adaptation and inference optimization for cybersecurity standards

This project adapts `Qwen/Qwen2.5-7B-Instruct` to ten public cybersecurity and AI security standards and then benchmarks how to serve it. It asks two separate questions: does QLoRA fine-tuning improve factual answers about the standards, and which serving configuration best fits an interactive, single-request workload? Everything runs in one notebook, `cybersec_qlora_inference_optimization.ipynb`, on a single NVIDIA RTX PRO 6000 Blackwell (96 GB).

Two results stand out. Fine-tuning cut held-out loss by 33% and made answers complete, but it did not make more of them correct. And 4-bit NF4 quantization reduced estimated peak VRAM by 63% while delivering 44% fewer tokens per second than `bfloat16` (BF16) at batch size 1, which raised the cost per million tokens by 80% at a fixed GPU price.

## Contents

- [Part A: Data and baseline](#part-a-data-and-baseline)
- [Part B: Fine-tuning](#part-b-fine-tuning)
- [Part C: Inference optimization](#part-c-inference-optimization)
- [ML systems notes](#ml-systems-notes)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [How to run](#how-to-run)
- [Sources](#sources)

## Part A: Data and baseline

### 1. Corpus

- Ten public PDFs from NIST, MITRE, OWASP and FIRST, 597 pages in total.
- Text is extracted page by page with PyMuPDF, then filtered by length (at least 300 characters per page), deduplicated (SHA-256 on pages and paragraphs, 5-gram Jaccard at 0.85 on pages) and checked for language with `langdetect`.
- 584 pages remain. The length filter removed the most (12 pages); the language filter removed none.

### 2. Closed-book baseline

- The base model has 7.62 billion parameters, 28 layers and hidden size 3584. It uses grouped-query attention (GQA) with 28 query heads and 4 key/value heads.
- It is run in BF16 on three test prompts with no system prompt, greedy decoding and 150 new tokens.
- Result: 1 of 3 answers correct, none finished within the token limit, and one invented mechanism.

## Part B: Fine-tuning

### 3. Instruction dataset

- An external LLM (Claude Fable 5.2) generated 30 pairs per cleaned document using one fixed prompt: 10 factual, 10 procedural and 10 comparative.
- `generated_pairs_raw.jsonl` contains 300 pairs with `source` and `type` for auditing. The filter flagged seven answers for matching 15 or more consecutive words in the corpus. `instruction_dataset.jsonl` contains the remaining 293 pairs, unchanged except that only `instruction` and `response` are retained.
- The split is 234 training and 59 evaluation pairs (seed 42). Examples average 75.5 tokens.
- The three test prompts are taken from the evaluation split, and a check in the notebook confirms that none is in the training split.
- An AI-assisted spot-check of 12 pairs found three with 10–14 consecutive words matching the source.

### 4. Parameter-efficient fine-tuning (QLoRA)

- **Quantization:** freeze the base model, store its linear-layer weights in 4-bit NormalFloat (NF4) with double quantization, and use BF16 compute. The optimizer is paged 8-bit AdamW.
- **Low-rank updates:** attach rank-16 LoRA matrices to `q_proj` and `v_proj` in each of 28 layers. With alpha 32 the update scale is `32 / 16 = 2`. This adds 5,046,272 trainable parameters, 0.0663% of the original parameter count.
- **Response-only supervised fine-tuning (SFT):** format each pair with Qwen’s ChatML template. Mask prompt and padding labels with `-100` so only the assistant completion contributes to next-token cross-entropy. Pad dynamically to the longest sequence in each batch.
- **Training:** batch size 8, 512-token cap, peak learning rate `2e-4`, 10 warm-up steps and cosine decay. Three epochs (90 steps) took 24.2 seconds. Held-out loss fell from 3.5663 to 2.3884, a 33% drop.

### 5. Answer quality: baseline vs. QLoRA

Both models answered the same three held-out questions using greedy decoding and a 150-token limit. Each answer was rated by an LLM judge (Claude Fable 5.2) against the reference answer and the cleaned source text, separately from validation loss and word-overlap F1.

| Criterion | How it was judged | BF16 baseline | NF4 + LoRA |
| :--- | :--- | :--- | :--- |
| Factual correctness | Did the central claim match the standard? | 1 of 3 | 1 of 3 |
| Domain terminology | Did the answer use the standard’s distinguishing terms accurately? | 0 of 3 | 0 of 3 |
| Completeness | Did it finish within 150 tokens and address the question, regardless of accuracy? | 0 of 3 | 3 of 3 |
| Hallucinations | Did it introduce an unsupported claim or mechanism? Lower is better. | 1 of 3 | 2 of 3 |

**The adapter finished more answers without getting more of them right.**

- **GOVERN (NIST CSF 2.0):** the adapter gave a correct one-sentence answer in generic wording and omitted supply chain risk management, organizational context and roles.
- **Zero trust (NIST SP 800-207):** the baseline stopped before explaining micro-segmentation. The adapter finished but invented a distinction about least privilege.
- **RONI (NIST AI 100-2):** both misrepresented the method, which excludes a training sample if adding it reduces model accuracy. The baseline invented a “Region of Interest”, and the adapter invented an iterative loop that removes samples outside the region.

These are qualitative ratings on three examples, not estimates of accuracy across all 59 evaluation questions. The comparison also changes base precision, so it does not isolate the adapter’s effect.

## Part C: Inference optimization

All three steps use the BF16 base model without the adapter, greedy decoding unless stated, 150 new tokens and batch size 1.

### 6. Decoding strategies

- Greedy, beam search (4 beams), top-k, top-p and three temperatures were run on the same three prompts.
- No strategy resolved the RONI error. On that prompt, all seven settings produced a different invented explanation.
- Beam search was 32% slower than greedy (45.79 against 67.28 tokens/s) and introduced a factual error. The sampling strategies ran within about 6% of greedy.
- Choice: greedy, because it is deterministic and fast.

### 7. Speculative decoding: draft and verify

- Draft model: `Qwen/Qwen2.5-0.5B-Instruct`. Target: the 7B base model.
- The draft proposes at most 3 tokens per round (`num_assistant_tokens = 3`, constant schedule); the library default is 20.
- Throughput was 0.78× of plain greedy (52.37 against 67.28 tokens/s), and it was slower on all three prompts (0.79×, 0.76×, 0.78×). The draft adds 0.99 GB of GPU memory.
- None of the three outputs matched plain greedy word for word. The cause is unverified.

### 8. 4-bit quantization and cost

Ten held-out prompts were run on three configurations.

| Configuration | Peak VRAM (GB) | Throughput (tokens/s) | Cost per 1M tokens (₹) |
| :--- | ---: | ---: | ---: |
| BF16 | 15.25 | 68.44 | 48.70 |
| NF4 | 5.59 | 38.10 | 87.50 |
| NF4 with speculative decoding | 6.58 | 40.16 | 83.01 |

**How the numbers are measured**

- **Throughput:** total generated tokens divided by total generation time. After a warm-up, CUDA synchronization brackets each generation call. The time includes prompt processing (prefill) and autoregressive decoding, and excludes model loading and tokenization.
- **Peak VRAM:** model footprint plus the increase in peak PyTorch allocation during generation. It is an estimate, not total device memory.
- **Cost:** ₹12/hour is a fixed A100 reference rate, not a Blackwell rental quote.

```text
Cost per million output tokens = 1,000,000 × hourly rate / (3,600 × tokens per second)
```

**Deployment choice.** BF16 greedy for this workload. NF4 is the lowest-memory option, but a GPU serving it at 38.10 tokens/s would have to cost less than **₹6.68/hour** to beat BF16 at ₹12/hour, assuming unchanged throughput. A different GPU would need its own benchmark.

**Speculative decoding on the NF4 model.** In this run it was 5% faster than NF4 alone (40.16 against 38.10 tokens/s). That gap comes from a single run, and an earlier run of the same configuration ordered the two rows the other way, so it is not evidence of a speed-up. Both NF4 rows are about 41% to 44% slower than BF16.

## ML systems notes

### Memory capacity vs. bandwidth

Fitting the weights in VRAM answers a capacity question. Token latency also depends on memory traffic, compute and kernel launches. NF4 reduces weight traffic but requires decoding the packed values for computation. The benchmark measures the net slowdown, not how much time each operation took.

### KV-cache sizing

GQA shares one key/value head across seven query heads. With BF16 keys and values, the theoretical cache per token per sequence is:

```text
2 (K and V) × 28 layers × 4 KV heads × 128 dimensions × 2 bytes = 56 KiB
At 8,192 cached tokens: 448 MiB per sequence, or 14 GiB for 32 sequences.
```

This is a capacity estimate, not a measured allocation. It excludes padding, allocator overhead and workspaces. Quantizing model weights does not automatically quantize the KV cache.

### When speculation breaks even

Measure the cost of a full round against the time plain greedy would take to emit the same number of tokens. For sequential drafting and verification, speculation helps when:

```text
(mean drafting time + mean verification time + mean overhead) / mean tokens emitted per round
    < plain greedy time per output token
```

Count accepted proposals **and** any correction or bonus token emitted by the target. The benchmark did not record acceptance rates, round timings or the draft model’s standalone speed, so the cause of the slowdown on the BF16 target is not established. One hypothesis to test: the draft has 24 layers against the target’s 28, so at batch size 1 it may not be much faster per token despite having about 15 times fewer parameters.

### Implementation notes

- **Tokenizer compatibility:** the draft and target share 151,665 tokenizer entries but have 151,936 and 152,064 embedding rows. The notebook checks the token-to-ID mapping and pads the draft table for the assisted-generation implementation.
- **Parameter accounting:** packed NF4 storage can place two weights in one byte. Counting stored tensor elements therefore undercounts the model, so the trainable fraction uses the original 7.62B parameter count instead.
- **No system prompt:** Qwen’s chat template adds a default system turn. The notebook removes it so that every run uses the user turn only.

## Limitations

- The baseline and adapter are compared on three prompts only.
- The reference answers were written by the same generator as the training answers, which favours the adapter's style.
- 107 of the 293 kept answers share a run of 8 to 14 consecutive words with the source text.
- Speed figures are single runs at batch size 1.
- The quality score used in the benchmarks is word overlap with a reference answer. It is not a measure of correctness.
- The hourly rate is a reference rate for a different GPU, so the cost figures are relative, not absolute.

## Next steps

| Experiment | Design | Decision metric |
| :--- | :--- | :--- |
| Separate precision from adaptation | Compare BF16, NF4 and NF4 + LoRA on all 59 evaluation questions. Reserve a fresh section-level holdout before further tuning. | Required facts covered, unsupported claims and truncation rate |
| Domain-adaptive continued pretraining (CPT) | Compare SFT alone with CPT → SFT using the same instruction pairs. Exclude held-out sections from both stages. Treat the small corpus as a pilot. | Domain accuracy and regression on general instruction following |
| Retrieval-augmented generation (RAG) | Compare closed-book answers with hybrid BM25 and dense retrieval, then add a cross-encoder reranker. Retrieve versioned clauses and require citations. | Recall@k, citation support and abstention on unanswerable questions |
| Drafter distillation | Compare the 0.5B draft with a smaller distilled model and a target-specific feature drafter such as [EAGLE-3](https://arxiv.org/abs/2503.01840). Trace the first differing greedy token. | Accepted tokens per round, verification latency and end-to-end speedup at matched quality |
| Production serving | Sweep request concurrency and context length with continuous batching and paged KV-cache management. Profile prefill and decode separately. | p95 time to first token (TTFT), inter-token latency (ITL) and **goodput**: requests per second meeting both latency targets |

## How to run

1. Use a machine with an NVIDIA GPU. The BF16 model needs about 16 GB of GPU memory.
2. Put `generated_pairs_raw.jsonl` next to the notebook.
3. Change the model cache path in `load_base_model` and `load_4bit_model` to a folder on your machine.
4. Run the cells in order. The notebook downloads the PDFs and the models.

## Sources

| Document | Publisher |
| :--- | :--- |
| [Cybersecurity Framework (CSF) 2.0](https://nvlpubs.nist.gov/nistpubs/CSWP/NIST.CSWP.29.pdf) | NIST |
| [SP 800-61 Rev. 3, Incident Response Recommendations](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf) | NIST |
| [SP 800-207, Zero Trust Architecture](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-207.pdf) | NIST |
| [AI 100-2e2025, Adversarial Machine Learning](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-2e2025.pdf) | NIST |
| [SP 800-218A, Secure Software Development Practices for Generative AI](https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-218A.pdf) | NIST |
| [AI 600-1, Generative AI Profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) | NIST |
| [SP 800-115, Technical Guide to Information Security Testing and Assessment](https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-115.pdf) | NIST |
| [ATT&CK: Design and Philosophy](https://attack.mitre.org/docs/ATTACK_Design_and_Philosophy_March_2020.pdf) | MITRE |
| [Application Security Verification Standard 4.0.3](https://raw.githubusercontent.com/OWASP/ASVS/v4.0.3/4.0/OWASP%20Application%20Security%20Verification%20Standard%204.0.3-en.pdf) | OWASP |
| [CVSS v4.0 Specification](https://www.first.org/cvss/v4-0/cvss-v40-specification.pdf) | FIRST |
