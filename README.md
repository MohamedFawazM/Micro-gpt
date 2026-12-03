# MicroGPT — A GPT-2 Style Character-Level Language Model from Scratch

A small, readable implementation of a GPT-2 style decoder-only Transformer in PyTorch,
trained on the Tiny Shakespeare dataset. The architecture follows Andrej Karpathy's
[nanoGPT](https://github.com/karpathy/nanoGPT) / [build-nanogpt](https://github.com/karpathy/build-nanogpt)
and his "Let's build GPT" lecture; this project is a learning-oriented rebuild of that design,
not an original architecture.

It trains in about 15 minutes on a laptop RTX 5050 (8 GB VRAM).

## Architecture

```
Input tokens
    │
    ▼
Token Embedding (vocab_size → n_embd)
    +
Position Embedding (block_size → n_embd)
    │
    ▼
┌─────────────────────────────┐
│  Transformer Block × 6      │
│                             │
│  LayerNorm                  │
│      ↓                      │
│  CausalSelfAttention (6h)   │
│      ↓  (+ residual)        │
│  LayerNorm                  │
│      ↓                      │
│  MLP (384→1536→384, GELU)   │
│      ↓  (+ residual)        │
└─────────────────────────────┘
    │
    ▼
Final LayerNorm
    │
    ▼
LM Head Linear (n_embd → vocab_size, weights tied to token embedding)
    │
    ▼
Logits → softmax → next character
```

## Model Config

| Hyperparameter | Value | Notes |
|---|---|---|
| `block_size` | 256 | Context length (characters) |
| `n_layer` | 6 | Transformer blocks |
| `n_head` | 6 | Attention heads (head size 64) |
| `n_embd` | 384 | Embedding dimension |
| `dropout` | 0.2 | Regularization |
| `vocab_size` | 65 | Character-level, set from the dataset |
| **Parameters** | **10.77M** | vs GPT-2 small's 124M |

## Training Config

| Setting | Value |
|---|---|
| Batch size | 64 sequences × 256 tokens |
| Iterations | 5000 |
| Optimizer | AdamW (β = 0.9, 0.95), weight decay 0.1 on 2-D params only |
| Learning rate | 3e-4, 100-step linear warmup, cosine decay to 3e-5 |
| Gradient clipping | 1.0 |
| Precision | FP16 autocast + `GradScaler` on CUDA, FP32 on CPU |
| Data split | 90% train / 10% validation (1,003,854 / 111,540 characters) |

## Key Implementation Details

- **Weight tying**: the token embedding and LM head share one weight matrix (saves 65 × 384 ≈ 25K parameters here; the saving is much larger for GPT-2's 50K-token vocabulary).
- **Causal masking**: a lower-triangular mask ensures each position attends only to earlier positions.
- **Pre-LayerNorm**: normalization is applied before attention and the MLP, for more stable training than the original post-LN design.
- **Scaled residual init**: output projections (`c_proj`) are initialised with std `0.02 / sqrt(2 * n_layer)`.
- **Selective weight decay**: applied to weight matrices only, not to biases or LayerNorm parameters.
- **Best-checkpoint saving**: the weights with the lowest validation loss are saved to `micro_gpt_best.pt`, and `evaluate.py` loads that file.

## Results (Tiny Shakespeare)

Measured on one run, 5000 iterations, on a laptop RTX 5050 (8 GB). Results vary slightly from run to run because batches are sampled randomly.

| Metric | Value |
|---|---|
| Best validation loss | ~1.47 |
| Train loss (final) | ~1.03 |
| Perplexity (per character) | ~4.4 |
| Bits per character | ~2.14 |
| Training time | ~15 min |

A uniform random guess over 65 characters gives a loss of ln(65) ≈ 4.17. Training starts there and falls steadily.

**Overfitting note:** validation loss stops improving after roughly step 3500 while train loss keeps falling (~1.03 vs ~1.47). The model has 10.8M parameters and the dataset is only ~1 MB, so it begins to memorise. Saving the best-validation checkpoint handles this, and training much longer would not help.

### Sample output (prompt `ROMEO:`)

```
ROMEO:
I do beseech you save good wife; go on:
If you have well to desire your chamber'd friends,
And now the princess have got the queen
In the state of the poor of honour and earth.
```

The model learns the play format, character names and mostly real words, but the text does not stay coherent over longer spans. That is expected at this scale.

## Quick Start (Windows, PowerShell)

PyTorch does not yet publish wheels for the newest Python versions, so use **Python 3.12**.

```powershell
# 1. Create and activate a virtual environment
py -3.12 -m venv venv
venv\Scripts\activate

# 2. Install dependencies
#    For an NVIDIA RTX 50-series GPU, use the CUDA 12.8 build of PyTorch:
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install numpy

# 3. Check that PyTorch can see the GPU (should print True)
python -c "import torch; print(torch.cuda.is_available())"

# 4. Train (downloads Tiny Shakespeare automatically on first run)
python micro_gpt.py

# 5. Evaluate the best checkpoint
python evaluate.py
```

On Linux or macOS, activate the environment with `source venv/bin/activate` and install PyTorch with `pip install torch numpy`.

If no GPU is available the code falls back to the CPU, but the default config is slow there (many hours). For a CPU run, shrink the model in `Config`, for example `block_size=64, n_layer=4, n_head=4, n_embd=128, batch_size=32, max_iters=2000`.

## File Structure

```
Micro-gpt-main/
├── micro_gpt.py        # Model definition + training loop
├── evaluate.py         # Validation loss, perplexity, bits/char, prompt completions
├── requirements.txt
└── README.md
```

`input.txt` (the dataset) and `micro_gpt_best.pt` (the trained weights) are created when you train and are git-ignored.

## Possible Improvements

- Use `F.scaled_dot_product_attention` (FlashAttention) in place of the manual attention for speed.
- Add a `sample.py` that generates text from a custom prompt.
- Log and plot the training and validation loss curves.
- Add early stopping, or a larger dataset, to reduce overfitting.
- Try BPE tokenization instead of characters.

## References

- [Attention Is All You Need (Vaswani et al., 2017)](https://arxiv.org/abs/1706.03762)
- [Language Models are Unsupervised Multitask Learners — GPT-2 (Radford et al., 2019)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Karpathy's nanoGPT](https://github.com/karpathy/nanoGPT) and [build-nanogpt](https://github.com/karpathy/build-nanogpt)
- [Tiny Shakespeare dataset (char-rnn)](https://github.com/karpathy/char-rnn)
