# VQ-VAE + Causal Transformer: End-to-End Autoregressive Face Generation

> Translating pixels into language — and teaching a Transformer to speak it.

A complete, two-stage generative AI pipeline built from scratch in PyTorch. Raw 64×64 CelebA face images are compressed into sequences of 64 discrete integers via a Vector Quantized Variational Autoencoder, then a causal Mini-GPT learns the statistical grammar of those sequences to autoregressively hallucinate novel human faces — one token at a time.

This architecture mirrors the foundational design of OpenAI's original DALL·E.

---

## Table of Contents

- [Motivation](#motivation)
- [System Architecture](#system-architecture)
- [Key Engineering Decisions](#key-engineering-decisions)
- [Results](#results)
- [Compressing the Mini-GPT](#compressing-the-mini-gpt)
- [Failure Analysis & Limitations](#failure-analysis--limitations)
- [Future Directions](#future-directions)
- [Setup & Reproduction](#setup--reproduction)
- [Documentation](#documentation)

---

## Motivation

Standard generative models face a brutal tradeoff: Autoencoders produce disjointed latent spaces that cannot generate new content, and Variational Autoencoders suffer from **Posterior Collapse** when paired with powerful decoders — the network learns to ignore the latent bottleneck entirely, rendering it useless.

The VQ-VAE escapes both failure modes by abandoning continuous probability distributions in favor of a rigid, discrete codebook. Once images are tokenized as sequences of integers, the full generative power of causal Transformers — architectures designed natively for sequences — becomes available for image synthesis.

---

## System Architecture

The pipeline is split into two sequential phases.

### Phase 1 — Spatial Tokenization (VQ-VAE)

The VQ-VAE compresses each 64×64 RGB image into an 8×8 grid of discrete integer indices drawn from a learned codebook of 512 visual words.

```
Input Image [3, 64, 64]
      │
      ▼
Strided Conv Encoder  →  [256, 8, 8] continuous feature map
      │
      ▼
Vector Quantizer (L₂ nearest-neighbor lookup)
      │  ← Straight-Through Estimator bridges gradient gap
      ▼
Discrete Index Grid  [8, 8]  ← 64 tokens from a vocab of 512
      │
      ▼
Transposed Conv Decoder  →  Reconstructed Image [3, 64, 64]
```

**Loss Function (3 components):**

| Loss | Purpose |
|------|---------|
| Reconstruction (MSE) | Trains encoder + decoder end-to-end |
| Codebook Loss | Pulls dictionary vectors toward encoder outputs |
| Commitment Loss | Prevents encoder outputs from drifting erratically |

**EMA Codebook Updates** replace standard gradient-descent optimization of the dictionary. The codebook is updated as an online K-Means clustering problem using an Exponential Moving Average (decay = 0.99) with Laplace smoothing. This prevents codebook collapse, though about 4% of the codes still end up unused.

---

### Phase 2 — Sequence Modeling (Mini-GPT)

The 8×8 token grids are flattened into 1D sequences of length 64. A decoder-only causal Transformer learns to predict the next visual token given all previous ones — exactly as a language model predicts the next word.

```
[SOS, 42, 112, 7, 501, 18, ...]  ← sequence of 64 visual tokens
           │
           ▼
      Token Embedding (vocab: 513)
    + Positional Embedding (positions: 0–63)
           │
           ▼
    6× Transformer Blocks
    (8 attention heads, FF dim 1024, causal mask)
           │
           ▼
    Linear → 513 logits → Cross-Entropy Loss
```

**Inference** uses temperature sampling + multinomial selection to introduce controlled diversity, preventing the model from always generating a single generic "average" face.

---

## Key Engineering Decisions

### The Straight-Through Estimator (STE)

The argmax nearest-neighbor lookup is not differentiable — its gradient is zero or undefined everywhere, which would sever the backpropagation chain and make the encoder entirely untrainable.

The STE bypasses this using a single tensor operation:

```python
quantized = encoder_output + (quantized - encoder_output).detach()
```

During the forward pass, this evaluates to `quantized` as expected. During the backward pass, PyTorch ignores the detached term and routes gradients directly from the decoder to the encoder, as if the quantizer never existed.

### EMA Codebook vs. Adam Optimizer

Early training with the Adam optimizer resulted in immediate codebook collapse. Momentum-based updates violently shift active vectors while unused vectors receive no gradients and become permanently stranded. The fix: remove the optimizer from codebook updates entirely and replace it with EMA + Laplace smoothing.

**Result: 491/512 codebook vectors are used in the final model.**

### 8×8 Latent Grid

The 8×8 spatial compression was a deliberate tradeoff:

- Flattens to **64 tokens** — computationally efficient for Transformer attention (O(N²))
- A 16×16 grid would produce 256 tokens, requiring **16× more memory and compute**
- A 4×4 grid (16 tokens) is too aggressive — an entire face cannot be described in 16 patches

### Mixed Precision + GradScaler

Training runs under `torch.autocast` (fp16 for matrix multiplications, fp32 for loss accumulation). A `GradScaler` inflates gradients before the backward pass to prevent underflow, then rescales before the optimizer step. Effective result: ~2× batch size increase and significant speedup via GPU Tensor Cores.

### DataParallel Safety Pattern

`nn.DataParallel` wraps the model in a `.module` container, breaking direct references to internal layers (e.g., the codebook embedding matrix). All checkpoint saves and codebook extractions use a defensive unwrapping pattern:

```python
base_model = model.module if hasattr(model, 'module') else model
```

---

## Results

### VQ-VAE Training

| Metric | Value |
|--------|-------|
| Normalized MSE Reconstruction Loss | 0.0566 |
| Codebook Utilization | **491 / 512 (95.9%)** codes used across all 202,599 encoded images |
| Active Epochs | 25 |
| Update Strategy | EMA + Laplace Smoothing |

**Reconstruction & VQ Codebook loss curves:**

![Reconstruction Loss](images/vqvae_loss_curves.png)

> The reconstruction MSE (left) decays sharply and reaches **0.0566** after 25 epochs. The VQ Codebook loss (right) rises slightly in the first epochs (0.037 → ~0.055) and then stays flat. A flat, small VQ loss means the EMA-updated codebook is tracking the encoder outputs. (An earlier run showed this loss growing from 0.34 to ~20; that was a bug, not healthy spreading: under `nn.DataParallel` the EMA buffers were re-assigned instead of updated in-place, so the codebook never trained. See the fix in `VectorQuantizerEMA.forward`.)

**Codebook utilization histogram (final epoch):**

![Codebook Histogram](images/codebook_histogram.png)

> Most of the 512 codes are used; a few indices (mostly in the 440–510 range) are unused or nearly unused, so about 4% of the codebook is effectively dead. The distribution is clearly non-uniform: a handful of codes are used far more often than the rest, which likely correspond to common patches such as background and skin tones. Dead-code reset was not implemented, so these entries stay unused.

### Mini-GPT Training

| Metric | Value |
|--------|-------|
| Final Cross-Entropy Loss | **3.5011** |
| Random-Guess Baseline | 6.24 (= −ln(1/512)) |
| Effective Vocabulary at Inference | ~33 likely tokens per step (e^3.5011) |
| Training Epochs | 10 |

A loss of 3.5011 against a random baseline of 6.24 demonstrates the Transformer successfully learned the spatial grammar of human faces — understanding that hair tokens appear at the edges of the sequence, and eye/nose/mouth tokens cluster in the center.

**Mini-GPT training log** (from an earlier run, before I fixed the codebook bug, so it ends at 3.1491 and not 3.5011):

![GPT Training Log](images/gpt_training_log.png)

### Generated Faces

The system generates structurally coherent faces with correct bilateral symmetry, accurate relative placement of eyes, nose, and mouth, and separated foreground/background regions — purely from autoregressive prediction of 64 integers.

![Generated Faces](images/ai_imagined_faces.png)

> 16 entirely novel faces autoregressively hallucinated from a single SOS token. The model successfully learned bilateral facial symmetry, correct relative positioning of eyes/nose/mouth, coherent hair and skin color regions, and foreground/background separation — using only a sequence of 64 discrete integers. No face in this grid exists in the CelebA dataset.

*The painterly softness is a mathematically expected consequence of MSE optimization — see [Failure Analysis](#failure-analysis--limitations) below.*

---

## Compressing the Mini-GPT

I wanted to see how much smaller I can make the Mini-GPT before its predictions get worse.

**This is a retrained model.** I did not save the original Mini-GPT, so this is not the model behind the 3.5011 result above. I trained the same model again with the same settings (10 epochs), but on my Mac's GPU in full precision, and I kept 10% of the faces (20,259) out of training. The retrained model gets a cross-entropy of 3.4274 on the training faces and 3.4820 on the held-out faces.

What I tried:

- **INT8:** store the weights of the `nn.Linear` layers in 1 byte instead of 4 (PyTorch dynamic quantization).
- **Pruning:** set the smallest 30% or 50% of the Linear weights to zero.
- **Fine-tuning (ft):** 100 more training steps after pruning (about 1/7 of an epoch), keeping the pruned weights at zero. I gave the baseline the same 100 steps so the comparison is fair.

| Model | Parameters | Non-zero | Size (MB) | CPU latency (ms) | Held-out cross-entropy |
|---|---|---|---|---|---|
| Baseline | 5.02M | 5.02M | 20.09 | 28.9 | 3.4819 |
| Baseline + ft | 5.02M | 5.02M | 20.09 | 28.7 | 3.4724 |
| INT8 | 5.02M | 4.97M | 10.27 | 105.2 | 3.4821 |
| Prune 30% | 5.02M | 3.92M | 20.09 | 27.1 | 3.4885 |
| Prune 30% + ft | 5.02M | 3.92M | 20.09 | 27.7 | 3.4753 |
| Prune 50% | 5.02M | 3.18M | 20.09 | 27.9 | 3.5511 |
| Prune 50% + ft | 5.02M | 3.18M | 20.09 | 28.2 | 3.4922 |

Latency is the average time for one forward pass on 16 sequences, using one CPU thread on an Apple M1. The cross-entropy in the table uses 5,000 of the held-out faces.

![Cross-entropy vs model size](images/compression_plot.png)

**What worked:** INT8 cut the file size almost in half and the cross-entropy barely changed. Pruning 30% of the Linear weights also cost very little.

**What did not:** INT8 was about 3.6 times slower on my Mac. It may behave differently on another CPU, but I have not tested that. Pruning did not make the file smaller or the model faster, because the zeros are still stored and multiplied like any other number. Fine-tuning helped the pruned models, but the baseline with the same extra steps was still the best, so pruning itself did not improve anything.

**Limitations:**

- INT8 only covers the feed-forward and output layers, about 65% of the parameters. PyTorch's `nn.MultiheadAttention` is not converted by dynamic quantization, so the attention weights stay in 32-bit. Pruning also skips the query, key and value weights.
- The VQ-VAE was trained on all the faces, including the held-out ones. Only the Mini-GPT has not seen them.

To run it: `python train_gpt.py` trains the model, and `python compress.py` makes the numbers and the plot.

---

## Failure Analysis & Limitations

**Blurriness (MSE Pixel Averaging)**
The VQ-VAE decoder is trained with Mean Squared Error. MSE heavily penalizes misaligned sharp edges (a dark pixel one position to the left of where it should be incurs a massive squared penalty). The network learns to hedge: instead of guessing the exact position of a hair strand, it outputs a smooth medium-brown blur. Sharpness is sacrificed for a statistically safe average.

**Resolution Ceiling (Transformer Sequence Length)**
Generating 256×256 images with this architecture would require a 32×32 latent grid — a sequence of 1,024 tokens. Transformer attention scales as O(N²), so a 1,024-token sequence demands 256× more memory than a 64-token sequence. The architecture is fundamentally bottlenecked by context length.

**Loss of High-Frequency Detail**
Individual hair strands, freckles, and specular eye highlights are averaged out at the compression stage. Each discrete token is responsible for an 8×8 pixel patch — storing the exact arrangement of 64 pixels inside a single vocabulary word is mathematically impossible.

---

## Future Directions

| Upgrade | Limitation Addressed | Mechanism |
|---------|---------------------|-----------|
| **VQGAN** | MSE blurriness | Replaces MSE with Perceptual Loss (LPIPS) + PatchGAN discriminator, forcing sharp textures |
| **VQ-VAE-2** | Resolution ceiling | Hierarchical top/bottom codebooks — global structure and fine detail compressed separately |
| **DALL·E** | Lack of text control | Prepend text token sequence to visual token sequence; train joint Transformer |
| **Latent Diffusion** | Slow autoregressive inference | Replace token-by-token generation with a U-Net denoising process in continuous latent space |

---

## Setup & Reproduction

```
train_vqvae.py    VQ-VAE training, token extraction, first Mini-GPT and face generation (Kaggle)
train_gpt.py      retrains the Mini-GPT with a held-out set
compress.py       INT8 and pruning experiment
data/             8x8 token latents and the train/held-out split
models/           trained VQ-VAE and Mini-GPT weights
images/           plots and samples used in this README
docs/             longer write-up (PDF)
```

Install the packages:

```bash
pip install -r requirements.txt
```

`train_vqvae.py` was written as a Kaggle notebook. To run it, attach the [CelebA dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) to a Kaggle GPU notebook. I used two T4 GPUs. It trains the VQ-VAE for 25 epochs, saves the tokens, trains the Mini-GPT for 10 epochs and generates faces.

The other two scripts only need the files in this repo, so CelebA is not required:

```bash
python train_gpt.py    # needs an NVIDIA or Apple GPU, overwrites models/mini_gpt.pth
python compress.py     # about 8 minutes on my M1
```

---

## Documentation

There is a longer write-up in [docs/Documentation.pdf](docs/Documentation.pdf). It was written before the codebook fix, so some numbers in it are old (100% codebook use, GPT loss 3.14). The results in this README are the current ones.

---

**Author:** Vishal | IIT Kharagpur
