# Relative-Museformer: Hybrid Symbolic Music Generation

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white) ![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![Status](https://img.shields.io/badge/Status-Prototype-yellow)

**Relative-Museformer** is a symbolic music generation model (MIDI) based on a hybrid Transformer architecture. This project proposes a theoretical and practical unification between the **Relative Attention** mechanisms (*Music Transformer*) and the **Fine/Coarse-Grained Hierarchical Structure** (*Museformer*).

Trained on the **MusicNet** dataset, the model is capable of generating multi-instrumental polyphonic compositions with high rhythmic and harmonic coherence.
https://www.kaggle.com/datasets/imsparsh/musicnet-dataset/data?select=musicnet_midis

## 🎵 Motivation & Methodology

The state-of-the-art in music generation with Transformers presented a dichotomy that this project aims to resolve:

1.  **The Absolute Position Problem (Museformer):** While Museformer introduces excellent memory management via *Summary Tokens* (attending to past bars), it relies on absolute positional embeddings. This makes it difficult for the model to recognize that a melodic motif in bar 50 is the same as one in bar 1 (lack of translational invariance).
2.  **The Dense Window Problem (Music Transformer):** The *Music Transformer* excels due to its *Relative Attention*, understanding time as the distance between events. However, its standard dense attention scales quadratically, limiting long-term structure modeling.

### The Solution: Relative-Museformer
We merge both principles. We utilize a hierarchical data structure (Bars and Summary Tokens) to organize the musical content, but we calculate attention based on **relative distances**.

*   **Translational Invariance:** The model understands intervallic and rhythmic relationships regardless of their absolute position in the song.
*   **Structural Context:** Through explicit `BAR_START` and `INSTRUMENT` tokens, the model maintains global coherence and voice identity.

## 🧠 Model Architecture

The current prototype is a robust **Decoder-only Transformer** with the following specifications:

*   **Parameters:** ~80 Million.
*   **Layers:** 12 Relative Global Attention Blocks.
*   **Dimensions:** `d_model` = 768, `heads` = 12, `ff_dim` = 3072.
*   **Context Window:** 2048 Tokens.
*   **Attention Mechanism:** Relative Global Attention with learned distance-based bias, implemented via PyTorch with causal masking.

### Tokenization (Modified REMI)
We use a flattened Event-based representation, specifically designed for classical polyphony:
*   **Vocabulary:** 437 tokens.
*   **Structure:** `[BAR_START, TIME_SHIFT, INSTRUMENT, VELOCITY, NOTE_ON, NOTE_OFF]`.
*   **Resolution:** 16th notes (1/16).
*   **Instruments:** Explicit support for 128 MIDI programs, enabling counterpoint between different voices (e.g., Violin and Cello).

## 📊 Preliminary Results

After 30 epochs of training on a T4 GPU (Google Colab) using **OneCycleLR** and **Mixed Precision (FP16)**:

| Metric | Final Value | Interpretation |
| :--- | :--- | :--- |
| **Training Loss** | **1.0020** | The model exhibits high certainty in its next-token predictions. |
| **Perplexity (PPL)**| **2.72** | On average, the model narrows down its choice to fewer than 3 possible tokens. |

**Observed Qualities:**
*   Coherent polyphony (interaction between multiple instruments).
*   Stable rhythm due to forced bar structure.
*   Consistent tonal harmony aligned with the Classical/Baroque style of the dataset.

## 🚀 Installation & Usage

### Requirements
```bash
pip install torch numpy miditoolkit midi2audio
apt-get install fluidsynth # For audio synthesis
```

### Quick Generation
```python
from model import RelativeMuseformer, generate_music

# Load model (ensure parameters match training config)
model = RelativeMuseformer(vocab_size=437, d_model=768, ...)
model.load_state_dict(torch.load("checkpoint_epoch_30.pt"))

# Generate
# Temp 0.8 for musical results, Top-K 40 for variety
tokens = generate_music(model, prompt=[1, 436], max_len=1024, temp=0.8, k=40)

# Convert to MIDI
from tokenization import tokens_to_midi_improved
tokens_to_midi_improved(tokens, "output.mid")
```

## 🔮 Roadmap (Future Improvements)

This repository serves as a functional prototype ("Proof of Concept"). To scale to a production level or advanced research, the following paths are proposed:

1.  **True Sparse Attention Implementation:** Currently, we use a mask over a dense matrix. Migrating to optimized CUDA kernels (such as *SparTA* or *Triton*) would allow implementing the actual *Fine/Coarse* attention of Museformer, reducing memory usage from $O(L^2)$ to nearly linear and enabling sequences of >10,000 tokens.
2.  **Relative Pitch Attention:** In addition to temporal distance, implementing explicit tonal distance embeddings in the attention matrix to improve the understanding of complex harmonic intervals.
3.  **Data Augmentation:** A Loss of ~1.0 suggests potential overfitting to the MusicNet dataset (which is relatively small). Implementation of the following is recommended:
    *   Pitch Shifting (Transposition).
    *   Time Stretching.
4.  **Conditional Control:** Training with control tokens at the start (e.g., `[Composer: Bach]`, `[Genre: Chamber]`) to steer the style of generation.

## 📜 Credits

*   Based on principles from **Music Transformer** (Huang et al., 2018) and **Museformer** (Yu et al., 2022).
*   Dataset: **MusicNet**.
*   Developed as a Deep Learning for Audio research project.

---
*Made with ❤️ and GPUs.*
