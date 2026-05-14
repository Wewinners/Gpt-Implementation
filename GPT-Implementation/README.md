# GPT Implementation from Scratch

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Latest-red.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## Overview

A from-scratch implementation of a Generative Pre-trained Transformer (GPT) architecture using PyTorch. This project builds the complete transformer decoder architecture including multi-head self-attention, positional encoding, and layer normalization to understand the fundamentals of modern language models.

## Features

- **Multi-Head Self-Attention**: Implements scaled dot-product attention with multiple heads
- **Positional Encoding**: Sinusoidal and learned positional embeddings
- **Transformer Decoder Blocks**: Complete decoder architecture with residual connections
- **Next-Token Prediction**: Autoregressive language modeling objective
- **Custom Training Loop**: From-scratch training with gradient accumulation
- **Text Generation**: Sampling strategies (greedy, top-k, nucleus sampling)

## Architecture

```
GPT Architecture:
├── Token Embedding Layer
├── Positional Encoding
├── N × Transformer Decoder Blocks
│   ├── Multi-Head Self-Attention
│   ├── Layer Normalization
│   ├── Feed-Forward Network
│   └── Residual Connections
└── Output Linear Layer (Language Modeling Head)
```

## Installation

```bash
git clone https://github.com/Wewinners/GPT-Implementation.git
cd GPT-Implementation

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy
- tqdm
- tensorboard (optional, for training visualization)

## Project Structure

```
GPT-Implementation/
│
├── src/
│   ├── attention.py           # Multi-head attention implementation
│   ├── transformer_block.py   # Transformer decoder block
│   ├── gpt_model.py            # Complete GPT model
│   ├── tokenizer.py            # Simple character-level tokenizer
│   ├── train.py                # Training script
│   └── generate.py             # Text generation utilities
│
├── data/                       # Training text files
├── models/                     # Saved model checkpoints
├── requirements.txt
└── README.md
```

## Usage

### 1. Prepare Training Data

```python
# Place your text files in the data/ directory
# The model will train on character-level predictions
```

### 2. Train the Model

```python
from src.train import train_gpt
from src.gpt_model import GPT

# Initialize model
model = GPT(
    vocab_size=256,      # Character vocabulary
    d_model=384,         # Embedding dimension
    n_heads=6,           # Number of attention heads
    n_layers=6,          # Number of transformer blocks
    d_ff=1536,           # Feed-forward dimension
    max_seq_len=256,     # Maximum sequence length
    dropout=0.1
)

# Train
train_gpt(
    model=model,
    data_path='data/training.txt',
    epochs=100,
    batch_size=64,
    learning_rate=3e-4
)
```

### 3. Generate Text

```python
from src.generate import generate_text

# Generate text with trained model
generated = generate_text(
    model=model,
    prompt="Once upon a time",
    max_length=200,
    temperature=0.8,
    top_k=50
)

print(generated)
```

## Model Components

### Multi-Head Self-Attention

```python
class MultiHeadAttention(nn.Module):
    """
    Implements scaled dot-product attention with multiple heads
    
    Attention(Q, K, V) = softmax(QK^T / √d_k)V
    """
```

### Positional Encoding

```python
class PositionalEncoding(nn.Module):
    """
    Adds positional information using sinusoidal functions:
    
    PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """
```

### Transformer Block

```python
class TransformerBlock(nn.Module):
    """
    Single transformer decoder block:
    - Multi-head self-attention
    - Layer normalization
    - Position-wise feed-forward network
    - Residual connections
    """
```

## Training Details

### Hyperparameters

- **Model Size**: 384-dimensional embeddings
- **Attention Heads**: 6 heads
- **Layers**: 6 transformer blocks
- **Feed-Forward Size**: 1536 (4× embedding size)
- **Dropout**: 0.1
- **Learning Rate**: 3e-4 with cosine decay
- **Batch Size**: 64
- **Sequence Length**: 256 tokens

### Loss Function

Cross-entropy loss for next-token prediction:
```
Loss = -Σ log P(token_i | token_1, ..., token_{i-1})
```

## Text Generation Strategies

### 1. Greedy Decoding
```python
# Always pick the most likely next token
next_token = torch.argmax(logits, dim=-1)
```

### 2. Top-K Sampling
```python
# Sample from top-k most likely tokens
top_k_logits, top_k_indices = torch.topk(logits, k=50)
probs = F.softmax(top_k_logits, dim=-1)
next_token = torch.multinomial(probs, 1)
```

### 3. Nucleus (Top-P) Sampling
```python
# Sample from smallest set of tokens with cumulative probability >= p
sorted_probs, sorted_indices = torch.sort(probs, descending=True)
cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
# Keep tokens until cumulative probability exceeds p
```

## Example Output

```
Prompt: "The future of artificial intelligence"

Generated:
"The future of artificial intelligence is not just about machines 
that can think, but about systems that can understand context, 
reason about complex problems, and collaborate with humans in 
meaningful ways. As we continue to develop these technologies..."
```

## Performance Metrics

- **Perplexity**: Measures model uncertainty (lower is better)
- **Training Loss**: Cross-entropy loss on training data
- **Validation Loss**: Cross-entropy loss on held-out data
- **Generation Quality**: Evaluated through human assessment

## Learning Objectives

This implementation teaches:
1. ✅ Attention mechanisms and their variants
2. ✅ Positional encoding strategies
3. ✅ Residual connections and layer normalization
4. ✅ Autoregressive language modeling
5. ✅ Transformer architecture fundamentals
6. ✅ Deep learning optimization techniques

## Future Enhancements

- [ ] Byte-pair encoding (BPE) tokenization
- [ ] Flash attention for efficiency
- [ ] Mixture of experts (MoE)
- [ ] RLHF (Reinforcement Learning from Human Feedback)
- [ ] Multi-GPU training support
- [ ] Model quantization for deployment

## References

- **Attention Is All You Need** (Vaswani et al., 2017)
- **GPT-2: Language Models are Unsupervised Multitask Learners** (Radford et al., 2019)
- **GPT-3: Language Models are Few-Shot Learners** (Brown et al., 2020)

## Contributing

Contributions welcome! This is an educational project meant to demonstrate transformer architecture concepts.

## License

MIT License

## Author

Akash Hanumant Kamble
- Email: Ak4075594@gmail.com
- GitHub: [@Wewinners](https://github.com/Wewinners)

## Acknowledgments

Built to understand the fundamentals of modern language models and transformer architectures from first principles.
