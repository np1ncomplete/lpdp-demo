# AUTO-GENERATED from main.ipynb by scripts/export_notebook.sh -- do not edit by hand.
# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
# ---

# %% [markdown]
# # Part A. A Sine Wave-Generative Edit Flows Model

# %% [markdown]
# This notebook shows how to model the generation of sinusoidal waves using *Edit Flows (Havasi et al., 2025) - Discrete Flow Matching with Edit Operations*. We will train an Edit Flows model to generate sine wave. Code for part A is adapted from [an educational implementation of Edit Flows](https://github.com/TheMatrixMaster/edit-flows-demo) by Stephen Z. Lu. 

# %% [markdown]
# ### A.1. Generating some training data

# %% [markdown]
# Several things compose a sine wave:
# - **Sequence Length**: The number of time steps in each sequence.
# - **Number of Cycles**: The number of sinusoidal cycles in the sequence.
# - **Noise Level**: The amount of Gaussian noise added to the sinusoidal signal.
# - **X-Axis Offset**: A constant value to shift the x-axis of the sinusoidal function.

# %% vscode={"languageId": "plaintext"}
# Function to generate sinusoidal sequence data with optional gaussian noise

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable

def make_sinusoidal_sequence( # generates x_1
    x_seq_len: int,
    noise: float,
    num_cycles_fn: Callable[[], float] = lambda: np.random.uniform(1.5, 3.5),
    x_int_fn: Callable[[], float] = lambda: np.random.uniform(0, 2*np.pi)
) -> np.ndarray:
    """
    Generate a discretized sinusoidal sequence with optional Gaussian noise.
    The sinusoidal function follows: y = 1/2 * sin(B(x-C)) + 1/2 where B and C are randomly chosen.
    """
    x = np.linspace(0, 4*np.pi, x_seq_len)
    num_cycles = num_cycles_fn()
    B = 2 * np.pi * num_cycles / (4 * np.pi) # num of cycles
    C = x_int_fn()
    y = 0.5 * np.sin(B * (x - C)) + 0.5    
    if noise > 0:
        gaussian_noise = np.random.normal(0, noise, x_seq_len)
        y += gaussian_noise
    return y


# %% vscode={"languageId": "plaintext"}
# optional: visualize some of the sequences
def plot_sequences(xs: np.ndarray, title: str = "Sequences", pad_token: int | None = None):
    plt.figure(figsize=(8, 4))
    plt.title(title)
    plt.xlabel("Index")
    plt.ylabel("Value")
    plt.grid()
    cmap = plt.colormaps["viridis"]
    colors = cmap(np.linspace(0, 1, xs.shape[0])) # MODIFIED. original version uses virdis
    for i, y in enumerate(xs):
        if pad_token is not None:
            y = y[y != pad_token]
        x = np.arange(len(y))
        plt.scatter(x, y, label=f"Sequence {i+1}", s=10, c=colors[i])
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.show()


# %% [markdown]
# ### A.2. Training Edit Flows Models

# %% [markdown]
# To train a regular discrete flow matching model, we sample pairs from a coupling distribution $\pi(x_0,x_1)$ that marginalizes to the base and target distributions. Then, we sample a time step $t \in [0, 1]$ and sample from the forward conditional probability path $x_t \sim p_t(x|x_0,x_1)$. Using these ingredients, we then approximate the marginal rate $u_t(x|x_t) = \mathbb{E}_{p_t(x_0,x_1|x_t)}\left[ u_t(x|x_t,x_0,x_1) \right]$ by minimizing a cross-entropy loss or maximizing an ELBO.

# %% [markdown]
# ##### A.2.1 Training Edit Flows

# %% [markdown]
# Edit Flows are slightly more complex since there is no clear choice for the conditional probability path $p_t(x|x_0,x_1)$, as the edit operations dramatically expand the possible edit paths that can be taken from $x_0$ to $x_1$. Instead, the authors introduce an auxiliary variable $Z$ representing the space of **aligned** sequences after introducing a special *gap* token. Given a unique mapping $f: Z \to X$, we can simply define the conditional probability path over $Z$ to sample $z_t$, derive the training target in this space, then map the inputs back onto the original space $X$ to input to the model. In greater detail, the training procedure is as follows:
#
# 1. Sample a pair $(x_0, x_1)$ from the coupling distribution $\pi(x_0, x_1)$
# 2. Align the sequence pair (e.g. Levenstein algorithm) to obtain $(z_0, z_1)$ of equal length
# 3. Sample a time step $t \in [0, 1]$
# 4. Sample a sequence $z_t$ from the conditional probability path $p_t(x,z|x_0,x_1,z_0,z_1)$
# 5. Map $z_t$ back to the original space $x_t = f(z_t)$
# 6. Pass $x_t$ through the model to obtain rates $u_{t,i}(x|x_t)$ for every possible edit operation
# 7. Apply the Bregman divergence loss to the predicted rates which minimizes all output rates of the model while having a weighted cross-entropy over edit operations that bring $x_t$ closer to $x_1$ in the $Z$ reference frame

# %% [markdown]
# ##### A.2.2 Model Overview

# %% [markdown]
# Like previous flow matching setups, Edit Flows learns the instantaneous marginal rate that transports from the base distribution $p(x)$ to the target distribution $q(x)$. This means that we must train a neural network to learn this marginal rate $u_t(x|x_t)$ for all time steps $t \in [0, 1]$ and for all the possible states $x$ that are accessible from $x_t$ via a single edit operation (insertion, deletion, or substitution). Thus, we can easily define the input and outputs of the model as follows:
#  
# ![ef](static/editflows-fig-1.png)
#  _Figure 1 taken from the Edit Flows paper_
#  
#  - **Input**: A tokenized sequence $x_t$ and a time step $t$
#  - **Output**: A vector of marginal rates for the edit operations for each position in the sequence
#  
# In effect, for each position in the sequence, we must predict:
#  - $\lambda_{t,i}^{\text{ins}}(x_t)$: the marginal rate of inserting **any** token at position $i$
#  - $\lambda_{t,i}^{\text{del}}(x_t)$: the marginal rate of deleting the token at position $i$
#  - $\lambda_{t,i}^{\text{sub}}(x_t)$: the marginal rate of substituting the token at position $i$
#  - $Q_{t,i}^{\text{ins}}(a|x_t)$: the probability of picking token $a$ if we **insert** at position $i$
#  - $Q_{t,i}^{\text{sub}}(a|x_t)$: the probability of picking token $a$ if we **substitute** at position $i$
#  
# Given a vocabulary of size $V$, the model thus outputs a vector of size $3 + 2V$ for each position in the sequence, where the first three values correspond to the marginal rates of insertion, deletion, and substitution, and the remaining $2V$ values correspond to the probabilities of inserting or substituting each token in the vocabulary. If the sequence has length $L$, the model outputs a matrix of size $L \times (3 + 2V)$.

# %% vscode={"languageId": "plaintext"}
# Basic Transformer model architecture for edit flows

from typing import Tuple, cast
from torchtyping import TensorType as T

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """
    Simple sinusoidal time embedding for Transformer model
    """
    def __init__(self, hidden_dim: int):
        super(SinusoidalTimeEmbedding, self).__init__()
        self.hidden_dim = hidden_dim

    def forward(self, t: T["batch", 1, "float"]) -> T["batch", "hidden_dim"]:
        if t.dim() == 1:
            t = t.unsqueeze(-1)  # type: ignore (MODIFIED) # Make it (batch_size, 1)

        half_dim = self.hidden_dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=t.dtype) * -emb)
        emb = t * emb.unsqueeze(0)  # Broadcasting: (batch_size, 1) * (1, half_dim)
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)

        # Handle odd hidden_dim
        if self.hidden_dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)

        return emb  # type: ignore (MODIFIED) # (batch_size, hidden_dim)


class SimpleEditFlowsTransformer(nn.Module):
    """
    Small vanilla Transformer model for edit flows with padding support.
    """
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int,
        num_layers: int,
        num_heads = 8,
        max_seq_len=512,
        bos_token_id=128,
        pad_token_id=129,
    ):
        super(SimpleEditFlowsTransformer, self).__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.max_seq_len = max_seq_len
        self.bos_token_id = bos_token_id
        self.pad_token_id = pad_token_id
        assert bos_token_id < vocab_size, "bos_token_id must be less than vocab_size"
        assert pad_token_id < vocab_size, "pad_token_id must be less than vocab_size"

        self.token_embedding = nn.Embedding(vocab_size, hidden_dim)     # Token embeddings
        self.time_embedding = nn.Sequential(                            # Time embeddings
            SinusoidalTimeEmbedding(hidden_dim=hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.pos_embedding = nn.Embedding(max_seq_len, hidden_dim)      # Positional embeddings
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads,
                                        dim_feedforward=hidden_dim * 4,
                                        dropout=0.1, activation='gelu',
                                        batch_first=False)
            for _ in range(num_layers)
        ])
        self.final_layer_norm = nn.LayerNorm(hidden_dim)

        self.rates_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),  # Output 3 rates (insert, substitute, delete)
        )
        self.ins_logits_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, vocab_size),  # Output vocab_size insert probabilities
        )
        self.sub_logits_out = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, vocab_size),  # Output vocab_size substitute probabilities
        )
        self._init_weights()  # Initialize weights

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight, gain=0.1)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, std=0.02)

    def forward(self, tokens: T["batch", "x_seq_len", "long"], 
                time_step: T["batch", 1, "float"],
                padding_mask: T["batch", "x_seq_len", "bool"]) \
        -> Tuple[
            T["batch", "x_seq_len", "float"],         # Rates (3 values)
            T["batch", "x_seq_len", "vocab_size"],    # Insert probabilities (vocab_size values)
            T["batch", "x_seq_len", "vocab_size"],    # Substitute probabilities (vocab_size values)
        ]:
        """Forward pass takes in x_t, t, and padding mask, returns rates and probabilities
        """
        batch_size, x_seq_len = tokens.shape        
        token_emb = self.token_embedding(tokens)    # (batch_size, x_seq_len, hidden_dim)        

        time_emb = self.time_embedding(time_step)   # (batch_size, hidden_dim)
        time_emb = time_emb.unsqueeze(1).expand(-1, x_seq_len, -1)  # (batch_size, x_seq_len, hidden_dim)

        positions = torch.arange(x_seq_len, device=tokens.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(positions)     # (batch_size, x_seq_len, hidden_dim)
        
        x = token_emb + time_emb + pos_emb          # (batch_size, x_seq_len, hidden_dim)
        x = x.transpose(0, 1)                       # expects (x_seq_len, batch_size, hidden_dim)   
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=padding_mask)

        x = x.transpose(0, 1)                           # (batch_size, x_seq_len, hidden_dim)
        x = self.final_layer_norm(x)                    # (batch_size, x_seq_len, hidden_dim)
        ins_logits = self.ins_logits_out(x)             # (batch_size, x_seq_len, vocab_size)
        sub_logits = self.sub_logits_out(x)             # (batch_size, x_seq_len, vocab_size)
        rates = F.softplus(self.rates_out(x))           # (batch_size, x_seq_len, 3) - ensure positive rates

        ins_probs = F.softmax(ins_logits, dim=-1)   # (batch_size, x_seq_len, vocab_size)
        sub_probs = F.softmax(sub_logits, dim=-1)   # (batch_size, x_seq_len, vocab_size)
        
        # Zero out outputs for padded positions
        mask_expanded = (~padding_mask).unsqueeze(-1).float()  # (batch_size, x_seq_len, 1)
        rates = rates * mask_expanded
        ins_probs = ins_probs * mask_expanded
        sub_probs = sub_probs * mask_expanded
        
        if torch.isnan(rates).any() or torch.isnan(ins_probs).any() or torch.isnan(sub_probs).any():
            raise ValueError("NaN detected in output probabilities or rates")

        return (
            cast(T["batch", "x_seq_len", "float"], rates),
            cast(T["batch", "x_seq_len", "vocab_size"], ins_probs),
            cast(T["batch", "x_seq_len", "vocab_size"], sub_probs),
        )


# %% vscode={"languageId": "plaintext"}
# establish the model and optimizer

V = 128 # vocab size
L = 128 # max sequence length

torch.manual_seed(42)
np.random.seed(42)

model = SimpleEditFlowsTransformer(
    vocab_size=V+2,  # +2 for PAD + BOS tokens
    hidden_dim=512,
    num_layers=8,
    num_heads=32,
    max_seq_len=2*L,
    pad_token_id=V,
    bos_token_id=V+1,
)
optim = torch.optim.Adam(model.parameters(), lr=0.0001)

# Print some model statistics and details
print(f"Model: {model.__class__.__name__}")
print(f"  Vocab size: {model.vocab_size}")
print(f"  Hidden dim: {model.hidden_dim}")
print(f"  Num layers: {model.num_layers}")
print(f"  Max seq len: {model.max_seq_len}")
print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

# Print some details about the optimizer
print(f"Optimizer: {optim.__class__.__name__}")
print(f"  Learning rate: {optim.defaults['lr']}")

# %% [markdown]
# ##### A.2.3 Training Objective

# %% [markdown]
# Here we implement the training loop for Edit Flows.
# ![loss](static/editflows-loss.png)
# _Equation 23 taken from the Edit Flows paper_

# %% vscode={"languageId": "plaintext"}
# Helper functions for training the model

from utils.utils import * # noqa
from flow import KappaScheduler, Coupling, EmptyCoupling, sample_p

def sample_cond_pt(p0: torch.Tensor, p1: torch.Tensor, t: torch.Tensor, kappa: KappaScheduler):
    t = t.reshape(-1, 1, 1)
    pt = (1 - kappa(t)) * p0 + kappa(t) * p1
    return sample_p(pt) # construct x_t

def make_x0_like_x1(
    x1: torch.Tensor,
    vocab_size: int = 128,
    pad_token: int = PAD_TOKEN,
    noise: float = 0.05,
    **kwargs,
) -> torch.Tensor:
    batch_size, x1_max_len = x1.shape
    x0s = []
    for i in range(batch_size):
        x1i_len = (x1[i] != pad_token).sum().item()
        x0i = torch.Tensor(make_sinusoidal_sequence(int(x1i_len), noise=noise, **kwargs))
        x0i = torch.round(torch.clip(x0i * vocab_size, min=0.0, max=vocab_size-1)).long()
        x0i = F.pad(x0i, (0, x1_max_len - x0i.shape[0]), value=pad_token)
        x0s.append(x0i)
    x0s = torch.stack(x0s, dim=0).long()  # (batch_size, x1_max_len)
    assert x0s.shape == x1.shape, "x0 and x1 must have the same shape"
    return x0s

def make_x0_with_bounds(
    batch_size: int = 2,
    min_length: int = 96,
    max_length: int = 96,
    vocab_size: int = 128,
    pad_token: int = PAD_TOKEN,
    noise: float = 0.05,
    **kwargs
) -> torch.Tensor:
    lengths = np.random.randint(min_length, max_length+1, size=(batch_size,))
    max_seq_len = lengths.max()
    x0s = []
    for length in lengths:
        x0i = torch.Tensor(make_sinusoidal_sequence(length, noise=noise, **kwargs))
        x0i = torch.round(torch.clip(x0i * vocab_size, min=0.0, max=vocab_size-1)).long()
        x0i = F.pad(x0i, (0, max_seq_len - x0i.shape[0]), value=pad_token)
        x0s.append(x0i)
    x0s = torch.stack(x0s, dim=0).long()  # (batch_size, max_seq_len)
    assert x0s.shape[1] == max_seq_len
    assert x0s.shape[0] == batch_size
    return x0s

def make_batch(
    batch_size: int = 2,
    min_length: int = 96,
    max_length: int = 96,
    vocab_size: int = 128,
    pad_token: int = PAD_TOKEN,
    bos_token: int = BOS_TOKEN,
    coupling: Coupling = EmptyCoupling(),
    seq_align_fn = opt_align_xs_to_zs,
    noise: float = 0.05,
    **kwargs,
):
    lengths = np.random.randint(min_length, max_length+1, size=batch_size)
    x_1, x_0 = [], []
    z_1, z_0 = [], []

    for length in lengths:
        _x1 = torch.Tensor(make_sinusoidal_sequence(length, noise=noise, **kwargs))
        _x1 = torch.round(torch.clip(_x1 * vocab_size, min=0.0, max=vocab_size-1)).long().unsqueeze(0)
        # _x0, _ = coupling.sample(_x1)
        _x0 = torch.empty((1, 0), dtype=_x1.dtype, device=_x1.device)
        _z0, _z1 = seq_align_fn(_x0, _x1)
        x_1.append(_x1.squeeze(0))
        x_0.append(_x0.squeeze(0))
        z_1.append(_z1.squeeze(0))
        z_0.append(_z0.squeeze(0))

    # Find the maximum length of each sequence in the batch
    x0_max_len = max(len(x) for x in x_0)
    x1_max_len = max(len(x) for x in x_1)
    z_max_len = max(len(z) for z in z_1)
    assert z_max_len == max(len(z) for z in z_0), "z_1 and z_0 must have the same max length"

    # Add <PAD> token at end of each sequence to make them equal length
    x_1 = torch.stack([F.pad(x, (0, x1_max_len - x.shape[0]), value=pad_token) for x in x_1], dim=0).long()
    x_0 = torch.stack([F.pad(x, (0, x0_max_len - x.shape[0]), value=pad_token) for x in x_0], dim=0).long()
    z_1 = torch.stack([F.pad(x, (0, z_max_len - x.shape[0]), value=pad_token) for x in z_1], dim=0).long()
    z_0 = torch.stack([F.pad(x, (0, z_max_len - x.shape[0]), value=pad_token) for x in z_0], dim=0).long()

    # Add <BOS> token at the start of each sequence
    x_1 = F.pad(x_1, (1, 0), value=bos_token)
    x_0 = F.pad(x_0, (1, 0), value=bos_token)
    z_1 = F.pad(z_1, (1, 0), value=bos_token)
    z_0 = F.pad(z_0, (1, 0), value=bos_token)

    t = torch.rand(batch_size, 1)
    padding_mask = (x_1 == pad_token)
    return x_0, x_1, z_0, z_1, t, padding_mask

def make_ut_mask_from_z(
    z_t: T["batch_size", "z_seq_len", "long"],
    z_1: T["batch_size", "z_seq_len", "long"],
    vocab_size: int = 130,
    pad_token: int = PAD_TOKEN,
    gap_token: int = GAP_TOKEN,
) -> T["batch_size", "z_seq_len", "n_ops", "bool"]:
    """
    Create a mask for u_cat for indexing the output rate tensor based on differences between z_t and z_1.
    For each position i where z_t and z_1 differ, we index as follows:

    - z_t[i] = GAP_TOKEN & z_1[i] = c => u_mask[i, insert, c] = 1
    - z_t[i] = c & z_1[i] = GAP_TOKEN => u_mask[i, delete] = 1
    - z_t[i] = c1 & z_1[i] = c2 => u_mask[i, substitute, c1, c2] = 1
    """
    batch_size, z_seq_len = z_t.shape
    n_ops = 2 * vocab_size + 1  # insert + substitute + delete

    z_neq = (z_t != z_1) & (z_t != pad_token) & (z_1 != pad_token)
    z_ins = (z_t == gap_token) & (z_1 != gap_token) & z_neq         # (batch_size, z_seq_len)
    z_del = (z_t != gap_token) & (z_1 == gap_token) & z_neq         # (batch_size, z_seq_len)
    z_sub = z_neq & ~z_ins & ~z_del                                 # (batch_size, z_seq_len) 

    # mask (batch_size, z_seq_len, u_ops) where 1 indicates operation that bring z_t closer to z_1
    u_mask = torch.zeros((batch_size, z_seq_len, n_ops), dtype=torch.bool, device=z_t.device)
    u_mask[z_ins, z_1[z_ins]] = True
    u_mask[z_sub, z_1[z_sub] + vocab_size] = True
    u_mask[:,:,-1][z_del] = True

    assert z_neq.sum() == (z_ins | z_del | z_sub).sum(), "Mismatch in number of edits"
    assert z_neq.sum() == u_mask.sum(), "Mismatch in number of edits in mask"

    return cast(T["batch_size", "z_seq_len", "n_ops", "bool"], u_mask)

def fill_gap_tokens_with_repeats(
    x_ut: torch.Tensor,
    z_gap_mask: torch.Tensor,
    z_pad_mask: torch.Tensor,
):
    batch_size, _ = z_gap_mask.shape
    _, x_seq_len, _ = x_ut.shape

    # Use cumsum on non-gap positions to point to the last valid non-gap position
    non_gap_mask = ~z_gap_mask  # Invert mask to get non-gap positions
    indices = non_gap_mask.cumsum(dim=1) - 1        # (batch_size, z_seq_len)
    indices = indices.clamp(min=0, max=x_seq_len-1) # Ensure indices are within bounds

    # Use indices to gather from x_ut
    batch_indices = torch.arange(batch_size, device=x_ut.device).unsqueeze(1)
    result = x_ut[batch_indices, indices]   # (batch_size, z_seq_len, vocab_size)
    result[z_pad_mask] = 0                  # Set pad positions to 0
    return result


# %% vscode={"languageId": "plaintext"}
# Training loop
import sys
import hashlib
from tqdm import tqdm
from collections import defaultdict
from flow import CubicScheduler, EmptyCoupling, GeneratorCoupling, ExtendedCoupling, UniformCoupling, x2prob
from IPython.display import clear_output

debug = False
metrics = defaultdict(list)
batch_size = 1 # MODIFIED to avoid OOM (original: 128, 64, 128)
min_seq_len = 64 # revert to original if GPU is available.
max_seq_len = 128

seq_align_fn = opt_align_xs_to_zs
# seq_align_fn = shifted_align_xs_to_zs

num_cycles_fn = lambda: np.random.uniform(2.5, 4)
# num_cycles_fn = lambda: 3.5
x_int_fn = lambda: np.random.uniform(0, 2*np.pi)

generator_fn = lambda x1: make_x0_with_bounds(batch_size=int(x1.shape[0]), min_length=min_seq_len, max_length=max_seq_len,
                                              vocab_size=V, pad_token=PAD_TOKEN, num_cycles_fn=lambda: np.random.uniform(1., 2.5), x_int_fn=x_int_fn)
# generator_fn = lambda x1: make_x0_like_x1(
#     x1, vocab_size=V, pad_token=PAD_TOKEN, num_cycles_fn=lambda: np.random.uniform(1, 2.5), x_int_fn=x_int_fn)

# coupling = EmptyCoupling()
coupling = GeneratorCoupling(generator_fn=generator_fn)
# coupling = ExtendedCoupling(n_insert=64, vocab_size=V, pad_token=PAD_TOKEN)
# coupling = UniformCoupling(
#     min_len=min_seq_len, max_len=max_seq_len, mirror_len=True, vocab_size=V, pad_token=PAD_TOKEN)

scheduler = CubicScheduler(a=1.0, b=1.0)
device = torch.device(
    "cuda" if torch.cuda.is_available() else
    "mps" if torch.backends.mps.is_available() else "cpu"
)

model.to(device)
model.train()

steps = 384000 // batch_size
pbar = tqdm(range(steps), desc="Training Edit Flows", unit="step")

# %%
# Helper functions for sampling the model

def apply_ins_del_operations(
    x_t: T["batch_size", "seq_len", "long"],
    ins_mask: T["batch_size", "seq_len", "bool"],
    del_mask: T["batch_size", "seq_len", "bool"],
    ins_tokens: T["batch_size", "seq_len", "long"],
    max_seq_len: int = 512,
    pad_token=GAP_TOKEN,
) -> T["batch_size", "max_new_len", "long"]:
    """
    Apply insertion and deletion operations to a sequence x_t based on the provided masks.
    """
    batch_size, seq_len = x_t.shape
    device = x_t.device

    # Handle simultaneous ins+del as substitutions
    replace_mask = ins_mask & del_mask
    x_t_modified = x_t.clone()
    x_t_modified[replace_mask] = ins_tokens[replace_mask]

    # Update ins/del masks after handling replacements
    eff_ins_mask = ins_mask & ~replace_mask
    eff_del_mask = del_mask & ~replace_mask

    # Compute new lengths after applying ins/del operations
    xt_pad_mask = (x_t == pad_token)  # (batch_size, seq_len)
    xt_seq_lens = (~xt_pad_mask).sum(dim=1)  # (batch_size,)
    new_lengths = xt_seq_lens + eff_ins_mask.sum(dim=1) - eff_del_mask.sum(dim=1)
    max_new_len = int(new_lengths.max().item())

    if max_new_len <= 0:
        print(f"Unexpected max_new_len <= 0: {max_new_len}, did we delete everything?")
        return cast(
            T["batch_size", "max_new_len", "long"],
            torch.full((batch_size, 1), pad_token, dtype=x_t.dtype, device=device),
        )

    # Pre-allocate result
    x_new = torch.full((batch_size, max_new_len), pad_token, dtype=x_t.dtype, device=device)

    # Compute positions
    batch_idx = torch.arange(batch_size, device=device).unsqueeze(1)    # (batch_size, 1)
    pos_idx = torch.arange(seq_len, device=device).unsqueeze(0)         # (1, seq_len)
    cum_del = torch.cumsum(eff_del_mask.float(), dim=1)                 # num del up to & incl. current pos
    cum_ins = torch.cumsum(eff_ins_mask.float(), dim=1)                 # num ins up to & incl. current pos
    cum_ins_before = F.pad(cum_ins[:, :-1], (1, 0), value=0)            # num ins before current pos
    
    # Place non-deleted tokens
    new_pos = pos_idx + cum_ins_before - cum_del                            # new pos of tokens shifted by ins/del
    keep_mask = ~eff_del_mask & (new_pos >= 0) & (new_pos < max_new_len)    # tokens to keep (non-deleted)
    if keep_mask.any():
        x_new[batch_idx.expand(-1, seq_len)[keep_mask], new_pos[keep_mask].long()] = x_t_modified[keep_mask]

    # Place insertions
    if eff_ins_mask.any():
        ins_pos = new_pos + 1                                               # insertions go 1 after new shifted pos
        ins_valid = eff_ins_mask & (ins_pos >= 0) & (ins_pos < max_new_len) # tokens to insert
        if ins_valid.any():
            x_new[batch_idx.expand(-1, seq_len)[ins_valid], ins_pos[ins_valid].long()] = ins_tokens[ins_valid]
    
    if max_new_len > max_seq_len:
        # print(f"Warning: max_new_len {max_new_len} exceeds max_seq_len {max_seq_len}, truncating.")
        max_new_len = max_seq_len
    
    return cast(
        T["batch_size", "max_new_len", "long"],
        x_new[:, :max_new_len],
    )

def get_adaptive_h(h: float, t: torch.Tensor, scheduler: KappaScheduler):
    coeff = (1 - scheduler(t)) / scheduler.derivative(t)
    _h = h * torch.ones_like(t, device=t.device)
    h_adapt = torch.minimum(_h, coeff)
    return h_adapt

def load_model_state(model_name: str):
    checkpoint = torch.load(model_name, map_location=device)
    model = SimpleEditFlowsTransformer(
        vocab_size=checkpoint['vocab_size'],
        hidden_dim=checkpoint['hidden_dim'],
        num_layers=checkpoint['num_layers'],
        num_heads=checkpoint['num_heads'],
        max_seq_len=checkpoint['max_seq_len'],
        bos_token_id=checkpoint['bos_token_id'],
        pad_token_id=checkpoint['pad_token_id'],
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    optim = torch.optim.Adam(model.parameters(), lr=0.0001)
    optim.load_state_dict(checkpoint['optimizer_state_dict'])
    return model.to(device), optim


# %% vscode={"languageId": "plaintext"}
# (Optional) Save / Load the model state
from pathlib import Path
from env import checkpoint_path  # reads `checkpt` from the (gitignored) .env file

save_model = False
load_model = True
overwrite = True

save_dir = Path(f"results")
model_name = Path(f"checkpoint.pt") # MODIFIED. previous: seq2seq_prior.pt
# Checkpoints are not stored in this repo: they live in `<checkpt>/results/`, with `checkpt` set in .env.
# LPDP uses the insertion+deletion model (low-frequency sine prior x0 -> sine), see scripts/train_indels.py.
load_name = "checkpoint_indels.pt"

if save_model:
    save_path = model_name
    if not overwrite:
        assert not save_path.exists(), f"Model file {save_path} already exists. Please choose a different name."
    assert save_path.parent.exists(), f"Directory {save_path.parent} does not exist. Please create it first."
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optim.state_dict(),
        'vocab_size': model.vocab_size,
        'hidden_dim': model.hidden_dim,
        'num_layers': model.num_layers,
        'num_heads': model.num_heads,
        'max_seq_len': model.max_seq_len,
        'bos_token_id': model.bos_token_id,
        'pad_token_id': model.pad_token_id,
    }, save_path)
    print(f"Model saved to {save_path}")

if load_model:
    save_path = checkpoint_path(load_name)
    model, optim = load_model_state(str(save_path))
    print(f"Model loaded from {save_path}")

# %% [markdown]
# # Part B. Sampling & Inference-time Guidance

# %% [markdown]
# Now that we've trained an unconditional sinusoidal wave-generative Edit Flows model. In this section, we will see how LPDP tilts the rate distribution at inference time to guidance the model towards generating higher-amplitude sinusoidal waves. 

# %% [markdown]
# ### B.1. Reward

# %% [markdown]
# There are three ways to model how far the amplitude of the current sequence is from the target amplitude: 
# 1. The difference between the mean amplitude of the current sequence and the target amplitude; 
# 2. The Levenshtein distance between the current sequence and a target sequence of desired amplitude. 
# 3. The smoothness of the current sequence: the higher the smoothness is, the lower the average amplitude is. 

# %% [markdown]
# Two rewards are implemented (`rewards.py`, copied from `edit-flows-guidance-demo/guidance.py`). Both act on the amplitude values $v_k = c_{a_k}$, with bin centers $c_v = v/V$:
# - `amp`: $R(x)=\frac{1}{n}\sum_k v_k$, the mean amplitude (option 1, maximized).
# - `smooth`: $R(x)=-\frac{1}{n}\sum_k (v_{k+1}-v_k)^2$, the negative mean squared first difference (option 3).
#
# The LPDP oracle interface is batched: `R(uint8 matrix (N, L)) -> (N,)` over complete amplitude-token sequences (no BOS/PAD). Every intermediate Edit Flows state is a complete sequence, so $R$ can be queried at any node.

# %%
# Reward oracles + the evaluation batch of initial states x0
from rewards import REWARD_VALS, TokenReward, reward_of_states
import lpdp_eval as LE

EVAL_N, EVAL_SEED = 32, 0
x0_eval = LE.sine_x0(N=EVAL_N, seed=EVAL_SEED)   # low-frequency sine prior (1-2.5 cycles), as in scripts/train_indels.py
for name in REWARD_VALS:
    r = reward_of_states(name, x0_eval)
    print(f"R_{name}(x0): mean {r.mean():.4f}  std {r.std():.4f}")
plot_sequences(x0_eval[:4, 1:].numpy(), title="x0 (prior samples)", pad_token=PAD_TOKEN)

# %% [markdown]
# ### B.2. (Unguided) Euler Sampling

# %% [markdown]
# Without any guidance, given $Q_{ins}$, $Q_{sub}$ ((normalized) distributions over token values if an insertion or substitution occurs at some position) and edit operation rate $\lambda_{ins}$, $\lambda_{sub}$, $\lambda_{del}$, and $u_{op,i,tok}=\lambda_{op}\cdot Q_{op}(i,tok)$, we do first-order approximation sampling as follows:
# 1. For each position $i$, we sample 
#     - *whether to insert* with probability $h(\lambda^{ins}_{t,i}(X_t))$, and 
#     - *whether to delete or substitute* with probability $h(\lambda^{sub}_{t,i}(X_t)+\lambda^{del}_{t,i}(X_t))$. 
#         - Substitution and deletion share a probability since they are mutually exclusive (i.e., we cannot perform substitution on token at position $i$ while it is being deleted). If either occurs, *select deletion* with probability $\lambda^{del}_{t,i}(X_t)/(\lambda^{sub}_{t,i}(X_t)+\lambda^{del}_{t,i}(X_t))$. 
# 2. If insertion or substitution at $i$, sample the new token value from $Q^{ins/sub}_{t,i}(\cdot|X_t)$. 
# 3. $t \leftarrow t+h$.

# %% vscode={"languageId": "plaintext"}
# Inference-time utils, samplers

import time
from utils.baselines import *
from typing import Callable, Dict, Optional
import pandas as pd

def sequence_logprob(step_logprobs: list[torch.Tensor]) -> torch.Tensor:
    """Return trajectory log-likelihood by summing per-step log-probabilities."""
    if len(step_logprobs) == 0:
        return torch.zeros(1, dtype=torch.float32)
    return torch.stack(step_logprobs, dim=0).sum(dim=0)

def _virtual_apply_edit(tokens, op: str, pos: int, token: Optional[int] = None):
    new_tokens = list(tokens)
    if op == "ins":
        assert token is not None
        insert_pos = min(pos + 1, len(new_tokens))
        new_tokens.insert(insert_pos, int(token))
    elif op == "sub":
        if 0 <= pos < len(new_tokens):
            assert token is not None
            new_tokens[pos] = int(token)
    elif op == "del":
        if 0 <= pos < len(new_tokens):
            del new_tokens[pos]
    return new_tokens

def _ctmc_step(
    x_t: torch.Tensor,
    t: torch.Tensor,
    default_h: float,
    guidance: Optional[Callable] = None,
    target_y: Optional[torch.Tensor] = None,
    return_logprob: bool = False,
    alpha: AlphaType = 5,
    beta: int = 5,
    top_k_percentile: Optional[float] = None,
    collect_pre_guidance_rates: Optional[dict[str, list[float]]] = None,
):
    """Single Euler-CTMC step shared by all methods."""
    x_t = x_t.detach().cpu()
    x_pad_mask = (x_t == PAD_TOKEN)

    with torch.no_grad():
        u_t, ins_probs, sub_probs = model.forward(
            cast(T["batch_size", "x_seq_len", "long"], x_t.to(device)),
            cast(T["batch_size", 1, "float"], t.to(device)),
            cast(T["batch_size", "x_seq_len", "bool"], x_pad_mask.to(device)),
        )

    lambda_ins = u_t[:, :, 0].detach().cpu()
    lambda_sub = u_t[:, :, 1].detach().cpu()
    lambda_del = u_t[:, :, 2].detach().cpu()
    ins_probs = ins_probs.detach().cpu()
    sub_probs = sub_probs.detach().cpu()

    # Capture raw u rates before any guidance modifies lambdas/probabilities.
    if collect_pre_guidance_rates is not None:
        active_mask = ~x_pad_mask
        u_ins_raw = lambda_ins.unsqueeze(-1) * ins_probs
        u_sub_raw = lambda_sub.unsqueeze(-1) * sub_probs
        collect_pre_guidance_rates["rates_in"].extend(u_ins_raw[active_mask].reshape(-1).tolist())
        collect_pre_guidance_rates["rates_sub"].extend(u_sub_raw[active_mask].reshape(-1).tolist())
        collect_pre_guidance_rates["rates_del"].extend(lambda_del[active_mask].reshape(-1).tolist())

    if guidance is not None:
        guided = guidance(
            x_t,
            lambda_ins,
            lambda_sub,
            lambda_del,
            ins_probs,
            sub_probs,
            target_y,
            alpha=alpha,
            beta=beta,
            percentile=top_k_percentile,
        )
        if isinstance(guided, (tuple, list)) and len(guided) == 3: # exact_guidance_lambda
            lambda_ins, lambda_sub, lambda_del = guided
        elif isinstance(guided, (tuple, list)) and len(guided) == 5:
            lambda_ins, lambda_sub, lambda_del, ins_probs, sub_probs = guided
        else:
            raise ValueError("Guidance must return 3-tuple (lambdas) or 5-tuple (lambdas + probs).")

    adapt_h = get_adaptive_h(default_h, t.cpu(), scheduler)

    # Bernoulli thinning for independent insertion and combined delete/substitute events.
    p_ins = (1 - torch.exp(-adapt_h * lambda_ins)).clamp(min=0.0, max=1.0)
    p_del_sub = (1 - torch.exp(-adapt_h * (lambda_sub + lambda_del))).clamp(min=0.0, max=1.0) # del and sub are exclusive

    ins_mask = torch.rand_like(p_ins) < p_ins # determines positions with insertion operations
    del_sub_mask = torch.rand_like(p_del_sub) < p_del_sub

    rate_sum = (lambda_sub + lambda_del).clamp_min(EPS)
    prob_del = torch.where(del_sub_mask, lambda_del / rate_sum, torch.zeros_like(lambda_del)).clamp(min=0.0, max=1.0)
    del_mask = torch.bernoulli(prob_del).bool()
    sub_mask = del_sub_mask & ~del_mask

    ins_tokens = torch.full(ins_probs.shape[:2], PAD_TOKEN, dtype=torch.long)
    sub_tokens = torch.full(sub_probs.shape[:2], PAD_TOKEN, dtype=torch.long)

    non_pad_mask = ~x_pad_mask
    if non_pad_mask.any():
        ins_sampled = torch.multinomial(ins_probs[non_pad_mask], num_samples=1, replacement=True).squeeze(-1)
        sub_sampled = torch.multinomial(sub_probs[non_pad_mask], num_samples=1, replacement=True).squeeze(-1)
        ins_tokens[non_pad_mask] = ins_sampled
        sub_tokens[non_pad_mask] = sub_sampled

    x_next = x_t.clone()
    x_next[sub_mask] = sub_tokens[sub_mask]
    x_next = apply_ins_del_operations(
        cast(T["batch_size", "seq_len", "long"], x_next),
        cast(T["batch_size", "seq_len", "bool"], ins_mask),
        cast(T["batch_size", "seq_len", "bool"], del_mask),
        cast(T["batch_size", "seq_len", "long"], ins_tokens),
        max_seq_len=model.max_seq_len,
        pad_token=PAD_TOKEN,
    )

    step_logprob = None
    if return_logprob:
        active_mask = non_pad_mask.float()

        p_ins_safe = p_ins.clamp(min=EPS, max=1 - EPS)
        p_del_sub_safe = p_del_sub.clamp(min=EPS, max=1 - EPS)
        prob_del_safe = prob_del.clamp(min=EPS, max=1 - EPS)

        lp_ins = torch.where(ins_mask, torch.log(p_ins_safe), torch.log1p(-p_ins_safe)) * active_mask
        lp_del_sub = torch.where(del_sub_mask, torch.log(p_del_sub_safe), torch.log1p(-p_del_sub_safe)) * active_mask

        del_event_mask = (del_mask & del_sub_mask).float()
        sub_event_mask = (sub_mask & del_sub_mask).float()
        lp_split = torch.log(prob_del_safe) * del_event_mask + torch.log1p(-prob_del_safe) * sub_event_mask

        ins_token_probs = torch.gather(ins_probs, 2, ins_tokens.unsqueeze(-1)).squeeze(-1).clamp_min(EPS)
        sub_token_probs = torch.gather(sub_probs, 2, sub_tokens.unsqueeze(-1)).squeeze(-1).clamp_min(EPS)

        lp_tokens = torch.log(ins_token_probs) * (ins_mask & non_pad_mask).float()
        lp_tokens += torch.log(sub_token_probs) * (sub_mask & non_pad_mask).float()

        step_logprob = (lp_ins + lp_del_sub + lp_split + lp_tokens).sum(dim=1)

    t_next = t + adapt_h
    return x_next, t_next, step_logprob

def sample(
    guidance: Optional[Callable] = None,
    return_logprob: bool = False,
    target_y: Optional[torch.Tensor] = None,
    n_samples: int = 1,
    n_steps: int = 1000,
    initial_x: Optional[torch.Tensor] = None,
    return_trajectory: bool = False,
    alpha: AlphaType = 5,  # reward function parameter for guidance
    beta: int = 5, # reward sharpening
    top_k_percentile: Optional[float] = None,
    collect_pre_guidance_rates: Optional[dict[str, list[float]]] = None,
):
    """Shared sampler for unguided and guided inference, from x0 to x1."""
    model.eval()
    default_h = 1.0 / n_steps

    if initial_x is not None:
        x_t = initial_x.detach().cpu().clone()
    else:
        print(f"DEBUG: initial_x is None for {guidance}")
        x_0, _, _, _, _, _ = make_batch(batch_size=n_samples, min_length=min_seq_len, max_length=max_seq_len,
            vocab_size=V, coupling=coupling, seq_align_fn=seq_align_fn, num_cycles_fn=num_cycles_fn, x_int_fn=x_int_fn)
        x_t = x_0.detach().cpu()

    t = torch.zeros(x_t.shape[0], 1) # start from t=0
    step_logprobs = []
    trajectory = [x_t.clone()] if return_trajectory else None

    while t.max().item() <= (1.0 - default_h): # loops from t=0 to T, backed by CTMC
        x_t, t, step_lp = _ctmc_step(
            x_t=x_t,
            t=t,
            default_h=default_h,
            guidance=guidance,
            target_y=target_y,
            return_logprob=return_logprob,
            alpha=alpha,
            beta=beta,
            top_k_percentile=top_k_percentile,
            collect_pre_guidance_rates=collect_pre_guidance_rates,
        )
        if return_trajectory:
            trajectory.append(x_t.clone())
        if return_logprob and step_lp is not None:
            step_logprobs.append(step_lp)

    result = {
        "final": x_t,
        "trajectory": trajectory,
        "logprob": sequence_logprob(step_logprobs) if return_logprob else None,
    }
    return result


# %%
# Unguided baseline with the sampler above. The evaluation pipeline (lpdp_eval.run_unguided) runs the
# same loop over the same _ctmc_step; check that it reproduces sample() exactly for a fixed seed.
N_STEPS = 256
default_h = 1.0 / N_STEPS

torch.manual_seed(EVAL_SEED)
out_unguided = sample(n_steps=N_STEPS, initial_x=x0_eval)
x_ref = LE.run_unguided(lambda x, t: _ctmc_step(x, t, default_h)[:2], x0_eval, N_STEPS, EVAL_SEED)
assert torch.equal(out_unguided["final"], x_ref), "evaluation baseline differs from sample()"
for name in REWARD_VALS:
    print(f"unguided R_{name}: {reward_of_states(name, out_unguided['final']).mean():.4f}")
plot_sequences(out_unguided["final"][:4, 1:].numpy(), title="Unguided samples x1", pad_token=PAD_TOKEN)

# %% [markdown]
# ### B.3. LPDP

# %% [markdown]
# LPDP (*Local Perturbation Discrete Programming*) is essentially a local lookahead performed stepwise to optimize toward the reward. 
#     ![lpdp_fig1](static/lpdp_fig1.png)
#     _Taken from Figure 1 of the LPDP paper_
#
# The grand scheme can be described in 5 steps as below:
#
# 0. Convert the rates $u$ into a normalized *base edit proposal*, which gives the probability of choosing edit $a$ given the current sequence $x$ at time $t$. $$p_0(a|x,t)=\frac{u^{\theta}_t(f(x,a)|x)}{\sum_{a'\in A(x)}{u^{\theta}_t(f(x,a')|x)}}$$

# %%
# LPDP lives in lpdp.py (one function per stage, unit-tested in tests/test_lpdp.py). The cells below run
# each stage on one real state so the intermediate quantities can be inspected.
import lpdp as LP
from lpdp import LPDPConfig

h_fn = lambda t: get_adaptive_h(default_h, t, scheduler)            # the sampler's own step size
unguided_step = lambda x, t: _ctmc_step(x, t, default_h)[:2]        # the sampler's own step
max_len = model.max_seq_len - 1                                     # amplitude tokens (BOS takes a slot)
cfg = LPDPConfig()
print(cfg)

# A state from the middle of an unguided trajectory, at the step where the default window starts.
torch.manual_seed(EVAL_SEED)
traj = sample(n_steps=N_STEPS, initial_x=x0_eval[:1], return_trajectory=True)["trajectory"]
s_demo = cfg.window_range(LP.count_steps(N_STEPS, h_fn))[0]
z_demo = LP.states_to_bytes(traj[s_demo])[0]
t_demo = torch.zeros(1, 1)
for _ in range(s_demo):
    t_demo = t_demo + h_fn(t_demo)

# Stage 0: p0(a | x, t) over A(x) = all insertions, substitutions (to a different token) and deletions
p0_demo = LP.P0Cache(model, cfg.min_len, max_len)
R_demo = LP.CachedOracle(TokenReward("amp"))
tab = p0_demo.get([z_demo], float(t_demo))[0]
ops_all, _, _ = LP.decode(np.arange(tab.valid.size), tab.n)
print(f"step {s_demo}, t={float(t_demo):.4f}, n={tab.n}, |A(x)|={int(tab.valid.sum())}")
for o, name in enumerate(LP.OP_NAMES):
    m = tab.valid & (ops_all == o)
    print(f"  p0 mass on {name}: {np.exp(tab.logp0[m]).sum():.4f}  ({m.sum()} edits, max log p0 {tab.logp0[m].max():.2f})")


# %% [markdown]
# ##### B.3.1. Pruning the Candidate Edits (stages 1,2,3)

# %% [markdown]
# 1. Obtain the *exact one-step scoring* under the frozen reward oracle, $R: \mathcal{X} \to \mathbb{R}$, over all possible sequences $x'\in \{f(x,a)\}_a$ after applying some action $a = \{(op,i,tok)|op\in\{ins, sub, del\},tok\in V\}$: $$q_t(x,a)=\log p_0(a|x,t)+\beta \Delta R(x,a)$$
#     - The first term keeps the edit close to the pretrained edit flows model, while the second term favors edits that increase the reward.
#     - Denote $q^*_t(x_t)=\max_a{q_t(x_t,a)}$ as the best one-step root score. Define the *uncapped score band* as edits of score at most $\delta$ below the best score, for some tolerance $\delta$:$$\mathcal{B}_{\delta}(x_t)=\{a\in A(x_t):q_t(x_t,a) ≥ q^*_t(x_t)-\delta\}$$Optionally, we can take the top $K_{root}$ of this band to construct $\mathcal{B}_{\delta, K_{root}}=TopK_{K_{root}}(\mathcal{B}_{\delta}(x_t);q_t(x_t, \cdot))$, where the top-k operation is taken by the one-step score $q_t$ (this is the one used by LPDP).
#
#     Here $\delta$ and $K$ essentially do the same thing, so feel free to sweep them to see which one's binding most of the time. 
#
#     Note that this step already requires the same # oracal calls as exact guidance, and thus LPDP has a high stepwise compute cost. 
#
# 2. For each retained edit $a \in \mathcal{B}_{\delta, K_{root}}$, let the child sequence be $y_a=f(x,a)$. We restrain the set of second-edits $\mathcal{N}_r(z,a_{prev})$ to some local proximity of $a$, by a radius $r$, where $z$ is some state reachable via one of these secondary edits on $y_a$. 
#     - Then we score each of these edit $b \in \mathcal{N}_r(z,a_{prev})$ using the same equation in step 1: $q_{t+i}(z,b)=\log p_0(b|z,t+i)+\beta[R(f(z,b))-R(z)]$. 
#     - Note that we require another base model call on $z$ here, so, again, LPDP could be quite computationally heavy. 
#
# 3. *Typed local candidate*: we further filter the candidate edits based on top-K and one of the three typed local candidate rules:
#     1. Mixed: keeps the local top-K edits across all edit types, 
#     2. Same-type after top-K (ST-after): first ranks the mixed shortlist and then filters it by the same edit type as the current local parent edit, and 
#     3. Same-type first (ST-first): first restricts to that edit type and then ranks within the typed subset.
#
#     Empty-set fallbacks: ST-after falls back to the Mixed shortlist, ST-first falls back to the Mixed set.
#     
#     After this step, we get the set of final local candidate edits, denoted as $\mathcal{C(z,a_{prev})}\subseteq \mathcal{N(z,a_{prev})}$. 
#     
#     Here I use ST-after by default, since this is what the authors' ablations studies demonstrated to be effective in _Table 1_. Feel free to play with other rules via the function argument. 

# %%
def edit_frame(z, idx, logp0, q=None, R=None):
    op, pos, tok = LP.decode(np.asarray(idx), len(z))
    df = pd.DataFrame(dict(op=[LP.OP_NAMES[o] for o in op], pos=pos, tok=tok, log_p0=logp0[idx]))
    if q is not None:
        df["q"] = q[idx]
    if R is not None:
        df["dR"] = LP.reward_children(z, np.asarray(idx), R) - R.query_one(z)
    return df

# Stage 1: exact one-step scores over ALL of A(x_t), the score band, and its top-K_root
q_root, R_x = LP.root_scores(tab, R_demo, cfg.beta)
band, kept, q_star = LP.root_band(q_root, tab.valid, cfg.delta, cfg.K_root)
print(f"R(x)={R_x:.4f}  q*={q_star:.3f}  |B_delta|={band.size}  |B_delta,Kroot|={kept.size}  "
      f"oracle calls so far: {R_demo.logical} requested / {R_demo.actual} evaluated")
display(edit_frame(z_demo, kept, tab.logp0, q_root, R_demo))

# Stages 2-3 for the best root a: y_a = f(x, a), its radius-r neighbourhood N_r and typed candidate sets C
a0 = int(kept[0])
op0, pos0, _ = LP.decode1(a0, tab.n)
y = LP.apply_edit(z_demo, a0)
t_next = t_demo + h_fn(t_demo)                                      # continuation scored at t + h
tab_y = p0_demo.get([y], float(t_next))[0]
N = LP.local_neighborhood(tab_y, op0, pos0, cfg.r)
N_ops, _, _ = LP.decode(N, tab_y.n)
print(f"a = ({LP.OP_NAMES[op0]}, {pos0}); |N_r(y_a, a)| = {N.size}")
for rule in LP.RULES:
    C, fb = LP.typed_candidates(N, tab_y.logp0[N], N_ops, op0, rule, cfg.K_loc)
    print(f"  {rule:8s}: |C|={C.size} fallback={fb}  types={[LP.OP_NAMES[o] for o in LP.decode(C, tab_y.n)[0]]}")

# %% [markdown]
# ##### B.3.2. Lookahead & Backup (stages 4,5)

# %% [markdown]
# 4. Local Lookahead: for each lookahead graph rooted at some child sequence $y_a$, do a depth-$H$ lookahead with branching factor $K_{loc}$, where for each layer of depth we repeat stages 0, 1 (scoring only), 2, and 3. $H=1$ corresponds to pure one-step root scoring. Only the radius, the typed rule and $K_{loc}$ prune inside the recursion; $\delta$ and $K_{root}$ apply at the root only. A node at depth $i$ is scored at the advanced time index $t+i$, i.e. the sampler's time $i$ steps later, with a fresh model pass.
# 5. Local re-solving backup: given a lookahead graph, we compute the optimum edit by computing the root-local continuation value $V$ using either a soft LSE backup or a hard Max backup. 
#     - *Soft LSE backup*: $V^{lse}_h(z,a_{prev})=\tau\log\sum_{b\in C(z,a_{prev})}{exp(\frac{q(z,b)+\gamma V^{lse}_{h-1}(f(z,b),b)}{\tau})}$.
#     - *Max backup*: $V^{max}_h(z,a_{prev})=\max_{b\in C(z,a_{prev})}[q(z,b)+\gamma V^{max}_{h-1}(f(z,b),b)]$.
#     - Base case for both: $V_0(z, a_{prev}) = 0$
#     
#     The implementation defaults to the **Max** backup (`backup="max"`), as the implementation spec for this baseline requires; LSE is available with `backup="lse"`. An earlier draft of this note defaulted to LSE, following the ablations in _Table 1_. $\gamma$ is the discount inside the recursion and does not involve $\lambda$.
#     
#     Given $V$ and $q_t$, the final score and selection rule are: $$S_{\text{LPDP}}(x_t,a)=q_t(x_t,a)+\lambda\,V_{H-1}\big(f(x_t,a),\,a\big),\qquad a^\star=\arg\max_{a\in\mathcal{B}_{\delta,K_{root}}(x_t)} S_{\text{LPDP}}(x_t,a)$$Apply only $a^\star$ at this step, then re-plan from the new sequence. $\lambda$ appears only here, so $H=1$ or $\lambda=0$ reduces exactly to one-step root planning.

# %%
# Stage 4: local graphs below every retained root (levels 1..H-1), then the backup V_{H-1}
roots, info = LP.expand_local_graph(z_demo, kept, t_demo, h_fn, cfg, p0_demo, R_demo)
V_max = np.array([LP.backup_value(nd, cfg.H - 1, cfg.gamma, "max", cfg.tau) for nd in roots])
V_lse = np.array([LP.backup_value(nd, cfg.H - 1, cfg.gamma, "lse", cfg.tau) for nd in roots])
print(info)

# Stage 5: S_LPDP over the retained roots, and whether the lookahead changes the decision
i_s, i_q, S = LP.select_root(q_root[kept], V_max, cfg.lam)
df_root = edit_frame(z_demo, kept, tab.logp0, q_root).assign(V_max=V_max, V_lse=V_lse, S_LPDP=S)
display(df_root.style.highlight_max(subset=["q", "S_LPDP"]))
print(f"argmax q_t -> row {i_q};  argmax S_LPDP -> row {i_s};  lookahead changed the decision: {i_s != i_q}")

# The same step through the public entry point (fresh caches => counts without carry-over)
z_next, rec = LP.lpdp_step(z_demo, t_demo, h_fn, cfg, LP.P0Cache(model, cfg.min_len, max_len),
                           LP.CachedOracle(TokenReward("amp")))
assert rec["changed"] == (i_s != i_q)
rec

# %% [markdown]
# ##### B.3.3. Other details to note

# %% [markdown]
# 1. Guidance Window: while guidance in general applies to every step, the authors chose to use a guidance window at the beginning and in the end. But the reasons are quite specific to their choice of benchmark and reward. 
#
#     Here the window is `window_frac=(start, end)` (fractions of the sampler steps) or `window_steps=(start, end)` (explicit step indices). Outside it, the unguided `_ctmc_step` above runs unchanged. **Default: the last 16 of 256 steps, `window_frac=(240/256, 1.0)`.** A pilot over early (0-16), middle (120-136) and late (240-256) windows, with 32 chains, seed 0 and all other parameters at their defaults, favoured the late window for both rewards. B.4 reproduces it. This goes against the "early for a global reward" heuristic, even though `amp` and `smooth` are both global. With this checkpoint the unguided flow rewrites most of the sequence (about 77 insertions and 77 deletions per chain), and a guided step applies a single edit, so edits made early are largely overwritten before $t=1$.
# 2. Default Parameters (reference: _Table 7_)
#
# | Parameter | Value |
# | --- | --- |
# | Edit-Flows Steps | 256 |
# | Reward-guided rollout steps | 16 (window: steps 240-255) |
# | Reward weight $\beta$ | 20.0 |
# | Root-band tolerance $\delta$ | 2.0 |
# | Root-band Cap $K_{root}$| 16 |
# | Lookahead depth $H$| 2 |
# | Local neighborhood radius $r$ | 1 |
# | Local cap $K_{loc}$ | 8 |
# | LSE temperature $\tau$ | 1.0 |
# | Discount $\gamma$ | 1.0 |
# | LPDP Strength $\lambda$ | 0.5 |
# | Typed rule $\rho$ | ST-after |
# | Backup | Max |
#
# 3. Implementation choices where the write-up leaves room (all in `lpdp.py`):
#     - **Time index.** "$t+i$" is the sampler's own time $i$ steps later: $t_{s+i}$, obtained by iterating the adaptive step $h$. One guided step advances $t$ by $h$, like an unguided step, so the depth-1 lookahead at step $s$ is evaluated at exactly the time of step $s+1$, and its $p_0$ is reused from cache.
#     - **$A(x)$.** All insertions of an amplitude token at any of the $n+1$ gaps, all substitutions to a *different* amplitude token (a substitution to the same token is not a jump), and all deletions. Excluded: special tokens, length $> $ `model.max_seq_len - 1`, and deletions below `min_len = 1`. $p_0$ is normalized over distinct *edits*; two edits that produce the same sequence each keep their own mass. The indel checkpoint's substitution rate is $\approx 0$, so substitutions essentially never reach the band.
#     - **Sites and radius.** Doubled integer coordinates: token $k$ sits at $2k$, gap $g$ at $2g-1$. The previous edit sits at $2g$ (ins: the new token), $2k$ (sub) or $2k-1$ (del: the hole), and $\mathcal N_r=\{b:|{\rm site}(b)-{\rm site}(a_{prev})|\le 2r\}$. With $r=1$ after an insertion, this covers the new token, its two neighbours and the two gaps beside it. `r=0` is rejected for ST-after and ST-first, because the same-type subset is then always empty after an insertion or deletion.
#     - **Oracle calls in the lookahead.** $R$ is evaluated only on $\mathcal C$, not on all of $\mathcal N_r$, because $\mathcal C$ is ranked by $p_0$ alone; the scores are identical.
#     - **Empty $\mathcal C$** (no valid edit near $a_{prev}$) is treated as terminal, $V=0$, and counted (`n_empty_C`).
#     - **$\lambda=0$** skips the lookahead, since $\lambda V$ vanishes; $H=1$ has $V_0=0$ by definition.
#     - **Ties** are broken by the smaller flat edit index, deterministically.

# %% [markdown]
# ### B.4. Evaluation
#
# Protocol: `EVAL_N = 32` chains from the same low-frequency sine prior batch `x0_eval` and the same seed. The baseline is the unguided `sample()` from B.2. LPDP runs through `LP.lpdp_sample`, which calls the same `_ctmc_step` outside its window. Inside the window, guided steps consume no random numbers. With the late window, the first 240 steps of each chain are therefore identical in both runs, and the paired difference isolates the effect of the 16 guided steps.
#
# Instrumentation, recorded for every guided step and every chain:
# - **Oracle calls** and **model forward passes**, kept separate. *Uncached* counts every $R(\cdot)$ or $p_0(\cdot\mid\cdot,t)$ the algorithm requests, which is the cost without caching. *Actual* counts what was evaluated after the caches ($R$ keyed by sequence; $p_0$ keyed by sequence and time index).
# - **`changed`**: whether $\arg\max S_{\rm LPDP}$ differs from $\arg\max q_t$, i.e. whether the lookahead changed the decision at that step.

# %%
# B.4.1 Guidance window: early / middle / late 16-step windows, both rewards, all other parameters at defaults
SHOW = ["guided_reward", "config", "window", "final_amp", "final_smooth", "final_length", "delta_vs_unguided", "delta_se",
        "frac_rows_improved", "frac_steps_lookahead_changed_choice", "oracle_calls_per_step_uncached",
        "oracle_calls_per_step_actual", "oracle_cache_hit_rate", "fwd_passes_per_step_uncached",
        "fwd_passes_per_step_actual", "p0_cache_hit_rate", "mean_band_size", "fallback_rate", "wall_s"]

window_cfgs = {w: LPDPConfig(window_frac=None, window_steps=LE.WINDOWS[w]) for w in ["early", "mid", "late"]}
df_win, outs_win, x_unguided = LE.evaluate(model, device, unguided_step, h_fn, ["amp", "smooth"], window_cfgs,
                                           N=EVAL_N, seed=EVAL_SEED, n_steps=N_STEPS)
assert torch.equal(x_unguided, out_unguided["final"])          # same baseline as B.2
assert LPDPConfig().window_range(LP.count_steps(N_STEPS, h_fn)) == LE.WINDOWS["late"]   # default == late
df_win[SHOW].round(4)

# %% [markdown]
# Per-guided-step instrumentation for the default configuration (late window). Each row of `stats` is one (step, chain) pair. The table below averages over chains at each step, and `summarize_stats` averages over all guided steps.

# %%
# B.4.2 Instrumentation of the default config
out_def = outs_win[("amp", "late")]
stats_df = pd.DataFrame(out_def["stats"])
per_step = stats_df.groupby("step")[["oracle_logical", "oracle_actual", "fwd_logical", "fwd_actual", "changed",
                                     "band_size", "kept_size", "R_before", "R_after"]].mean()
display(per_step.round(4))
display(pd.Series(LP.summarize_stats(out_def["stats"])).to_frame("amp, late (default)"))
print("edit types applied:", stats_df["a_op"].value_counts().to_dict(),
      "| argmax-q edit types:", stats_df["aq_op"].value_counts().to_dict())

fig, ax = plt.subplots(1, 3, figsize=(15, 3.5))
for rw in ["amp", "smooth"]:
    st = pd.DataFrame(outs_win[(rw, "late")]["stats"]).groupby("step")
    ax[0].plot(st["changed"].mean(), marker="o", label=rw)
    ax[1].plot(st["oracle_logical"].mean(), marker="o", label=f"{rw} uncached")
    ax[1].plot(st["oracle_actual"].mean(), ls="--", label=f"{rw} actual")
    ax[2].plot(st["R_after"].mean() - st["R_before"].mean(), marker="o", label=rw)
ax[0].set(title="fraction of chains where the lookahead changed the pick", xlabel="sampler step")
ax[1].set(title="reward-oracle calls per guided step", xlabel="sampler step")
ax[2].set(title="mean one-step reward change of the applied edit", xlabel="sampler step")
for a in ax:
    a.grid(alpha=.3); a.legend()
plt.tight_layout(); plt.show()

# %% [markdown]
# Ablations around the default configuration (late window). `H=1`, `lam=0` and `K_root=1` are three routes to one-step root planning (the argmax of $q_t$), so the cell asserts that their samples are identical. Comparing them with the default row shows what the depth-2 lookahead adds on top of one-step planning.

# %%
# B.4.3 Ablations around the default (late window): typed rule x backup, depth, strength, root cap, beta.
# H=1, lam=0 and K_root=1 are all one-step root planning (argmax q_t), so their samples must coincide exactly.
import dataclasses
D = LPDPConfig()
abl_cfgs = {"default (st_after, max)": D}
for rule in LP.RULES:
    for backup in LP.BACKUPS:
        if (rule, backup) != (D.rule, D.backup):
            abl_cfgs[f"{rule}, {backup}"] = dataclasses.replace(D, rule=rule, backup=backup)
abl_cfgs.update({
    "H=1": dataclasses.replace(D, H=1), "lam=0": dataclasses.replace(D, lam=0.0), "K_root=1": dataclasses.replace(D, K_root=1),
    "H=3": dataclasses.replace(D, H=3), "lam=1": dataclasses.replace(D, lam=1.0),
    "beta=5": dataclasses.replace(D, beta=5.0), "beta=100": dataclasses.replace(D, beta=100.0),
})
df_abl, outs_abl, _ = LE.evaluate(model, device, unguided_step, h_fn, ["amp", "smooth"], abl_cfgs,
                                  N=EVAL_N, seed=EVAL_SEED, n_steps=N_STEPS)
for rw in ["amp", "smooth"]:
    one_step = [outs_abl[(rw, k)]["final"] for k in ["H=1", "lam=0", "K_root=1"]]
    assert all(torch.equal(one_step[0], o) for o in one_step[1:]), "one-step reductions disagree"
df_abl[SHOW].round(4)

# %%
# B.4.4 Samples: unguided vs LPDP (default config) under each reward, same chains
rows = [0, 1, 2]
fig, ax = plt.subplots(len(rows), 3, figsize=(15, 2.6 * len(rows)), sharey=True)
panels = [("unguided", out_unguided["final"]), ("LPDP, R_amp", outs_win[("amp", "late")]["final"]),
          ("LPDP, R_smooth", outs_win[("smooth", "late")]["final"])]
for i, r in enumerate(rows):
    for j, (name, X) in enumerate(panels):
        a = X[r][X[r] < LP.V].numpy() / LP.V
        ax[i, j].plot(a, ".-", ms=3, lw=.6)
        ax[i, j].set_title(f"{name}  chain {r}: amp={a.mean():.3f}, smooth={-np.mean(np.diff(a)**2) * (len(a)-1)/len(a):.3f}",
                           fontsize=9)
plt.tight_layout(); plt.show()

# Note: the unguided _ctmc_step does not mask the BOS row, so BOS can be deleted/substituted in unguided steps.
bos_lost = (out_unguided["final"][:, 0] != BOS_TOKEN).float().mean().item()
print(f"fraction of unguided chains whose row 0 is no longer BOS at t=1: {bos_lost:.3f}")
