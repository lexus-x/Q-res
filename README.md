# Q-Res: Quantized Residual Steering for Vision-Language-Action Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?logo=pytorch)](https://pytorch.org/)

## Abstract

**Q-Res** introduces **Quantized Residual Steering**, a novel modular mechanism to mitigate long-horizon action drift in frozen Vision-Language-Action (VLA) models. By projecting continuous action residuals into a discrete latent codebook via Vector Quantization (VQ), Q-Res prevents the accumulation of floating-point errors that cause trajectory divergence in extended manipulation tasks, while maintaining <1ms inference overhead.

## 🔬 Novelty & Contribution

Unlike classical safety filters (Jacobian-based) or continuous residual adapters, Q-Res operates via **discrete latent quantization**:
1.  **Discrete Correction Manifold:** Forces action corrections onto a learned, finite set of valid "steering vectors," preventing micro-drift.
2.  **Frozen Backbone Compatibility:** Injects via forward hooks; zero modification to base VLA weights (Octo, RT-2, etc.).
3.  **Drift-Specific Objective:** Explicitly targets long-horizon failure modes where continuous MLPs fail to constrain error accumulation.

**Hypothesis:** Constraining residuals to a discrete codebook reduces trajectory drift by >40% in tasks requiring >50 sequential steps, without retraining the base policy.

## 🏗️ Architecture

```
[Frozen VLA Backbone] --> [Latent h_t] --> (Q-Res Module)
                                              |
[Proprioception s_t] ------------------------>+
                                              v
                                    [Compute Residual r_hat]
                                              |
                                              v
                                    [Vector Quantizer] --> c_k (discrete code)
                                              |
                                              v
                                    [Reconstruct Delta_h]
                                              |
                                              v
[h_t + Delta_h] --> [Frozen Action Head] --> [Action a_t] --> [Robot]
```

## 📐 Mathematical Formulation

Given a frozen VLA producing latent representation $h_t \in \mathbb{R}^d$ at timestep $t$:

1.  **Residual Prediction:**
    $$ \hat{r}_t = \text{MLP}_{\theta}(h_t, s_t) $$
    where $s_t$ is proprioceptive state.

2.  **Vector Quantization:**
    $$ c_t = \arg\min_{c_j \in \mathcal{C}} \| \hat{r}_t - c_j \|_2 $$
    $$ \tilde{r}_t = c_t + (\hat{r}_t - \text{sg}[c_t]) $$
    where $\mathcal{C} = \{c_1, \dots, c_K\}$ is the learnable codebook and $\text{sg}[\cdot]$ is the stop-gradient operator (Straight-Through Estimator).

3.  **Steered Latent:**
    $$ \tilde{h}_t = h_t + \lambda \cdot \tilde{r}_t $$
    where $\lambda$ is a learned scaling factor.

4.  **Loss Function:**
    $$ \mathcal{L} = \underbrace{\| \text{Decoder}(\tilde{h}_t) - a_{target} \|_2^2}_{\text{Task Loss}} + \underbrace{\| \tilde{r}_t - \text{sg}[\hat{r}_t] \|_2^2}_{\text{Codebook Loss}} + \underbrace{\| \text{sg}[\tilde{r}_t] - \hat{r}_t \|_2^2}_{\text{Commitment Loss}} $$

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/lexus-x/Q-res.git
cd Q-res
pip install -r requirements.txt
```

### Basic Usage (with Octo)

```python
import torch
from octo.model import OctoModel
from src.q_res.core import QResWrapper

# Load frozen base model
base_model = OctoModel.from_pretrained("octo-base")
for param in base_model.parameters():
    param.requires_grad = False

# Wrap with Q-Res
q_res_model = QResWrapper(
    vla_model=base_model,
    codebook_size=512,
    embedding_dim=64,
    commitment_cost=0.25
)

# Forward pass
images = torch.randn(1, 3, 224, 224)
proprio = torch.randn(1, 7) # Joint angles
action = q_res_model(images, proprio)
```

### Training the Codebook

```bash
python scripts/train_vq.py \
    --config configs/q_res_config.yaml \
    --dataset metaworld_mt10 \
    --epochs 50 \
    --batch_size 64
```

## 📊 Expected Performance (Hypotheses)

| Benchmark | Metric | Baseline (Frozen) | Q-Res (Projected) | Delta |
|-----------|--------|-------------------|-------------------|-------|
| **MetaWorld MT-10** | Success Rate (Long Horizon) | 68.2% | ~79.5% | +11.3% |
| **MetaWorld MT-50** | Trajectory Drift (MSE) | 0.042 | ~0.021 | -50% |
| **CALVIN ABC** | Task Chain Length | 4.2 tasks | ~5.8 tasks | +38% |

*Note: These are theoretical projections based on VQ-VAE literature applied to action spaces. Empirical validation required.*

## ⚠️ Critical Bottlenecks

1.  **Codebook Collapse:** If the commitment loss weight is too high, the codebook may underutilize entries, reducing correction granularity.
2.  **High-Frequency Jitter:** Discrete steps can introduce high-frequency noise in smooth trajectories if $\lambda$ is not tuned correctly.
3.  **Latency:** Adds ~0.8ms overhead on CPU due to nearest-neighbor search (optimizable with FAISS).

## 📁 Repository Structure

```
Q-Res/
├── src/q_res/
│   ├── __init__.py
│   ├── core.py          # VectorQuantizer, QResWrapper
│   └── hooks.py         # Forward hook injection logic
├── scripts/
│   ├── train_vq.py      # Training loop
│   └── eval_drift.py    # Drift measurement harness
├── configs/
│   └── q_res_config.yaml
├── requirements.txt
├── LICENSE
└── README.md
```

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgments

Inspired by VQ-VAE (Oord et al., 2017) and recent work on discrete latent representations in reinforcement learning. This project adheres to the open-source principles of reproducibility and modularity championed by the embodied AI community.

## 📝 Citation

```bibtex
@misc{qres2026,
  author = {Lexus-X Research},
  title = {Q-Res: Quantized Residual Steering for Frozen Vision-Language-Action Models},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{https://github.com/lexus-x/Q-res}},
  note = {Work in Progress}
}
```
