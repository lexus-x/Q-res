"""
Utility functions for Q-Res.
"""

import torch
from typing import Optional


def compute_quantiles(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    tau_values: torch.Tensor,
) -> torch.Tensor:
    """
    Compute quantiles from Gaussian parameters.
    
    Args:
        mu: Mean [B, D]
        sigma: Std dev [B, D]
        tau_values: Quantile levels [K]
    
    Returns:
        quantiles: [B, K, D]
    """
    # Inverse normal CDF via error function
    phi_inv = torch.erfinv(2 * tau_values - 1) * torch.sqrt(torch.tensor(2.0))
    phi_inv = phi_inv.to(mu.device)
    
    # [B, 1, D] + [B, 1, D] * [K, 1] -> [B, K, D]
    quantiles = mu.unsqueeze(1) + sigma.unsqueeze(1) * phi_inv.view(-1, 1)
    
    return quantiles


def enforce_monotonicity(
    q_pred: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Enforce monotonicity in quantile predictions via isotonic regression.
    
    Args:
        q_pred: Quantile predictions [B, K, D]
        epsilon: Minimum spacing between quantiles
    
    Returns:
        q_mono: Monotonically increasing quantiles [B, K, D]
    """
    B, K, D = q_pred.shape
    q_mono = q_pred.clone()
    
    # Simple forward pass: ensure each quantile >= previous + epsilon
    for k in range(1, K):
        q_mono[:, k, :] = torch.max(
            q_mono[:, k, :],
            q_mono[:, k-1, :] + epsilon
        )
    
    return q_mono


def visualize_quantiles(
    q_pred: torch.Tensor,
    action_names: Optional[list] = None,
    save_path: Optional[str] = None,
):
    """
    Visualize quantile predictions (requires matplotlib).
    
    Args:
        q_pred: Quantile predictions [B, K, D]
        action_names: Names for each action dimension
        save_path: Path to save figure (None = show)
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed. Install with: pip install matplotlib")
        return
    
    q_pred = q_pred.detach().cpu()
    B, K, D = q_pred.shape
    
    if action_names is None:
        action_names = [f"Action {i}" for i in range(D)]
    
    fig, axes = plt.subplots(1, D, figsize=(5*D, 4))
    if D == 1:
        axes = [axes]
    
    tau_values = torch.linspace(0.1, 0.9, K)
    
    for d in range(D):
        ax = axes[d]
        for b in range(B):
            ax.plot(tau_values.numpy(), q_pred[b, :, d].numpy(), 
                   label=f'Batch {b}', marker='o')
        
        ax.set_xlabel('Quantile Level (τ)')
        ax.set_ylabel('Action Value')
        ax.set_title(f'{action_names[d]}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved quantile visualization to {save_path}")
    else:
        plt.show()


def count_parameters(model: torch.nn.Module) -> int:
    """
    Count trainable parameters in a model.
    
    Args:
        model: PyTorch model
    
    Returns:
        num_params: Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
