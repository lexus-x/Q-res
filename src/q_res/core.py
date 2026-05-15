"""
Q-Res Core: Quantile-Based Residual Regularization for VLA Action Distributions

This module implements the QResWrapper class that wraps a frozen VLA backbone
and applies quantile crossing penalties to correct hallucinated action distributions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any


class QResWrapper(nn.Module):
    """
    Quantile-Based Residual Regularization wrapper for frozen VLA models.
    
    Operates purely in action distribution space, detecting and suppressing
    overconfident predictions in OOD scenarios via quantile crossing penalties.
    
    Args:
        vla_backbone: Frozen VLA model (e.g., Octo, RT-2) with methods:
            - get_action_distribution(images, language, proprio) -> (mu, sigma)
            - get_hidden_state() -> latent features for quantile head
        num_quantiles: Number of quantiles to predict (default: 5)
        action_dim: Dimensionality of action space (default: 7 for Sawyer arm)
        hidden_dim: Hidden dimension of quantile head MLP (default: 64)
    """
    
    def __init__(
        self,
        vla_backbone: nn.Module,
        num_quantiles: int = 5,
        action_dim: int = 7,
        hidden_dim: int = 64,
    ):
        super().__init__()
        
        # Freeze the backbone completely
        self.vla = vla_backbone
        for param in self.vla.parameters():
            param.requires_grad = False
        
        self.num_quantiles = num_quantiles
        self.action_dim = action_dim
        self.tau_values = torch.linspace(0.1, 0.9, num_quantiles)  # [0.1, 0.3, 0.5, 0.7, 0.9]
        
        # Quantile head: predicts residual corrections to quantile positions
        self.quantile_head = nn.Sequential(
            nn.Linear(256, hidden_dim),  # Assumes VLA hidden dim = 256 (Octo-small)
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_quantiles * action_dim),
        )
        
        # Learnable regularization parameters
        self.lambda_cross = nn.Parameter(torch.tensor(0.1))
        self.gamma = nn.Parameter(torch.tensor(0.5))
        
        # Register tau_values as buffer for GPU compatibility
        self.register_buffer('tau_buf', self.tau_values)
    
    def _compute_quantiles(
        self,
        mu: torch.Tensor,
        sigma: torch.Tensor,
        q_residuals: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute quantile predictions from Gaussian parameters and residuals.
        
        Args:
            mu: Mean of action distribution [B, action_dim]
            sigma: Std dev of action distribution [B, action_dim]
            q_residuals: Learned residuals from quantile head [B, num_quantiles * action_dim]
        
        Returns:
            q_pred: Quantile predictions [B, num_quantiles, action_dim]
        """
        # Reshape residuals
        q_residuals = q_residuals.view(-1, self.num_quantiles, self.action_dim)
        
        # Compute inverse normal CDF for tau values
        phi_inv = torch.erfinv(2 * self.tau_buf - 1) * torch.sqrt(torch.tensor(2.0))
        phi_inv = phi_inv.to(mu.device)  # [num_quantiles]
        
        # Base quantiles from Gaussian assumption
        base_quantiles = mu.unsqueeze(1) + sigma.unsqueeze(1) * phi_inv.view(-1, 1)
        # [B, 1, action_dim] + [B, 1, action_dim] * [num_quantiles, 1] -> [B, num_quantiles, action_dim]
        
        # Add learned residuals
        q_pred = base_quantiles + q_residuals
        
        return q_pred
    
    def _quantile_crossing_penalty(self, q_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute quantile crossing penalty to enforce monotonicity.
        
        Args:
            q_pred: Quantile predictions [B, num_quantiles, action_dim]
        
        Returns:
            loss_cross: Scalar penalty for quantile crossings
        """
        # Compute differences between consecutive quantiles
        diff = q_pred[:, 1:, :] - q_pred[:, :-1, :]  # [B, num_quantiles-1, action_dim]
        
        # Penalty when diff < 0 (crossing occurs)
        violations = F.relu(-diff)  # [B, num_quantiles-1, action_dim]
        
        # Sum squared violations
        loss_cross = (violations ** 2).mean()
        
        return loss_cross
    
    def forward(
        self,
        images: torch.Tensor,
        language: Optional[torch.Tensor] = None,
        proprioception: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with quantile-based residual correction.
        
        Args:
            images: Visual input [B, C, H, W]
            language: Language embeddings [B, L, D] or None
            proprioception: Proprioceptive state [B, P] or None
        
        Returns:
            mu_corr: Corrected mean [B, action_dim]
            sigma_corr: Corrected std dev [B, action_dim]
            loss_cross: Quantile crossing penalty (scalar)
        """
        # Get base action distribution from frozen VLA
        mu, sigma = self.vla.get_action_distribution(images, language, proprioception)
        # [B, action_dim], [B, action_dim]
        
        # Get hidden state for quantile head
        h_vla = self.vla.get_hidden_state()  # [B, 256]
        
        # Predict quantile residuals
        q_residuals = self.quantile_head(h_vla)  # [B, num_quantiles * action_dim]
        
        # Compute quantile predictions
        q_pred = self._compute_quantiles(mu, sigma, q_residuals)  # [B, num_quantiles, action_dim]
        
        # Compute crossing penalty
        loss_cross = self._quantile_crossing_penalty(q_pred)
        
        # Apply distributional correction
        # Gradient-based mean shift
        grad_mu = torch.autograd.grad(
            loss_cross, mu, retain_graph=True, create_graph=False
        )[0]
        mu_corr = mu - self.lambda_cross * grad_mu
        
        # Variance inflation based on crossing penalty
        sigma_corr = sigma * torch.exp(-self.gamma * loss_cross.detach())
        
        # Ensure sigma stays positive and bounded
        sigma_corr = torch.clamp(sigma_corr, min=1e-6, max=10.0)
        
        return mu_corr, sigma_corr, loss_cross
    
    def sample_action(
        self,
        mu_corr: torch.Tensor,
        sigma_corr: torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """
        Sample action from corrected distribution.
        
        Args:
            mu_corr: Corrected mean [B, action_dim]
            sigma_corr: Corrected std dev [B, action_dim]
            deterministic: If True, return mean instead of sampling
        
        Returns:
            action: Sampled action [B, action_dim]
        """
        if deterministic:
            return mu_corr
        
        # Reparameterized sampling
        noise = torch.randn_like(mu_corr)
        action = mu_corr + sigma_corr * noise
        
        return action


class QuantileCrossingLoss(nn.Module):
    """
    Standalone quantile crossing loss for custom training loops.
    """
    
    def __init__(self, num_quantiles: int = 5):
        super().__init__()
        self.num_quantiles = num_quantiles
    
    def forward(self, q_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute quantile crossing penalty.
        
        Args:
            q_pred: Quantile predictions [B, num_quantiles, action_dim]
        
        Returns:
            loss: Scalar crossing penalty
        """
        diff = q_pred[:, 1:, :] - q_pred[:, :-1, :]
        violations = F.relu(-diff)
        loss = (violations ** 2).mean()
        return loss
