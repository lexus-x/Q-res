"""
Loss functions for Q-Res training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantileCrossingLoss(nn.Module):
    """
    Quantile crossing penalty to enforce monotonicity in predicted quantiles.
    
    When quantiles cross (q_k > q_{k+1}), it indicates distributional pathology
    often associated with overconfident hallucinations.
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(self, q_pred: torch.Tensor) -> torch.Tensor:
        """
        Compute crossing penalty.
        
        Args:
            q_pred: Quantile predictions [B, K, D] where K=num_quantiles, D=action_dim
        
        Returns:
            loss: Scalar penalty
        """
        # Compute consecutive differences
        diff = q_pred[:, 1:, :] - q_pred[:, :-1, :]  # [B, K-1, D]
        
        # Penalty for negative differences (crossings)
        violations = F.relu(-diff)
        
        if self.reduction == 'mean':
            return (violations ** 2).mean()
        elif self.reduction == 'sum':
            return (violations ** 2).sum()
        else:
            return (violations ** 2)


class BehaviorCloningLoss(nn.Module):
    """
    Standard behavior cloning loss (MSE between predicted and expert actions).
    """
    
    def __init__(self, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
    
    def forward(
        self,
        mu_pred: torch.Tensor,
        action_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute MSE loss.
        
        Args:
            mu_pred: Predicted mean actions [B, D]
            action_target: Expert actions [B, D]
        
        Returns:
            loss: Scalar MSE
        """
        mse = (mu_pred - action_target) ** 2
        
        if self.reduction == 'mean':
            return mse.mean()
        elif self.reduction == 'sum':
            return mse.sum()
        else:
            return mse


class QResCompositeLoss(nn.Module):
    """
    Composite loss for Q-Res training: BC + Quantile Crossing + Weight Decay.
    """
    
    def __init__(
        self,
        alpha: float = 0.1,
        beta: float = 0.01,
    ):
        """
        Args:
            alpha: Weight for quantile crossing loss
            beta: Weight for weight decay (L2 regularization)
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.bc_loss = BehaviorCloningLoss()
        self.cross_loss = QuantileCrossingLoss()
    
    def forward(
        self,
        mu_corr: torch.Tensor,
        sigma_corr: torch.Tensor,
        q_pred: torch.Tensor,
        action_target: torch.Tensor,
        model_params: torch.Tensor,
    ) -> dict:
        """
        Compute composite loss.
        
        Args:
            mu_corr: Corrected mean [B, D]
            sigma_corr: Corrected std [B, D]
            q_pred: Quantile predictions [B, K, D]
            action_target: Expert actions [B, D]
            model_params: Model parameters for L2 regularization
        
        Returns:
            losses: Dict with individual loss components and total
        """
        loss_bc = self.bc_loss(mu_corr, action_target)
        loss_cross = self.cross_loss(q_pred)
        loss_l2 = self.beta * (model_params ** 2).sum()
        
        loss_total = loss_bc + self.alpha * loss_cross + loss_l2
        
        return {
            'total': loss_total,
            'bc': loss_bc,
            'crossing': loss_cross,
            'l2': loss_l2,
        }
