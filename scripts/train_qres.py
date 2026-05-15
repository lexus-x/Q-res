#!/usr/bin/env python3
"""
Training script for Q-Res wrapper on frozen Octo VLA.

Usage:
    python scripts/train_qres.py \
        --base_model octo-small \
        --dataset metaworld-mt10 \
        --num_quantiles 5 \
        --train_steps 2000 \
        --output_dir checkpoints/qres_octo_mt10
"""

import argparse
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path

# Import Q-Res components
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from q_res import QResWrapper, QuantileCrossingLoss
from q_res.utils import count_parameters


class MockOctoVLA(nn.Module):
    """
    Mock Octo VLA for demonstration.
    Replace with actual Octo model from transformers library.
    
    In production, use:
        from octo.model import OctoModel
        vla = OctoModel.load_pretrained("octo-small")
    """
    
    def __init__(self, hidden_dim: int = 256, action_dim: int = 7):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.action_dim = action_dim
        
        # Mock layers (in real Octo, these are the actual transformer weights)
        self.visual_encoder = nn.Conv2d(3, 64, kernel_size=7, stride=2)
        self.language_encoder = nn.Embedding(1000, hidden_dim)
        self.action_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2),  # mu + sigma
        )
    
    def get_action_distribution(self, images, language, proprioception):
        """Return mu, sigma from action head."""
        # Mock forward pass
        b = images.shape[0]
        h = torch.randn(b, self.hidden_dim, device=images.device)
        out = self.action_head(h)
        mu = out[:, :self.action_dim]
        sigma = torch.exp(out[:, self.action_dim:]) * 0.1
        return mu, sigma
    
    def get_hidden_state(self):
        """Return hidden state for quantile head."""
        # In real implementation, extract from transformer intermediate layer
        # This is a placeholder
        return torch.randn(1, self.hidden_dim, device=next(self.parameters()).device)


def create_synthetic_dataset(num_samples: int = 1000, action_dim: int = 7):
    """
    Create synthetic dataset for demonstration.
    Replace with actual MetaWorld dataset loading.
    """
    # Synthetic states and actions
    images = torch.randn(num_samples, 3, 224, 224)
    language = torch.randint(0, 1000, (num_samples, 16))
    proprio = torch.randn(num_samples, 8)
    actions = torch.randn(num_samples, action_dim)
    
    dataset = TensorDataset(images, language, proprio, actions)
    return dataset


def train_qres(args):
    """Main training loop."""
    
    print("=" * 60)
    print("Q-Res Training Script")
    print("=" * 60)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")
    
    # Load base VLA (frozen)
    print(f"\nLoading base model: {args.base_model}...")
    # In production: vla = OctoModel.load_pretrained(args.base_model)
    vla = MockOctoVLA(action_dim=args.action_dim)
    print(f"Base model loaded (mock implementation for demo)")
    
    # Wrap with Q-Res
    print("\nWrapping with Q-Res...")
    qres = QResWrapper(
        vla_backbone=vla,
        num_quantiles=args.num_quantiles,
        action_dim=args.action_dim,
        hidden_dim=args.hidden_dim,
    ).to(device)
    
    num_params = count_parameters(qres)
    print(f"Trainable parameters: ~{num_params:,} ({num_params/1000:.1f}K)")
    print(f"Base VLA parameters: frozen")
    
    # Create dataset
    print(f"\nCreating dataset: {args.dataset}...")
    # In production: load MetaWorld dataset
    dataset = create_synthetic_dataset(num_samples=args.num_samples, action_dim=args.action_dim)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    print(f"Dataset size: {len(dataset)} samples")
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        qres.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    
    # Loss
    criterion_cross = QuantileCrossingLoss()
    
    # Training loop
    print(f"\nStarting training for {args.train_steps} steps...")
    print(f"Batch size: {args.batch_size}, LR: {args.lr}")
    print("-" * 60)
    
    start_time = time.time()
    step = 0
    log_interval = 100
    
    qres.train()
    
    for epoch in range(args.train_steps // len(dataloader) + 1):
        for batch_idx, (images, language, proprio, actions) in enumerate(dataloader):
            if step >= args.train_steps:
                break
            
            # Move to device
            images = images.to(device)
            language = language.to(device)
            proprio = proprio.to(device)
            actions = actions.to(device)
            
            # Forward pass
            mu_corr, sigma_corr, loss_cross = qres(images, language, proprio)
            
            # Compute BC loss
            loss_bc = nn.functional.mse_loss(mu_corr, actions)
            
            # Composite loss
            loss_total = loss_bc + args.alpha * loss_cross
            
            # Backward pass
            optimizer.zero_grad()
            loss_total.backward()
            optimizer.step()
            
            # Logging
            if step % log_interval == 0:
                elapsed = time.time() - start_time
                print(f"Step {step:4d}/{args.train_steps} | "
                      f"Loss: {loss_total.item():.4f} | "
                      f"BC: {loss_bc.item():.4f} | "
                      f"Cross: {loss_cross.item():.4f} | "
                      f"Time: {elapsed:.1f}s")
            
            step += 1
        
        if step >= args.train_steps:
            break
    
    # Save checkpoint
    checkpoint_path = output_dir / "qres_checkpoint.pt"
    torch.save({
        'qres_state_dict': qres.state_dict(),
        'config': vars(args),
        'num_parameters': num_params,
    }, checkpoint_path)
    print(f"\nCheckpoint saved: {checkpoint_path}")
    
    # Final summary
    total_time = time.time() - start_time
    print("=" * 60)
    print("Training Complete!")
    print(f"Total time: {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Final loss: {loss_total.item():.4f}")
    print(f"Checkpoint: {checkpoint_path}")
    print("=" * 60)
    
    return qres


def main():
    parser = argparse.ArgumentParser(description="Train Q-Res wrapper on frozen VLA")
    
    # Model config
    parser.add_argument("--base_model", type=str, default="octo-small",
                       help="Base VLA model name")
    parser.add_argument("--num_quantiles", type=int, default=5,
                       help="Number of quantiles to predict")
    parser.add_argument("--action_dim", type=int, default=7,
                       help="Action space dimensionality")
    parser.add_argument("--hidden_dim", type=int, default=64,
                       help="Hidden dimension of quantile head")
    
    # Dataset
    parser.add_argument("--dataset", type=str, default="metaworld-mt10",
                       help="Dataset name")
    parser.add_argument("--num_samples", type=int, default=1000,
                       help="Number of training samples (for demo)")
    
    # Training
    parser.add_argument("--train_steps", type=int, default=2000,
                       help="Total training steps")
    parser.add_argument("--batch_size", type=int, default=256,
                       help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                       help="Weight decay")
    parser.add_argument("--alpha", type=float, default=0.1,
                       help="Weight for quantile crossing loss")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="checkpoints/qres_octo_mt10",
                       help="Output directory for checkpoints")
    
    args = parser.parse_args()
    train_qres(args)


if __name__ == "__main__":
    main()
