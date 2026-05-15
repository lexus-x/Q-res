"""Training script for Q-Res Vector Quantization module.

Trains the codebook and residual MLP on synthetic or real VLA data.
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import yaml
import os

# Add src to path
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.q_res.core import QResWrapper, VectorQuantizer


class MockVLA(nn.Module):
    """Mock VLA model for testing training pipeline."""
    
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.visual_encoder = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.project = nn.Linear(64, latent_dim)
    
    def forward(self, images: torch.Tensor):
        x = torch.relu(self.visual_encoder(images))
        x = self.pool(x).squeeze(-1).squeeze(-1)
        return self.project(x)


def generate_synthetic_data(batch_size: int, seq_len: int = 50):
    """Generate synthetic long-horizon trajectory data with drift."""
    images = torch.randn(batch_size * seq_len, 3, 224, 224)
    proprio = torch.randn(batch_size * seq_len, 7)
    
    # Create target actions with intentional drift pattern
    base_actions = torch.sin(torch.linspace(0, 4*3.14159, batch_size * seq_len)).unsqueeze(-1)
    drift = torch.cumsum(torch.randn(batch_size * seq_len, 1) * 0.01, dim=0)
    target_actions = base_actions + drift
    
    return TensorDataset(images, proprio, target_actions)


def train(config_path: str, epochs: int = 50, batch_size: int = 64):
    """Train Q-Res module."""
    
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on {device}")
    
    # Initialize mock VLA (replace with real Octo/RT-2 in production)
    mock_vla = MockVLA(latent_dim=config['vla_latent_dim']).to(device)
    
    # Wrap with Q-Res
    q_res = QResWrapper(
        vla_model=mock_vla,
        codebook_size=config['codebook_size'],
        embedding_dim=config['embedding_dim'],
        commitment_cost=config['commitment_cost'],
        hidden_dim=config['hidden_dim'],
        proprio_dim=config['proprio_dim']
    ).to(device)
    
    # Optimizer (only Q-Res parameters, VLA is frozen)
    optimizer = optim.Adam(q_res.parameters(), lr=config['learning_rate'])
    
    # Data
    dataset = generate_synthetic_data(batch_size * 10)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    print(f"Starting training for {epochs} epochs...")
    print(f"Codebook size: {config['codebook_size']}, Embedding dim: {config['embedding_dim']}")
    
    for epoch in range(epochs):
        total_loss = 0
        total_vq_loss = 0
        cluster_usage_sum = 0
        num_batches = 0
        
        for images, proprio, targets in dataloader:
            images, proprio, targets = images.to(device), proprio.to(device), targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            actions, vq_loss, vq_info = q_res(images, proprio)
            
            # Task loss (MSE between predicted and target actions)
            task_loss = nn.functional.mse_loss(actions, targets)
            
            # Total loss
            loss = task_loss + vq_loss
            
            # Backward
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_vq_loss += vq_loss.item()
            cluster_usage_sum += vq_info['cluster_usage']
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        avg_vq_loss = total_vq_loss / num_batches
        avg_cluster_usage = cluster_usage_sum / num_batches
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}: "
                  f"Loss={avg_loss:.4f}, "
                  f"VQ Loss={avg_vq_loss:.4f}, "
                  f"Cluster Usage={avg_cluster_usage:.2%}")
    
    print("\nTraining complete!")
    print(f"Final cluster usage: {avg_cluster_usage:.2%}")
    
    # Save checkpoint
    checkpoint = {
        'q_res_state_dict': q_res.state_dict(),
        'config': config,
        'epoch': epochs
    }
    torch.save(checkpoint, 'q_res_checkpoint.pt')
    print("Checkpoint saved to q_res_checkpoint.pt")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Q-Res module')
    parser.add_argument('--config', type=str, default='configs/q_res_config.yaml',
                        help='Path to config file')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Batch size')
    
    args = parser.parse_args()
    train(args.config, args.epochs, args.batch_size)
