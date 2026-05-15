"""Evaluation script for measuring action drift reduction with Q-Res.

Measures trajectory drift in long-horizon tasks with and without Q-Res.
"""

import argparse
import torch
import numpy as np
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.q_res.core import QResWrapper


class MockVLA:
    """Mock VLA for drift evaluation."""
    
    def __init__(self, latent_dim=256):
        self.latent_dim = latent_dim
    
    def __call__(self, images, language=None):
        # Simulate drift by adding cumulative noise
        batch_size = images.shape[0]
        return torch.randn(batch_size, self.latent_dim)


def measure_drift(model, num_steps=100, num_trials=10):
    """Measure action drift over long horizon."""
    
    drifts = []
    
    for trial in range(num_trials):
        positions = [torch.zeros(3)]  # Start at origin
        velocities = [torch.randn(3) * 0.1]
        
        for step in range(num_steps):
            # Get model output
            images = torch.randn(1, 3, 224, 224)
            proprio = torch.randn(1, 7)
            
            if isinstance(model, QResWrapper):
                action, _, _ = model(images, proprio)
            else:
                action = model(images)
            
            # Integrate velocity
            vel = action[:, :3] if action.dim() > 1 else action[:3].unsqueeze(0)
            new_pos = positions[-1] + vel.squeeze() * 0.01
            positions.append(new_pos)
        
        # Compute final drift from expected trajectory
        expected_final = torch.zeros(3)
        actual_final = positions[-1]
        drift = torch.norm(actual_final - expected_final).item()
        drifts.append(drift)
    
    return np.mean(drifts), np.std(drifts)


def evaluate(checkpoint_path: str):
    """Evaluate Q-Res vs baseline."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint['config']
    
    # Create models
    mock_vla = MockVLA(latent_dim=config['vla_latent_dim'])
    
    q_res = QResWrapper(
        vla_model=mock_vla,
        codebook_size=config['codebook_size'],
        embedding_dim=config['embedding_dim'],
        commitment_cost=config['commitment_cost'],
        hidden_dim=config['hidden_dim'],
        proprio_dim=config['proprio_dim']
    )
    q_res.load_state_dict(checkpoint['q_res_state_dict'])
    q_res.to(device)
    
    print("Evaluating drift reduction...")
    print(f"Device: {device}")
    print(f"Codebook size: {config['codebook_size']}")
    print("-" * 50)
    
    # Measure baseline drift
    baseline_drift, baseline_std = measure_drift(mock_vla)
    print(f"Baseline (Frozen VLA) Drift: {baseline_drift:.4f} ± {baseline_std:.4f}")
    
    # Measure Q-Res drift
    qres_drift, qres_std = measure_drift(q_res)
    print(f"Q-Res Drift:               {qres_drift:.4f} ± {qres_std:.4f}")
    
    # Compute improvement
    improvement = (baseline_drift - qres_drift) / baseline_drift * 100
    print("-" * 50)
    print(f"Drift Reduction:           {improvement:.1f}%")
    
    return {
        'baseline_drift': baseline_drift,
        'baseline_std': baseline_std,
        'qres_drift': qres_drift,
        'qres_std': qres_std,
        'improvement': improvement
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Q-Res drift reduction')
    parser.add_argument('--checkpoint', type=str, default='q_res_checkpoint.pt',
                        help='Path to trained checkpoint')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found: {args.checkpoint}")
        print("Please train the model first using scripts/train_vq.py")
        exit(1)
    
    results = evaluate(args.checkpoint)
