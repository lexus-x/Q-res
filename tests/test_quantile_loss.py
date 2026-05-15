"""
Unit tests for Q-Res quantile crossing loss.
"""

import torch
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from q_res.losses import QuantileCrossingLoss, BehaviorCloningLoss, QResCompositeLoss


def test_quantile_crossing_loss_no_crossing():
    """Test that loss is zero when quantiles are properly ordered."""
    print("Test 1: No crossing (should have zero loss)...")
    
    loss_fn = QuantileCrossingLoss()
    
    # Create properly ordered quantiles: q1 < q2 < q3 < q4 < q5
    batch_size = 2
    num_quantiles = 5
    action_dim = 7
    
    q_pred = torch.zeros(batch_size, num_quantiles, action_dim)
    for k in range(num_quantiles):
        q_pred[:, k, :] = k  # [0, 1, 2, 3, 4] - perfectly ordered
    
    loss = loss_fn(q_pred)
    assert loss.item() == 0.0, f"Expected zero loss, got {loss.item()}"
    print(f"  ✓ Loss: {loss.item():.6f} (expected: 0.0)")


def test_quantile_crossing_loss_with_crossing():
    """Test that loss is positive when quantiles cross."""
    print("\nTest 2: With crossing (should have positive loss)...")
    
    loss_fn = QuantileCrossingLoss()
    
    batch_size = 2
    num_quantiles = 5
    action_dim = 7
    
    q_pred = torch.zeros(batch_size, num_quantiles, action_dim)
    for k in range(num_quantiles):
        q_pred[:, k, :] = k
    
    # Introduce crossing: make q3 < q2
    q_pred[:, 3, :] = 1.5  # Should be > 2
    
    loss = loss_fn(q_pred)
    assert loss.item() > 0.0, f"Expected positive loss, got {loss.item()}"
    print(f"  ✓ Loss: {loss.item():.6f} (expected: > 0.0)")


def test_behavior_cloning_loss():
    """Test BC loss computation."""
    print("\nTest 3: Behavior cloning loss...")
    
    loss_fn = BehaviorCloningLoss()
    
    batch_size = 4
    action_dim = 7
    
    mu_pred = torch.randn(batch_size, action_dim)
    action_target = torch.randn(batch_size, action_dim)
    
    loss = loss_fn(mu_pred, action_target)
    assert loss.item() >= 0.0, "Loss should be non-negative"
    print(f"  ✓ Loss: {loss.item():.6f}")


def test_composite_loss():
    """Test composite loss with all components."""
    print("\nTest 4: Composite loss...")
    
    loss_fn = QResCompositeLoss(alpha=0.1, beta=0.01)
    
    batch_size = 4
    num_quantiles = 5
    action_dim = 7
    
    mu_corr = torch.randn(batch_size, action_dim)
    sigma_corr = torch.ones(batch_size, action_dim) * 0.5
    q_pred = torch.randn(batch_size, num_quantiles, action_dim)
    action_target = torch.randn(batch_size, action_dim)
    model_params = torch.randn(100)  # Mock model parameters
    
    losses = loss_fn(mu_corr, sigma_corr, q_pred, action_target, model_params)
    
    assert 'total' in losses
    assert 'bc' in losses
    assert 'crossing' in losses
    assert 'l2' in losses
    assert losses['total'].item() >= 0.0
    
    print(f"  ✓ Total Loss: {losses['total'].item():.6f}")
    print(f"  ✓ BC Loss: {losses['bc'].item():.6f}")
    print(f"  ✓ Crossing Loss: {losses['crossing'].item():.6f}")
    print(f"  ✓ L2 Loss: {losses['l2'].item():.6f}")


def test_gradient_flow():
    """Test that gradients flow through quantile loss."""
    print("\nTest 5: Gradient flow...")
    
    loss_fn = QuantileCrossingLoss()
    
    batch_size = 2
    num_quantiles = 5
    action_dim = 7
    
    q_pred = torch.randn(batch_size, num_quantiles, action_dim, requires_grad=True)
    
    loss = loss_fn(q_pred)
    loss.backward()
    
    assert q_pred.grad is not None, "Gradients should exist"
    assert q_pred.grad.shape == q_pred.shape, "Gradient shape mismatch"
    print(f"  ✓ Gradient norm: {q_pred.grad.norm().item():.6f}")


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Q-Res Unit Tests")
    print("=" * 60)
    
    try:
        test_quantile_crossing_loss_no_crossing()
        test_quantile_crossing_loss_with_crossing()
        test_behavior_cloning_loss()
        test_composite_loss()
        test_gradient_flow()
        
        print("\n" + "=" * 60)
        print("ALL TESTS PASSED ✓")
        print("=" * 60)
        return True
        
    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
