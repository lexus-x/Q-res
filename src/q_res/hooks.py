"""Forward hook utilities for injecting Q-Res into frozen VLA models."""

import torch
import torch.nn as nn
from typing import Callable, Optional


class QResHook:
    """Forward hook manager for Q-Res injection.
    
    Enables non-invasive injection of quantized residual corrections
    into frozen transformer-based VLA models.
    """
    
    def __init__(self, module: nn.Module, layer_name: str):
        self.module = module
        self.layer_name = layer_name
        self.handle = None
        self.stored_output = None
    
    def register_hook(self, hook_fn: Callable):
        """Register forward hook on specified layer."""
        target_layer = self._get_layer(self.layer_name)
        if target_layer is None:
            raise ValueError(f"Layer {self.layer_name} not found in model")
        
        self.handle = target_layer.register_forward_hook(hook_fn)
        return self.handle
    
    def _get_layer(self, layer_name: str) -> Optional[nn.Module]:
        """Get layer by dotted path name."""
        layers = layer_name.split('.')
        module = self.module
        
        for layer in layers:
            if hasattr(module, layer):
                module = getattr(module, layer)
            else:
                return None
        
        return module
    
    def remove_hook(self):
        """Remove registered hook."""
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


def create_injection_hook(q_res_module: nn.Module, proprio_key: str = 'proprio'):
    """Create a forward hook function for Q-Res injection.
    
    Args:
        q_res_module: QResWrapper instance
        proprio_key: Key to access proprioception in model inputs
    
    Returns:
        Hook function compatible with PyTorch forward hooks
    """
    
    def hook_fn(module, inputs, outputs):
        """Forward hook that applies Q-Res correction.
        
        Args:
            module: The hooked layer
            inputs: Layer inputs (tuple)
            outputs: Layer outputs
        
        Returns:
            Corrected outputs
        """
        # Extract images and proprioception from model inputs
        # This assumes standard VLA input structure - adjust as needed
        if isinstance(inputs, tuple) and len(inputs) >= 2:
            images = inputs[0]
            proprio = inputs[1] if len(inputs) > 1 else None
        else:
            # Fallback: try to get from module state
            images = getattr(module, '_current_images', None)
            proprio = getattr(module, '_current_proprio', None)
        
        if images is None or proprio is None:
            return outputs
        
        # Apply Q-Res correction
        with torch.no_grad():
            corrected_output, _, _ = q_res_module(images, proprio)
        
        return corrected_output
    
    return hook_fn
