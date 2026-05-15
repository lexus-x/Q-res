"""Core Q-Res implementation: Vector Quantization and Residual Steering."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """Vector Quantization layer with straight-through estimator.
    
    Implements VQ-VAE style quantization for action residual correction.
    """
    
    def __init__(self, num_embeddings: int, embedding_dim: int, commitment_cost: float = 0.25):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        
        # Learnable codebook
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
    
    def forward(self, z: torch.Tensor):
        """
        Args:
            z: Input tensor of shape (batch, dim)
        
        Returns:
            quantized: Quantized tensor (same shape as z)
            loss: VQ loss (codebook + commitment)
            info: Dictionary with perplexity and cluster usage
        """
        # Flatten input if needed
        input_shape = z.shape
        z_flat = z.view(-1, self.embedding_dim)
        
        # Compute distances to codebook entries
        distances = (
            torch.sum(z_flat**2, dim=1, keepdim=True) 
            - 2 * torch.matmul(z_flat, self.embedding.weight.t())
            + torch.sum(self.embedding.weight**2, dim=1)
        )
        
        # Get nearest neighbors
        encoding_indices = torch.argmin(distances, dim=1).unsqueeze(1)
        encodings = torch.zeros(encoding_indices.shape[0], self.num_embeddings, device=z.device)
        encodings.scatter_(1, encoding_indices, 1)
        
        # Quantize
        quantized = torch.matmul(encodings, self.embedding.weight)
        quantized = quantized.view(input_shape)
        
        # Compute losses
        codebook_loss = F.mse_loss(quantized.detach(), z)
        commitment_loss = F.mse_loss(quantized, z.detach())
        loss = codebook_loss + self.commitment_cost * commitment_loss
        
        # Straight-through estimator
        quantized = z + (quantized - z).detach()
        
        # Compute perplexity
        avg_probs = torch.mean(encodings, dim=0)
        perplexity = torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))
        
        # Compute cluster usage
        cluster_usage = torch.sum(torch.any(encodings > 0, dim=0)).item() / self.num_embeddings
        
        return quantized, loss, {"perplexity": perplexity.item(), "cluster_usage": cluster_usage}


class QResWrapper(nn.Module):
    """Quantized Residual Steering wrapper for frozen VLA models.
    
    Injects discrete latent corrections into frozen VLA forward passes
    to mitigate long-horizon action drift.
    """
    
    def __init__(
        self,
        vla_model: nn.Module,
        codebook_size: int = 512,
        embedding_dim: int = 64,
        commitment_cost: float = 0.25,
        hidden_dim: int = 128,
        proprio_dim: int = 7,
        lambda_scale: float = 1.0
    ):
        super().__init__()
        self.vla_model = vla_model
        self.lambda_scale = lambda_scale
        
        # Freeze base model
        for param in self.vla_model.parameters():
            param.requires_grad = False
        
        # Residual prediction MLP
        self.residual_mlp = nn.Sequential(
            nn.Linear(embedding_dim + proprio_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim)
        )
        
        # Vector quantizer
        self.quantizer = VectorQuantizer(codebook_size, embedding_dim, commitment_cost)
        
        # Scaling parameter
        self.lambda_param = nn.Parameter(torch.tensor(lambda_scale))
    
    def forward(self, images: torch.Tensor, proprio: torch.Tensor, language=None):
        """
        Args:
            images: Visual input (B, C, H, W)
            proprio: Proprioceptive state (B, proprio_dim)
            language: Optional language tokens
        
        Returns:
            action: Corrected action output
            vq_loss: Vector quantization loss (for training)
            vq_info: VQ statistics dictionary
        """
        # Get frozen VLA latents (implementation depends on specific VLA)
        # This is a placeholder - actual implementation uses hooks
        with torch.no_grad():
            if hasattr(self.vla_model, 'get_latents'):
                latents = self.vla_model.get_latents(images, language)
            else:
                # Fallback: assume standard transformer output
                latents = self.vla_model(images) if language is None else self.vla_model(images, language)
                if isinstance(latents, tuple):
                    latents = latents[0]
        
        # Ensure latents have correct dimension
        if latents.dim() > 2:
            latents = latents.mean(dim=1)  # Global average pooling
        
        # Project to embedding dim if needed
        if latents.shape[-1] != self.residual_mlp[0].in_features - proprio.shape[-1]:
            # Simple projection (in practice, use learned projector)
            latents = F.adaptive_avg_pool1d(latents.transpose(1, 2), 
                                           self.residual_mlp[0].in_features - proprio.shape[-1]).transpose(1, 2)
        
        # Concatenate latent and proprioception
        combined = torch.cat([latents, proprio], dim=-1)
        
        # Predict residual
        residual_hat = self.residual_mlp(combined)
        
        # Quantize residual
        residual_quant, vq_loss, vq_info = self.quantizer(residual_hat)
        
        # Apply scaled correction
        latents_corrected = latents + self.lambda_param * residual_quant
        
        # Get action from frozen head
        with torch.no_grad():
            if hasattr(self.vla_model, 'decode_action'):
                action = self.vla_model.decode_action(latents_corrected, language)
            else:
                # Fallback: simple linear head (should be replaced with actual VLA head)
                action = latents_corrected.mean(dim=1) if latents_corrected.dim() > 2 else latents_corrected
        
        return action, vq_loss, vq_info
