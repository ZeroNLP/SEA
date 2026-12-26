"""Map LLaVA features to Qwen3-VL with an affine map and a residual network."""
from pathlib import Path
import torch
from torch import nn

class EmbeddingBridge(nn.Module):
    def __init__(self, base, adapter=None, magnitude_reference=None, device='cuda'):
        super().__init__()
        self.device = torch.device(device)
        self.ps = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 4096)).to(device, torch.bfloat16)
        self.ps.load_state_dict(base['source_projector_state'])
        self.ps.eval().requires_grad_(False)
        for key in ('x_mean', 'x_scale', 'weight', 'bias'):
            self.register_buffer(key, base[key].to(device))
        reference = magnitude_reference if magnitude_reference is not None else base.get('per_head_p95_RMS')
        if reference is None:
            raise ValueError('Supply --magnitude_reference when using the base bridge checkpoint.')
        self.register_buffer('native_p95', torch.as_tensor(reference, dtype=torch.float32, device=device).reshape(1, 1, 4, 1))
        if adapter is None:
            torch.manual_seed(20261206)
        self.adapter = nn.Sequential(nn.LayerNorm(8192), nn.Linear(8192, 256), nn.GELU(), nn.Linear(256, 16384)).to(device)
        if adapter is None:
            nn.init.zeros_(self.adapter[-1].weight); nn.init.zeros_(self.adapter[-1].bias)
        else:
            self.adapter.load_state_dict(adapter['adapter_state'])

    def forward(self, source):
        if source.ndim == 2:
            source = source.unsqueeze(0)
        if source.shape[1:] != (576, 1024):
            raise ValueError('The embedding bridge expects LLaVA penultimate features [B,576,1024].')
        with torch.autocast(self.device.type, enabled=False):
            x = self.ps(source.to(self.device, torch.bfloat16)).float()
            z = (x - self.x_mean) / self.x_scale
            context = z.mean(1, keepdim=True).expand_as(z)
            raw = self.adapter(torch.cat([z, context], -1)).reshape(len(source), 576, 4, 4096)
            raw_rms = raw.square().mean((1, 3), keepdim=True).clamp_min(1e-12).sqrt()
            residual = raw * (self.native_p95 / raw_rms).clamp(max=1.)
            base = (z @ self.weight + self.bias).reshape_as(residual)
            output = base + residual
            rms = output.square().mean((1, 3), keepdim=True).clamp_min(1e-12).sqrt()
            output = output * (2 * self.native_p95 / rms).clamp(max=1.)
            self.raw_energy = (raw_rms / self.native_p95).square().mean()
            return output.to(torch.bfloat16)

    @classmethod
    def load(cls, folder, device='cuda', magnitude_reference=None):
        folder = Path(folder)
        base = torch.load(folder / 'base_bridge.pt', map_location='cpu', weights_only=True)
        adapter = torch.load(folder / 'semantic_adapter.pt', map_location='cpu', weights_only=True)
        if base['final_training_images'] != 1000 or adapter['training_images'] != 1000:
            raise ValueError('The released embedding bridge uses all 1000 SPA-VL reference rows.')
        return cls(base, adapter, magnitude_reference, device).eval().requires_grad_(False)

def feature_loss(prediction, target):
    """Compute variance-normalized MSE on real images, weighted by head."""
    prediction, target = prediction.float(), target.float()
    mse = (prediction - target).square().mean((1, 3))
    variance = target.var((1, 3), unbiased=False).clamp_min(.01)
    weights = prediction.new_tensor([1., .25, .25, .25])
    return (((mse / variance) * weights).sum(-1) / weights.sum()).mean()
