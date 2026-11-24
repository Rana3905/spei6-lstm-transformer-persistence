from __future__ import annotations
import math
import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from .paths import ensure_project_on_path
ensure_project_on_path()
from model_lstm_attention import LSTMAttention as FrozenLSTMAttention
N_CLASSES = 4
PROJ, HIDDEN, DROPOUT = 24, 64, 0.4
TF_D, TF_HEADS, TF_FF, TF_DROPOUT = 32, 4, 128, 0.1

class ControlledHead(nn.Module):
    def __init__(self, d: int, n_classes: int = N_CLASSES, dropout: float = DROPOUT):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d, 32)
        self.fc2 = nn.Linear(32, n_classes)
    def forward(self, z):
        return self.fc2(torch.relu(self.fc1(self.drop(z))))

def _h0_projection(input_size: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_size, PROJ), nn.LayerNorm(PROJ), nn.ReLU(), nn.Dropout(DROPOUT * 0.5))

class LSTMLast(nn.Module):
    def __init__(self, input_size: int = 1):
        super().__init__()
        self.proj = _h0_projection(input_size)
        self.lstm = nn.LSTM(PROJ, HIDDEN, 1, batch_first=True)
        self.head = ControlledHead(HIDDEN)
    def forward(self, x, return_attn: bool = False):
        out, _ = self.lstm(self.proj(x))
        logits = self.head(out[:, -1])
        return (logits, None) if return_attn else logits

class LSTMAttnControlled(nn.Module):
    def __init__(self, input_size: int = 1):
        super().__init__()
        self.proj = _h0_projection(input_size)
        self.lstm = nn.LSTM(PROJ, HIDDEN, 1, batch_first=True)
        self.attn_w = nn.Linear(HIDDEN, HIDDEN)
        self.attn_v = nn.Linear(HIDDEN, 1, bias=False)
        self.head = ControlledHead(HIDDEN)
    def forward(self, x, return_attn: bool = False):
        out, _ = self.lstm(self.proj(x))
        weights = torch.softmax(self.attn_v(torch.tanh(self.attn_w(out))).squeeze(-1), dim=1)
        logits = self.head((out * weights.unsqueeze(-1)).sum(dim=1))
        return (logits, weights) if return_attn else logits

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d: int, max_len: int = 64):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)
    def forward(self, x):
        return x + self.pe[: x.size(1)].unsqueeze(0)

class TransformerClassifier(nn.Module):
    def __init__(self, n_layers: int, input_size: int = 1):
        super().__init__()
        self.n_layers = n_layers
        self.embed = nn.Linear(input_size, TF_D)
        self.pos = SinusoidalPositionalEncoding(TF_D)
        layer = nn.TransformerEncoderLayer(TF_D, TF_HEADS, TF_FF, dropout=TF_DROPOUT, activation="relu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(TF_D), enable_nested_tensor=False)
        self.head = ControlledHead(TF_D)
    def forward(self, x, return_attn: bool = False):
        with sdpa_kernel(SDPBackend.MATH):
            z = self.encoder(self.pos(self.embed(x)))
        logits = self.head(z.mean(dim=1))
        return (logits, None) if return_attn else logits

class H0LSTMAttention(nn.Module):
    def __init__(self, input_size: int = 1):
        super().__init__()
        self.model = FrozenLSTMAttention(input_size=input_size, n_classes=N_CLASSES)
    def forward(self, x, return_attn: bool = False):
        soil = torch.zeros(x.size(0), self.model.soil_size, device=x.device, dtype=x.dtype)
        return self.model(x, soil, return_attn=return_attn)
MODEL_REGISTRY = {
    "h0_lstm_attention": (H0LSTMAttention, "historical reproduction (frozen H0 model, zero soil input)"),
    "lstm_last": (LSTMLast, "controlled: LSTM, final hidden state"),
    "lstm_attn": (LSTMAttnControlled, "controlled: LSTM + additive temporal attention pooling"),
    "tf1": (lambda: TransformerClassifier(1), "controlled: Transformer encoder, 1 layer"),
    "tf2": (lambda: TransformerClassifier(2), "controlled: Transformer encoder, 2 layers"),
    "tf3": (lambda: TransformerClassifier(3), "optional: Transformer encoder, 3 layers"),
}
CONTROLLED_MODELS = ("lstm_last", "lstm_attn", "tf1", "tf2")

def build_model(name: str) -> nn.Module:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model {name}; choose from {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name][0]()

def parameter_report(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    dead = 0
    if isinstance(model, H0LSTMAttention):
        dead = model.model.soil_proj[0].weight.numel()
    return {"total": int(total), "trainable": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
            "zero_gradient_by_construction": int(dead), "effective": int(total - dead)}
