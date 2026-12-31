"""Self-contained Mini-BS-RoFormer 4-stem music separator (MIT, safetensors only)."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Mini-BS-RoFormer-18M (HiDolen, MUSDB18-HQ) outputs stems in this order:
# 0: bass, 1: drums, 2: other, 3: vocals
ROFORMER_STEMS = ("bass", "drums", "other", "voice")
SAMPLE_RATE = 44100


def _build_model(cfg: dict):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange

    c = SimpleNamespace(**cfg)

    def rotate_half(x):
        half = x.shape[-1] // 2
        return torch.cat((-x[..., half:], x[..., :half]), dim=-1)

    def apply_rotary_pos_emb(q, k, cos, sin):
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

    class RotaryEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            head_dim = c.hidden_size // c.num_attention_heads
            inv_freq = 1.0 / (c.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
            self.register_buffer("inv_freq", inv_freq)

        def forward(self, x, position_ids):
            inv = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
            pos = position_ids[:, None, :].float()
            freqs = (inv @ pos).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)

    class BSRoformerMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
            self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=False)
            self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

        def forward(self, x):
            return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))

    class BSRoformerAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = c.hidden_size // c.num_attention_heads
            self.scaling = self.head_dim ** -0.5
            self.num_key_value_groups = c.num_attention_heads // c.num_key_value_heads
            self.q_proj = nn.Linear(c.hidden_size, c.num_attention_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(c.hidden_size, c.num_key_value_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(c.hidden_size, c.num_key_value_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(c.num_attention_heads * self.head_dim, c.hidden_size, bias=False)

        def forward(self, hidden_states, position_embeddings):
            input_shape = hidden_states.size()[:-1]
            hidden_shape = (*input_shape, -1, self.head_dim)
            q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            if self.num_key_value_groups > 1:
                k = k.repeat_interleave(self.num_key_value_groups, dim=1)
                v = v.repeat_interleave(self.num_key_value_groups, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, scale=self.scaling)
            attn = attn.transpose(1, 2).reshape(*input_shape, -1).contiguous()
            return self.o_proj(attn)

    class BSRoformerLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = BSRoformerAttention()
            self.mlp = BSRoformerMLP()
            self.input_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            self.post_attention_layernorm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

        def forward(self, hidden_states, position_embeddings):
            hidden_states = hidden_states + self.self_attn(self.input_layernorm(hidden_states), position_embeddings)
            hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
            return hidden_states

    class BSRoformerAxialTransformer(nn.Module):
        def __init__(self, depth: int, is_time: bool):
            super().__init__()
            self.layers = nn.ModuleList([BSRoformerLayer() for _ in range(depth)])
            self.is_time = is_time

        def forward(self, hidden_states, position_embeddings):
            if self.is_time:
                hidden_states = rearrange(hidden_states, "b t f d -> b f t d")
            b = hidden_states.shape[0]
            hidden_states = rearrange(hidden_states, "b n m d -> (b n) m d")
            for layer in self.layers:
                hidden_states = layer(hidden_states, position_embeddings)
            hidden_states = rearrange(hidden_states, "(b n) m d -> b n m d", b=b)
            if self.is_time:
                hidden_states = rearrange(hidden_states, "b f t d -> b t f d")
            return hidden_states

    class BandSplit(nn.Module):
        def __init__(self):
            super().__init__()
            self.dim_inputs = tuple(2 * f * c.num_input_channel for f in c.freqs_per_bands)
            self.to_features = nn.ModuleList([
                nn.Sequential(nn.RMSNorm(d, eps=c.rms_norm_eps), nn.Linear(d, c.hidden_size))
                for d in self.dim_inputs
            ])

        def forward(self, x):
            parts = x.split(self.dim_inputs, dim=-1)
            return torch.stack([fn(p) for p, fn in zip(parts, self.to_features)], dim=-2)

    class MaskEstimator(nn.Module):
        def __init__(self):
            super().__init__()
            dim_inputs = tuple(2 * f * c.num_input_channel for f in c.freqs_per_bands)
            self.to_freq_mlps = nn.ModuleList([nn.Linear(c.hidden_size, d) for d in dim_inputs])

        def forward(self, x):
            return torch.cat([fn(p) for p, fn in zip(x.unbind(dim=-2), self.to_freq_mlps)], dim=-1)

    class BSRoformerModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.band_split = BandSplit()
            self.layers = nn.ModuleList([
                nn.ModuleList([
                    BSRoformerAxialTransformer(c.time_transformer_depth, True),
                    BSRoformerAxialTransformer(c.freq_transformer_depth, False),
                ])
                for _ in range(c.depth)
            ])
            self.rotary_emb = RotaryEmbedding()
            self.final_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
            rn = c.register_token_num
            self.register_tokens = nn.Parameter(torch.zeros(rn, rn, c.hidden_size))

        def forward(self, x):
            h = self.band_split(x)
            _, t, n, _ = h.shape
            pos_t = self.rotary_emb(h, torch.arange(t, device=h.device).unsqueeze(0))
            pos_f = self.rotary_emb(h, torch.arange(n, device=h.device).unsqueeze(0))
            rn = c.register_token_num
            h = F.pad(h, (0, 0, 0, rn, 0, rn))
            h[:, t:, n:, :] = self.register_tokens

            def pad_rope(cos, sin):
                return F.pad(cos, (0, 0, 0, rn), value=1.0), F.pad(sin, (0, 0, 0, rn), value=0.0)

            pos_t = pad_rope(*pos_t)
            pos_f = pad_rope(*pos_f)
            for time_tf, freq_tf in self.layers:
                h = time_tf(h, pos_t)
                h = freq_tf(h, pos_f)
            return self.final_norm(h[:, :t, :n, :])

    class BSRoformerForMaskedEstimation(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = BSRoformerModel()
            self.mask_estimators = nn.ModuleList([MaskEstimator() for _ in range(c.num_stems)])
            self.stft_kwargs = dict(
                n_fft=c.stft_n_fft,
                hop_length=c.stft_hop_length,
                win_length=c.stft_win_length,
                normalized=False,
            )
            self.register_buffer("stft_window", torch.hann_window(c.stft_win_length), persistent=False)
            self.wave_channels = c.num_input_channel
            self.num_stems = c.num_stems

        def forward(self, raw_audio):
            b, ch, _ = raw_audio.shape
            packed = rearrange(raw_audio, "b c t -> (b c) t")
            stft_c = torch.stft(packed, **self.stft_kwargs, window=self.stft_window, return_complex=True)
            stft_r = torch.view_as_real(stft_c)
            stft_r = rearrange(stft_r, "(b c) f t T -> b c f t T", c=ch)
            merged = rearrange(stft_r, "b c f t T -> b t (f c T)")
            hidden = self.model(merged)
            mask = torch.stack([fn(hidden) for fn in self.mask_estimators], dim=1)
            mask = rearrange(mask, "b n t (f c T) -> b n c f t T", T=2, c=ch).to(dtype=torch.float32)
            stft_exp = torch.view_as_complex(rearrange(stft_r, "b c f t T -> b 1 c f t T"))
            masked = stft_exp * torch.view_as_complex(mask)
            masked = rearrange(masked, "b n c f t -> (b n c) f t")
            recon = torch.istft(
                masked,
                **self.stft_kwargs,
                window=self.stft_window,
                return_complex=False,
                length=raw_audio.shape[-1],
            )
            return rearrange(recon, "(b n c) t -> b n c t", c=self.wave_channels, n=self.num_stems)

    return BSRoformerForMaskedEstimation()


def load_model(weights_path: Path, config_path: Path):
    """Load Mini-BS-RoFormer strictly from safetensors (no pickle, no remote code)."""
    from safetensors.torch import load_file

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    model = _build_model(cfg)
    state = load_file(str(weights_path), device="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(f"Mini-BS-RoFormer weight mismatch: missing={missing}, unexpected={unexpected}")
    model.eval()
    return model


def separate_music(
    model,
    mix: np.ndarray,
    rate: int,
    *,
    chunk_size: int = SAMPLE_RATE * 6,
    overlap_size: int = SAMPLE_RATE * 3,
) -> dict[str, np.ndarray]:
    """Separate mix [frames, ch] into {drums, bass, other, voice} at source rate/shape."""
    import torch
    import torch.nn.functional as F
    from scipy.signal import resample_poly

    orig_len, orig_ch = mix.shape
    if rate != SAMPLE_RATE:
        g = math.gcd(SAMPLE_RATE, rate)
        x = resample_poly(mix.astype(np.float32), SAMPLE_RATE // g, rate // g, axis=0).T
    else:
        x = mix.astype(np.float32).T
    if x.shape[0] == 1:
        x = np.repeat(x, 2, axis=0)

    wave = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    wave_length = wave.shape[-1]

    with torch.inference_mode():
        if wave_length <= chunk_size:
            pad = max(0, 2048 - wave_length)
            inp = F.pad(wave, (0, pad)).unsqueeze(0)
            out = model(inp)[0, :, :, :wave_length]
        else:
            fade_size = chunk_size // 10
            window = torch.ones(chunk_size, dtype=torch.float32)
            # Above zero at both ends, so the first and last sample keep their level.
            window[:fade_size] = torch.arange(1, fade_size + 1) / fade_size
            window[-fade_size:] = window[:fade_size].flip(0)

            num_chunks = math.ceil((wave_length - chunk_size) / overlap_size) + 1
            req_len = (num_chunks - 1) * overlap_size + chunk_size
            padded = F.pad(wave, (0, req_len - wave_length))
            out_buf = torch.zeros((len(ROFORMER_STEMS), 2, req_len), dtype=torch.float32)
            wt_buf = torch.zeros(req_len, dtype=torch.float32)
            for start in range(0, num_chunks * overlap_size, overlap_size):
                part = slice(start, start + chunk_size)
                out_buf[:, :, part] += model(padded[None, :, part])[0] * window
                wt_buf[part] += window
            out = (out_buf / wt_buf)[:, :, :wave_length]

    out_np = out.cpu().numpy()  # [4, 2, L]
    if not out_np.any() and np.any(x):
        raise ValueError("Mini-BS-RoFormer returned only silence for a non-silent mix")
    if orig_ch == 1:
        out_np = out_np.mean(axis=1, keepdims=True)

    by_name = {}
    for idx, name in enumerate(ROFORMER_STEMS):
        y = out_np[idx].T  # [L, ch]
        if rate != SAMPLE_RATE:
            g = math.gcd(SAMPLE_RATE, rate)
            y = resample_poly(y, rate // g, SAMPLE_RATE // g, axis=0)
        if len(y) < orig_len:
            y = np.pad(y, ((0, orig_len - len(y)), (0, 0)))
        by_name[name] = y[:orig_len].astype(np.float64)

    return {k: by_name[k] for k in ("drums", "bass", "other", "voice")}
