"""FSC: Frequency Selection Cell — the frequency branch of CoSFE.
[paper Eq. (4), Sec. 4.1 'Frequency Selection Cell']

The frequency-domain counterpart of SSC: instead of selecting among spatial receptive-field
branches, it selects among G learned *spectral component* transforms, per frequency bin.

    X (C,H,W)
      | rFFT2 (over H,W)              -> complex (C, H, W//2+1)
      | concat[real, imag] on channel -> 2C x H x (W//2+1)                (= "spec")
      |
      +-- main:  split 2C into G groups (2C/G each)
      |          -> G parallel 1x1 convs, each (2C/G)->2C  -> G candidates Q_k, each (2C,H,Wf)
      |
      +-- gate:  1x1 conv  spec(2C) -> G  (per freq-bin logits)
      |          -> softmax over G        -> beta (G,1,H,Wf)  (broadcast over the 2C channels)
      |
    Mul&Add: out2c = sum_k beta_k * Q_k                     -> 2C x H x Wf
      | split 2C -> (real, imag) -> complex
      | iRFFT2 (s=(H,W))                                    -> C x H x W

Notes
-----
* Selection is per-frequency-bin (a 1x1 conv on the spectrum, no pooling), unlike SSC's global
  GAP gate — different (H,Wf) frequencies pick different group transforms; the weight is shared
  across the 2C channels (the singleton dim in ``G x 1 x H x Wf``).
* The gate conv is zero-initialized -> softmax starts uniform (1/G) -> the cell begins as the
  mean of the G candidate transforms and learns its preference on top.
* FFT/convs/iFFT run in fp32 with autocast disabled (rfft2 uses norm='ortho' so magnitudes stay
  bounded ~||x||, but fp16 FFT is fragile — keep this path fp32, cast the result back).
* The G parallel 1x1 convs are implemented as ONE grouped Conv2d (2C -> 2C*G, groups=G), which is
  mathematically identical to G separate (2C/G)->2C convs but a single fused call. Each candidate
  therefore reads one input group but writes all 2C channels (it mixes real/imag globally).

``groups`` (G, the paper's G=4) is exposed for ablation; requires 2*channels divisible by G.
"""
import torch
import torch.nn as nn

__all__ = ["FSC"]


class FSC(nn.Module):
    """Frequency Selection Cell (rFFT -> G grouped spectral convs -> per-bin gated select -> iFFT)."""

    def __init__(self, channels, groups=4, fft_norm="ortho"):
        super().__init__()
        c = channels
        twoc = 2 * c
        assert twoc % groups == 0, f"2*channels ({twoc}) must be divisible by groups ({groups})"

        self.c = c
        self.g = groups
        self.fft_norm = fft_norm

        # G parallel 1x1 convs (each (2C/G)->2C), fused as one grouped conv -> (2C*G) channels.
        self.group_conv = nn.Conv2d(twoc, twoc * groups, 1, groups=groups)
        # component-selection gate: spec(2C) -> G logits per freq-bin.
        self.select = nn.Conv2d(twoc, groups, 1)
        nn.init.zeros_(self.select.weight)  # zero-init -> uniform 1/G selection at start
        nn.init.zeros_(self.select.bias)

    def forward(self, x):
        """Eq. (4): f = z + F^-1(sum_k kappa_k Q_k) — rFFT, G grouped spectral candidate
        transforms Q_k, per-bin softmax selection kappa (zero-init gate, uniform at start),
        iFFT. (The residual add `z + ...` is applied by the caller, SFCell.)"""
        B, C, H, W = x.shape
        dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            # --- rFFT2 -> complex (B,C,H,Wf) -> 2C real (real|imag) ---
            spec = torch.fft.rfft2(xf, norm=self.fft_norm)        # complex (B,C,H,Wf)
            Wf = spec.shape[-1]
            spec2c = torch.cat([spec.real, spec.imag], dim=1)     # (B,2C,H,Wf)

            # --- main path: G grouped 1x1 convs -> G candidates, each 2C ---
            cands = self.group_conv(spec2c).view(B, self.g, 2 * C, H, Wf)  # (B,G,2C,H,Wf)

            # --- component selection: per-bin gate -> softmax over G ---
            w = self.select(spec2c).softmax(dim=1).unsqueeze(2)   # (B,G,1,H,Wf)

            # --- Mul & Add: weighted sum over G -> 2C ---
            out2c = (cands * w).sum(dim=1)                        # (B,2C,H,Wf)

            # --- 2C -> complex -> iRFFT2 -> (B,C,H,W) ---
            out = torch.fft.irfft2(torch.complex(out2c[:, :C], out2c[:, C:]), s=(H, W), norm=self.fft_norm)
        return out.to(dtype)
