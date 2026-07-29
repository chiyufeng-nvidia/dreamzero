"""NVFP4 encode/decode: bit-level FP4(E2M1) codes + FP8(E4M3) block scales.

Implements the NVFP4 recipe used by ModelOpt/TRT for this project's engines
(num_bits=(2,1), block_sizes={-1:16, scale_bits=(4,3)}):

  tensor_scale  = tensor_amax / (6 * 448)              fp32, ONE per tensor
                  (6 = E2M1 max magnitude, 448 = E4M3 max)
                  activations: tensor_amax = CALIBRATED amax (static, from the
                  quantizer observers — deployment parity); weights: from data.
  block_scale   = round_to_E4M3(block_amax / 6 / tensor_scale)   one per 16 elems
                  (stored in E4M3 units; exactly representable in fp16)
  code          = nearest-E2M1( x / (block_scale * tensor_scale) )
  dequant       = value(code) * block_scale * tensor_scale

FP4 E2M1 bit layout (uint8 low nibble, hardware convention [s][e1 e0][m]):
  0x0:+0.0 0x1:+0.5 0x2:+1.0 0x3:+1.5 0x4:+2.0 0x5:+3.0 0x6:+4.0 0x7:+6.0
  0x8..0xF: same magnitudes, negative sign.
Packing: two codes per byte, EVEN element in the LOW nibble, odd in the HIGH
nibble, along the flattened last-dim-blocked order.

Self-test: `selftest_vs_modelopt(quantizer, x)` compares decode(encode(x))
against a live modelopt TensorQuantizer — differences should be confined to
ties on the non-uniform E2M1 grid (report includes mismatch fraction).
"""
import torch

E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
# midpoints between adjacent grid magnitudes (nearest-neighbour decision bounds)
E2M1_MIDS = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
FP4_MAX = 6.0
E4M3_MAX = 448.0
BLOCK = 16


def round_e4m3(t: torch.Tensor) -> torch.Tensor:
    """Round-to-nearest E4M3 via the native torch dtype."""
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError("cannot encode a nonfinite E4M3 block scale")
    # Casting an out-of-range value to float8_e4m3fn can produce NaN.  Clamp
    # in fp32 *before* the cast so saturation remains finite and explicit.
    return t.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)


@torch.no_grad()
def encode(x: torch.Tensor, tensor_amax=None, block: int = BLOCK):
    """Returns dict: codes_packed uint8 [N/2], bscales_e4m3 fp16 [N/block],
    tensor_scale fp32 scalar, shape, plus dequant fp32 view for verification."""
    shape = tuple(x.shape)
    xf = x.detach().float().reshape(-1)
    n = xf.numel()
    if block <= 0:
        raise ValueError(f"block must be positive, got {block}")
    if n == 0 or n % block != 0:
        raise ValueError(
            f"numel {n} must be nonzero and divisible by block {block} (shape {shape})"
        )
    if n % 2 != 0:
        raise ValueError(f"numel {n} must be even for nibble packing (shape {shape})")
    if not bool(torch.isfinite(xf).all().item()):
        raise ValueError(f"input contains nonfinite values (shape {shape})")
    xb = xf.view(-1, block)

    if tensor_amax is None:
        tensor_amax = xf.abs().max()
    tensor_amax = torch.as_tensor(tensor_amax, dtype=torch.float32, device=xf.device).reshape(())
    if not bool(torch.isfinite(tensor_amax).item()) or float(tensor_amax.item()) < 0.0:
        raise ValueError(f"tensor_amax must be finite and nonnegative, got {tensor_amax.item()}")
    tscale = (tensor_amax / (FP4_MAX * E4M3_MAX)).clamp_min(1e-30)

    bamax = xb.abs().amax(dim=-1)
    bscale = round_e4m3(((bamax / FP4_MAX) / tscale).clamp(0, E4M3_MAX))  # E4M3 units
    eff = (bscale * tscale).unsqueeze(-1)                                # fp32 per block

    xs = torch.where(eff > 0, xb / eff, torch.zeros_like(xb))
    mids = E2M1_MIDS.to(xs.device)
    mag_idx = torch.bucketize(xs.abs().clamp(max=FP4_MAX), mids).to(torch.uint8)  # 0..7
    sign = (xs < 0).to(torch.uint8)
    codes = (sign * 8 + mag_idx).reshape(-1)                             # uint8 0..15

    packed = (codes[0::2] | (codes[1::2] << 4)).contiguous()

    values = E2M1_VALUES.to(xs.device)[mag_idx.long()]
    deq = (torch.where(sign.bool(), -values, values) * eff).reshape(-1)

    return {
        "codes_packed": packed.cpu().numpy(),
        "bscales_e4m3": bscale.to(torch.float16).cpu().numpy(),
        "tensor_scale": float(tscale.item()),
        "tensor_amax": float(tensor_amax.item()),
        "shape": shape,
        "block": block,
        "_dequant": deq.view(shape),   # torch fp32, NOT saved — verification only
    }


@torch.no_grad()
def decode(codes_packed, bscales_e4m3, tensor_scale, shape, block: int = BLOCK,
           device="cpu") -> torch.Tensor:
    packed = torch.as_tensor(codes_packed, device=device)
    codes = torch.empty(packed.numel() * 2, dtype=torch.uint8, device=device)
    codes[0::2] = packed & 0xF
    codes[1::2] = packed >> 4
    mag_idx = (codes & 0x7).long()
    sign = (codes & 0x8).bool()
    values = E2M1_VALUES.to(device)[mag_idx]
    values = torch.where(sign, -values, values)
    bscale = torch.as_tensor(bscales_e4m3, device=device).float()
    eff = (bscale * float(tensor_scale)).repeat_interleave(block)
    return (values * eff).reshape(shape)


@torch.no_grad()
def selftest_vs_modelopt(quantizer, x: torch.Tensor) -> dict:
    """Compare this codec against a live modelopt TensorQuantizer on tensor x."""
    ref = quantizer(x).detach().float()
    amax = getattr(quantizer, "amax", None)
    amax = None if amax is None else amax.detach().float().max()
    enc = encode(x, tensor_amax=amax)
    ours = enc["_dequant"].to(ref.device)
    diff = (ours - ref).abs()
    denom = ref.abs().max().clamp_min(1e-12)
    return {
        "rel_max_err": float((diff.max() / denom).item()),
        "rel_rmse": float((diff.pow(2).mean().sqrt()
                           / ref.pow(2).mean().sqrt().clamp_min(1e-12)).item()),
        "mismatch_frac": float((diff > 1e-8).float().mean().item()),
        "used_calibrated_amax": amax is not None,
    }
