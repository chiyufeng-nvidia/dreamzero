"""Shared constants + sys.path bootstrap for the unified NVFP4 KV-refill effort.

Shared helpers for the portable DreamZero profiling study.
Architecture constants are for the DreamZero-DROID 14B checkpoint
(ar_14B_droid: Wan2.1-I2V-14B backbone, 352x640 canvas, 2 latent frames/chunk).

Import this FIRST in every script — it puts the DreamZero repo on sys.path.
Set ``DREAMZERO_ROOT`` to override the repository location.
"""
import os
import sys

_HERE = os.path.dirname(os.path.realpath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_HERE))

# DreamZero repo: portable environment override first, then this checkout.
DZ_ROOT = os.environ.get("DREAMZERO_ROOT", _REPO_ROOT)
for _p in (_HERE, DZ_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ── DiT architecture (ar_14B_droid) ────────────────────────────────────────────
FRAME_SEQLEN = 880          # tokens per latent frame: 44x80 latent, (1,2,2) patchify -> 22x40
NUM_LAYERS = 40
NUM_HEADS = 40
HEAD_DIM = 128
IN_CHANNELS = 16            # latent channels
Y_CHANNELS = 20             # conditioning channels (4 mask + 16 first-frame latent)
CONTEXT_LEN = 512           # umT5 text tokens
CONTEXT_DIM = 4096
CLIP_TOKENS = 257           # CLIP ViT-H/14 tokens
CLIP_DIM = 1280
H_LATENT = 44
W_LATENT = 80
REFILL_2FRAME_SEQ_LEN = 2 * FRAME_SEQLEN   # 1760 new video tokens per steady chunk

# ── Action register (DROID checkpoint: config.json values, NOT the yaml defaults) ─
ACTION_HORIZON = 24         # actions per chunk (num_action_per_block)
ACTION_DIM = 32
STATE_DIM = 64
NUM_STATE_PER_BLOCK = 1
REG_LEN = ACTION_HORIZON + NUM_STATE_PER_BLOCK   # 25 register tokens per chunk
DIM = 5120                  # DiT hidden dim
FREQ_DIM = 256              # timestep sinusoid dim (time_embedding input)

# ── KV-cache landmarks ────────────────────────────────────────────────────────
# Steady loop: seed refill leaves 880 tokens; each chunk appends 1760; window
# truncates at max_attention_size = local_attn_size * 880 = 9 * 880 = 7920
# (max_chunk_size=4, num_frame_per_block=2 -> local_attn_size = 4*2+1 = 9).
KV_AFTER_1FRAME = 880
KV_OPT_2FRAME = 2640        # 880 + 1760 (typical steady refill prefix)
KV_MAX_2FRAME = 6160        # 880 + 3*1760 (refill prefix ceiling before window reset)
MAX_ATTENTION_SIZE = 9 * FRAME_SEQLEN     # 7920
KV_ENGINE_MAX = 8800        # production denoise engine dynamic-axis ceiling (10 frames)

# ── Default checkpoint location ───────────────────────────────────────────────
# Inputs are local, generated/fetched artifacts.  Site-specific locations must
# be supplied explicitly and never become scientific defaults.
DEFAULT_CKPT = os.environ.get(
    "DREAMZERO_CHECKPOINT",
    os.path.join(_REPO_ROOT, "artifacts", "inputs", "checkpoint"),
)
