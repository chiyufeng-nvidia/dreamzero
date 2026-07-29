"""Unified forward v2 ("dynpos"): position-correct RoPE via engine inputs.

Root cause this fixes (closed-loop failure 2026-07-09, unified30 scene 1 = 0/5 with
cube never moving; probe showed bit-exact period-2 actions): in the v1 unified
trace, `current_start_frame = kv_cache_packed.shape[3] // 880` evaluates to a
PYTHON INT during torch tracing and bakes (=2 from the shrunk trace cache), and
`_create_freqs`' `[start_frame : start_frame+f]` slice plus
`action_state_index=(csf-1)//nfpb` bake with it. Every KV slice the unified
engine appended carried frame positions 2-3 → the cache lost temporal ordering.
(The production denoise engine has the same baked offset but survives because its
refill is EAGER — correct positions in the cache; a constant query-side offset is
tolerable. Writing baked positions INTO the cache is not.)

v2 moves every position-dependent tensor to an engine INPUT:
  x_embedded          [B, 5120, 2, 22, 40]  patch_embedding(cat(x,y)) computed in
                                            torch (also obviates the token-constant
                                            surgery — obs-liveness by construction)
  freqs               [1760, 1, D]          video RoPE table for the true csf,
                                            computed per call by _create_freqs
  freqs_action_slice  [24, D]               register RoPE rows for the true chunk
  freqs_state_slice   [1, D]                index (idx=(csf-1)//2), pre-sliced so
                                            the baked action_state_index=0 selects
                                            them whole (trace with csf=1)
plus the v1 inputs (timestep, context, kv_cache_packed [dyn dim3], clip_feature,
action, timestep_action, state). Outputs unchanged:
(video_noise_pred, action_noise_pred, new_kv_packed [40,2,B,1760,40,128]).

The register-table swap trick: _forward_blocks reads self.freqs_action /
self.freqs_state and passes them to every block; pointing those attributes at the
INPUT tensors during tracing makes the graph consume the inputs (attribute lookup
resolves to the traced input node). current_start_frame=1 is passed as a Python
int on purpose: action_state_index bakes to 0 = "use the provided rows".

SEED refill (csf=0) is NOT served by this graph — `(0-1)//2 = -1` would wrap the
register slicing, and first-frame gating differs. Seed/reset passes run on the
eager bf16 DiT (launcher seed modes: eager-resident / eager-paged).
"""
import types

import torch

from common import FRAME_SEQLEN  # bootstraps the DreamZero import path

GRID = (2, 22, 40)   # latent frames x patch rows x patch cols for 352x640 / 2-frame


def _as_real(t: torch.Tensor) -> torch.Tensor:
    """RoPE freq buffers may be complex; the no-polar TRT path consumes the real
    interleaved layout [..., 2*d/2] = view_as_real(...).flatten(-2)."""
    if t.is_complex():
        return torch.view_as_real(t).flatten(start_dim=-2)
    return t


def compute_freq_inputs(dit, current_start_frame: int, device, num_action_per_block=24,
                        num_state_per_block=1, num_frame_per_block=2):
    """Per-call position tensors for the v2 engine, from the DiT's freq tables."""
    grid = torch.tensor(GRID, dtype=torch.long)
    freqs = dit._create_freqs(grid_size=grid, start_frame=current_start_frame)
    idx = (current_start_frame - 1) // num_frame_per_block
    if idx < 0:
        raise ValueError(
            f"v2 engine cannot serve csf={current_start_frame} (seed is eager)"
        )
    fa = dit.freqs_action[idx * num_action_per_block:(idx + 1) * num_action_per_block]
    fs = dit.freqs_state[idx * num_state_per_block:(idx + 1) * num_state_per_block]
    return (_as_real(freqs).to(device=device, dtype=torch.float32).contiguous(),
            _as_real(fa).to(device=device, dtype=torch.float32).contiguous(),
            _as_real(fs).to(device=device, dtype=torch.float32).contiguous())


def _forward_inference_trt_unified_v2(
    self,
    x_embedded,           # [B, 5120, 2, 22, 40]
    timestep,             # [B, 2]
    context,              # [B, 512, 4096]
    kv_cache_packed,      # [40, 2, B, K, 40, 128], K dynamic
    clip_feature,         # [B, 257, 1280]
    action,               # [B, 24, 32]
    timestep_action,      # [B, 24]
    state,                # [B, 1, 64]
    freqs,                # [1760, 1, D] fp32
    freqs_action_slice,   # [24, D] fp32
    freqs_state_slice,    # [1, D] fp32
):
    seq_len = 2 * FRAME_SEQLEN

    kv_cache_list = []
    for block_index in range(len(self.blocks)):
        kv_cache_list.append(kv_cache_packed[block_index])

    # Point the register tables at the graph inputs for the duration of the trace;
    # with current_start_frame=1, action_state_index bakes to 0 and slices them whole.
    saved_fa, saved_fs = self.freqs_action, self.freqs_state
    self.freqs_action, self.freqs_state = freqs_action_slice, freqs_state_slice
    try:
        x_video, action_noise_pred, updated_kv_list = self._forward_blocks(
            x=x_embedded,
            seq_len=int(seq_len),
            freqs=freqs,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            embodiment_id=None,
            action=action,
            timestep_action=timestep_action,
            state=state,
            kv_cache=kv_cache_list,
            current_start_frame=1,
        )
    finally:
        self.freqs_action, self.freqs_state = saved_fa, saved_fs

    grid = torch.tensor(GRID, dtype=torch.long)
    video_noise_pred = self.unpatchify(x_video, grid)

    new_slices = [ukv[:, :, -seq_len:] for ukv in updated_kv_list]
    new_kv_packed = torch.stack(new_slices, dim=0)   # [40, 2, B, 1760, 40, 128]

    return video_noise_pred, action_noise_pred, new_kv_packed


def attach_unified_v2_forward(dit_model):
    dit_model._forward_inference_trt_unified_v2 = types.MethodType(
        _forward_inference_trt_unified_v2, dit_model
    )
    return dit_model


# ── v3: host-side time embedding ─────────────────────────────────────────────────
# The video-timestep segment (repeat_interleave -> cat -> sinusoid) folds in the
# ModelOpt export even with random trace values (2026-07-10, export 4464495:
# timestep_action live, timestep dead). Remedy of the same class as freqs/x_embedded:
# compute the WHOLE flattened timestep sinusoid host-side and feed it as an input.
# The graph starts at time_embedding(t_emb_flat) — nothing left to fold.

def make_t_emb(dit, timestep, timestep_action, num_state_per_block=1):
    """Host-side replica of _forward_blocks' timestep expand/cat/sinusoid
    (wan_video_dit_action_casual_chunk.py:1768-1784). Returns [B*1785, freq_dim] fp32."""
    from groot.vla.model.dreamzero.modules.wan2_1_submodule import sinusoidal_embedding_1d
    seq_len = 2 * FRAME_SEQLEN
    B, F = timestep.shape
    repeat = int((seq_len + F - 1) // F)
    t_tokens = timestep.repeat_interleave(repeat, dim=1)[:, :seq_len]
    stride = timestep_action.shape[1] // num_state_per_block
    t_state = timestep_action[:, ::stride]
    t_all = torch.cat([t_tokens.float(), timestep_action.float(), t_state.float()], dim=1)
    return sinusoidal_embedding_1d(dit.freq_dim, t_all.flatten()).float().contiguous()


def _forward_inference_trt_unified_v3(
    self,
    x_embedded,           # [B, 5120, 2, 22, 40]
    t_emb_flat,           # [B*1785, freq_dim] host-side sinusoid (video+action+state)
    context,              # [B, 512, 4096]
    kv_cache_packed,      # [40, 2, B, K, 40, 128], K dynamic
    clip_feature,         # [B, 257, 1280]
    action,               # [B, 24, 32]
    timestep_action,      # [B, 24] (still consumed by the action encoder's pos enc)
    state,                # [B, 1, 64]
    freqs,                # [1760, 1, D] fp32
    freqs_action_slice,   # [24, D] fp32
    freqs_state_slice,    # [1, D] fp32
):
    """_forward_blocks body (wan_video_dit_action_casual_chunk.py:1731-1824) with
    (a) pre-embedded x, (b) host-side time sinusoid, (c) freq tables as inputs,
    (d) current_start_frame fixed to 1 (action_state_index=0 -> input tables whole),
    (e) new-slice KV output."""
    seq_len = 2 * FRAME_SEQLEN
    kv_cache_list = [kv_cache_packed[i] for i in range(len(self.blocks))]

    x = x_embedded.flatten(start_dim=2).transpose(1, 2)
    B = x.shape[0]

    embodiment_id = torch.tensor([0], device=x.device).repeat(B)
    action_features = self.action_encoder(action, timestep_action, embodiment_id)
    state_features = self.state_encoder(state, embodiment_id)
    action_register = torch.cat([action_features, state_features], dim=1)
    action_length = action_features.shape[1]
    action_register_length = action_register.shape[1]
    x = torch.cat([x, action_register], dim=1)

    e = self.time_embedding(t_emb_flat.type_as(x))
    e = e.unflatten(dim=0, sizes=(B, -1))
    e0 = self.time_projection(e)
    e0 = e0.unflatten(dim=2, sizes=(6, self.dim))

    context = self.text_embedding(context)
    clip_embedding = self.img_emb(clip_feature)
    context = torch.cat([clip_embedding, context], dim=1)

    updated_kv_caches = []
    for block_index, block in enumerate(self.blocks):
        x, updated_kv_cache = block(
            x=x,
            e=e0,
            freqs=freqs,
            freqs_action=freqs_action_slice,
            freqs_state=freqs_state_slice,
            context=context,
            action_register_length=action_register_length,
            kv_cache=kv_cache_list[block_index],
            current_start_frame=1,
        )
        updated_kv_caches.append(updated_kv_cache)

    action_noise_pred = x[:, seq_len: seq_len + action_length]
    action_noise_pred = self.action_decoder(action_noise_pred, embodiment_id)

    x_video = x[:, :seq_len]
    e_video = e[:, :seq_len]
    x_video = self.head(x_video, e_video.unsqueeze(2))

    grid = torch.tensor(GRID, dtype=torch.long)
    video_noise_pred = self.unpatchify(x_video, grid)

    new_slices = [ukv[:, :, -seq_len:] for ukv in updated_kv_caches]
    new_kv_packed = torch.stack(new_slices, dim=0)

    return video_noise_pred, action_noise_pred, new_kv_packed


def attach_unified_v3_forward(dit_model):
    dit_model._forward_inference_trt_unified_v3 = types.MethodType(
        _forward_inference_trt_unified_v3, dit_model
    )
    return dit_model


# ── v5: refill-ONLY graph for the DUAL-engine arm ────────────────────────────────
# Exact eager-refill semantics (action=None: video-only attention, no registers) on
# the proven dynpos export path — for the controlled 3-way comparison the dual arm
# must not carry the unified graph's zeroed-register approximation. Same liveness
# treatment: x_embedded, t_emb (video tokens only), freqs as engine inputs.

def make_t_emb_video(dit, timestep):
    """Video-token-only timestep sinusoid: [B*1760, freq_dim] fp32 (no register part)."""
    from groot.vla.model.dreamzero.modules.wan2_1_submodule import sinusoidal_embedding_1d
    seq_len = 2 * FRAME_SEQLEN
    B, F = timestep.shape
    repeat = int((seq_len + F - 1) // F)
    t_tokens = timestep.repeat_interleave(repeat, dim=1)[:, :seq_len]
    return sinusoidal_embedding_1d(dit.freq_dim, t_tokens.float().flatten()).float().contiguous()


def _forward_inference_trt_refill_v5(
    self,
    x_embedded,           # [B, 5120, 2, 22, 40]
    t_emb_flat,           # [B*1760, freq_dim]
    context,              # [B, 512, 4096]
    kv_cache_packed,      # [40, 2, B, K, 40, 128], K dynamic
    clip_feature,         # [B, 257, 1280]
    freqs,                # [1760, 1, D] fp32
):
    seq_len = 2 * FRAME_SEQLEN
    kv_cache_list = [kv_cache_packed[i] for i in range(len(self.blocks))]

    x = x_embedded.flatten(start_dim=2).transpose(1, 2)
    B = x.shape[0]

    e = self.time_embedding(t_emb_flat.type_as(x))
    e = e.unflatten(dim=0, sizes=(B, -1))
    e0 = self.time_projection(e)
    e0 = e0.unflatten(dim=2, sizes=(6, self.dim))

    context = self.text_embedding(context)
    clip_embedding = self.img_emb(clip_feature)
    context = torch.cat([clip_embedding, context], dim=1)

    updated_kv_caches = []
    for block_index, block in enumerate(self.blocks):
        x, updated_kv_cache = block(
            x=x,
            e=e0,
            freqs=freqs,
            freqs_action=self.freqs_action,
            freqs_state=self.freqs_state,
            context=context,
            action_register_length=None,     # exact eager-refill semantics
            kv_cache=kv_cache_list[block_index],
            current_start_frame=1,
        )
        updated_kv_caches.append(updated_kv_cache)

    x_video = x[:, :seq_len]
    e_video = e[:, :seq_len]
    x_video = self.head(x_video, e_video.unsqueeze(2))
    grid = torch.tensor(GRID, dtype=torch.long)
    video_noise_pred = self.unpatchify(x_video, grid)

    new_slices = [ukv[:, :, -seq_len:] for ukv in updated_kv_caches]
    new_kv_packed = torch.stack(new_slices, dim=0)

    return video_noise_pred, new_kv_packed


def attach_refill_v5_forward(dit_model):
    dit_model._forward_inference_trt_refill_v5 = types.MethodType(
        _forward_inference_trt_refill_v5, dit_model
    )
    return dit_model


# ── v6: DYNAMIC-length register axis — exact refill semantics in ONE engine ──────
# The 3-way comparison (2026-07-11) attributed the unified arm's -6/30 to the
# unified GRAPH: refill through the register-present graph lets video queries
# attend to zeroed register keys (bf16 probe: 0.0083 KV relRMSE/chunk, compounds
# closed-loop). v6 makes the register block a runtime-dynamic axis L ∈ {0, 25}:
# at L=0 every register concat is a no-op and the traced graph IS the
# action=None path — exact by construction, no second engine, no mask.
#
# Why the stock modules cannot be traced for this: CausalWanSelfAttention.forward
# bakes the python ints s=1785 (qkv .view) and action_register_length=25
# ([:, -25:] back-slices — at L=0 those would silently eat 25 VIDEO tokens), and
# causal_rope_action_apply bakes the catted 1785 freq table. The export therefore
# instance-patches every block's self_attn with `_v6_self_attn_forward`, which
# only uses length-agnostic ops: unflatten(-1, ...) for head splits (explicit
# dims), reshape with the -1 wildcard pinned to the zero-able axis (see
# _rope_rotate — flatten() is NOT zero-safe under the legacy tracer), and
# constant-1760 FRONT slices for the video/register boundary (video length is a
# true constant; register length is never referenced). The small register modules (action/state encoder, action
# decoder) move HOST-side like patch_embedding — zero-length tensors never pass
# through reshape-heavy encoder code, and the graph stays a pure token-stream
# transformer.
#
# Engine I/O:
#   inputs : x_embedded [B,5120,2,22,40], t_emb_flat [B*(1760+L), freq_dim],
#            context, kv_cache_packed [40,2,B,K,40,128] (K dyn), clip_feature,
#            action_register [B,L,5120] (L dyn 0..25), freqs [1760,1,D],
#            freqs_register [L,D] (pre-catted action+state RoPE rows, true chunk)
#   outputs: video_noise_pred, register_out [B,L,5120] (raw post-block register
#            tokens; action_decoder applied host-side), new_kv_packed [40,2,B,1760,40,128]

import contextlib

REG_LEN = 25   # 24 action + 1 state tokens per chunk (denoise); 0 at refill


def _rope_rotate(t, f_cos, f_sin, head_dim):
    """Elementwise no-polar RoPE on [B, L, n, head_dim] with broadcastable
    cos/sin [..., head_dim/2]. Math identical to causal_rope_action_apply_no_polar
    lines 146-151 (fp32 promotion, caller casts).

    Trace-safety (adversarial review 2026-07-13, repro'd in ORT): the merge back
    to [B, L, n, head_dim] must NOT use flatten(-2) — its legacy-tracer lowering
    is Reshape target [B, L, n, -1], and a -1 wildcard is uninferable (0/0) on
    the zero-numel register segment at L=0. reshape() below puts the wildcard ON
    the zero-able L axis (target [B, -1, n, head_dim]; -1 = 0/5120 = 0 is legal);
    B and n bake as true constants. unflatten() is safe (explicit sizes)."""
    tr = t.unflatten(-1, (head_dim // 2, 2))
    t_re, t_im = tr[..., 0], tr[..., 1]
    out = torch.stack((t_re * f_cos - t_im * f_sin,
                       t_re * f_sin + t_im * f_cos), dim=-1)
    return out.reshape(t.shape[0], -1, t.shape[2], head_dim)


def _v6_self_attn_forward(self, x, freqs, freqs_action, freqs_state,
                          action_register_length=None, kv_cache=None,
                          current_start_frame=0, is_tf=True):
    """Serving-path CausalWanSelfAttention.forward, register length symbolic.

    freqs_action carries the [L, D] pre-catted register RoPE rows ("freqs_register");
    freqs_state and action_register_length are ignored (structure derives from the
    constant video length). At L=25 this is op-for-op the stock serving path
    (rope -> split -> cache append/truncate -> one dense sdpa); at L=0 it reduces
    to the exact action=None path.
    """
    if kv_cache is None:
        raise ValueError("v6 patched attention serves the KV-cache path only")
    n, d = self.num_heads, self.head_dim
    SEQ = 2 * self.frame_seqlen                      # 1760, true constant

    q = self.norm_q(self.q(x)).unflatten(-1, (n, d))
    k = self.norm_k(self.k(x)).unflatten(-1, (n, d))
    v = self.v(x).unflatten(-1, (n, d))

    # video segment RoPE (freqs [1760, 1, D] fp32, already sliced to true csf)
    f_vid = freqs.reshape(1, SEQ, 1, d // 2, 2)
    f_vid_cos, f_vid_sin = f_vid[..., 0], f_vid[..., 1]
    qv = _rope_rotate(q[:, :SEQ], f_vid_cos, f_vid_sin, d).type_as(v)
    kv_ = _rope_rotate(k[:, :SEQ], f_vid_cos, f_vid_sin, d).type_as(v)

    # register segment RoPE (freqs_register [L, D] fp32; L-agnostic ops only)
    f_reg = freqs_action.unflatten(-1, (d // 2, 2)).unsqueeze(0).unsqueeze(2)
    f_reg_cos, f_reg_sin = f_reg[..., 0], f_reg[..., 1]
    qr = _rope_rotate(q[:, SEQ:], f_reg_cos, f_reg_sin, d).type_as(v)
    kr = _rope_rotate(k[:, SEQ:], f_reg_cos, f_reg_sin, d).type_as(v)

    vv, vr = v[:, :SEQ], v[:, SEQ:]

    # append new video K/V, truncate to the attention window (registers never cached)
    new_k = torch.cat([kv_cache[0], kv_], dim=1)[:, -self.max_attention_size:]
    new_v = torch.cat([kv_cache[1], vv], dim=1)[:, -self.max_attention_size:]

    xo = self.attn(torch.cat([qv, qr], dim=1),
                   torch.cat([new_k, kr], dim=1),
                   torch.cat([new_v, vr], dim=1))
    updated_kv_cache = torch.stack([new_k, new_v], dim=0)

    xo = xo.flatten(2)
    xo = self.o(xo)
    return xo, updated_kv_cache


@contextlib.contextmanager
def v6_attn_patch(dit_model):
    """Instance-bind the v6 self-attention forward on every block (the eager
    class method stays untouched for reference passes in the same process)."""
    patched = []
    try:
        for blk in dit_model.blocks:
            blk.self_attn.forward = types.MethodType(_v6_self_attn_forward, blk.self_attn)
            patched.append(blk.self_attn)
        yield
    finally:
        for sa in patched:
            sa.__dict__.pop("forward", None)


def make_freqs_register(dit, current_start_frame: int, device):
    """freqs [1760,1,D] + pre-catted register rows [25,D] for the true chunk index."""
    freqs, fa, fs = compute_freq_inputs(dit, current_start_frame, device)
    return freqs, torch.cat([fa, fs], dim=0).contiguous()


def make_action_register(dit, action, timestep_action, state, action_encoder=None,
                         state_encoder=None):
    """Host-side register embedding [B, 25, 5120] (module copies may be passed so
    the bf16 DiT can live off-GPU)."""
    enc_a = action_encoder if action_encoder is not None else dit.action_encoder
    enc_s = state_encoder if state_encoder is not None else dit.state_encoder
    B = action.shape[0]
    emb_id = torch.zeros(B, dtype=torch.long, device=action.device)
    enc_dtype = next(enc_a.parameters()).dtype
    af = enc_a(action.to(enc_dtype), timestep_action, emb_id)
    sf = enc_s(state.to(enc_dtype), emb_id)
    return torch.cat([af, sf], dim=1)


def _forward_inference_trt_unified_v6(
    self,
    x_embedded,           # [B, 5120, 2, 22, 40]
    t_emb_flat,           # [B*(1760+L), freq_dim] host-side sinusoid
    context,              # [B, 512, 4096]
    kv_cache_packed,      # [40, 2, B, K, 40, 128], K dynamic
    clip_feature,         # [B, 257, 1280]
    action_register,      # [B, L, 5120], L dynamic (0 refill / 25 denoise)
    freqs,                # [1760, 1, D] fp32
    freqs_register,       # [L, D] fp32
):
    """Requires v6_attn_patch active on self.blocks[*].self_attn."""
    seq_len = 2 * FRAME_SEQLEN
    kv_cache_list = [kv_cache_packed[i] for i in range(len(self.blocks))]

    x = x_embedded.flatten(start_dim=2).transpose(1, 2)
    B = x.shape[0]
    x = torch.cat([x, action_register.type_as(x)], dim=1)

    e = self.time_embedding(t_emb_flat.type_as(x))
    e = e.unflatten(dim=0, sizes=(B, -1))
    e0 = self.time_projection(e)
    e0 = e0.unflatten(dim=2, sizes=(6, self.dim))

    context = self.text_embedding(context)
    clip_embedding = self.img_emb(clip_feature)
    context = torch.cat([clip_embedding, context], dim=1)

    updated_kv_caches = []
    for block_index, block in enumerate(self.blocks):
        x, updated_kv_cache = block(
            x=x,
            e=e0,
            freqs=freqs,
            freqs_action=freqs_register,   # patched attn reads register rows here
            freqs_state=freqs_register,    # ignored by the patched attn
            context=context,
            action_register_length=None,   # ignored by the patched attn
            kv_cache=kv_cache_list[block_index],
            current_start_frame=1,
        )
        updated_kv_caches.append(updated_kv_cache)

    register_out = x[:, seq_len:]          # [B, L, 5120]; decoder runs host-side

    x_video = x[:, :seq_len]
    e_video = e[:, :seq_len]
    x_video = self.head(x_video, e_video.unsqueeze(2))
    grid = torch.tensor(GRID, dtype=torch.long)
    video_noise_pred = self.unpatchify(x_video, grid)

    new_slices = [ukv[:, :, -seq_len:] for ukv in updated_kv_caches]
    new_kv_packed = torch.stack(new_slices, dim=0)

    return video_noise_pred, register_out, new_kv_packed


def attach_unified_v6_forward(dit_model):
    dit_model._forward_inference_trt_unified_v6 = types.MethodType(
        _forward_inference_trt_unified_v6, dit_model
    )
    return dit_model
