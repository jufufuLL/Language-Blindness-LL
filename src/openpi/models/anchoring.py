"""Semantic Anchoring and IGAR for pi0.5.

This module contains two *inference/training-time* interventions that are used to
study and mitigate "linguistic blindness" in vision-language-action policies:

1. :class:`InstructionAnchor` -- a tiny, trainable residual adapter that is applied
   to the text-token embeddings of the prefix.  Only the adapter is trained while
   the VLA backbone is frozen.  It implements the "representation anchoring" idea:
   instead of re-weighting attention at every inference step (IGAR), we move the
   language signal to a more "callable" position in representation space once, and
   the effect persists at inference time.

2. :class:`IgarConfig` + :func:`igar_recalibrate` -- a train-free, inference-time
   attention recalibration baseline in the spirit of IGAR.  Attention mass of
   detected visual/text sink tokens is partially reallocated to non-sink text
   tokens for grounding-critical heads/queries.

Both are deliberately parameter-light and can be switched on/off through
``Pi0Config`` without changing the checkpoint layout (IGAR) or with a tiny extra
parameter set (anchor).
"""

import dataclasses
from typing import Literal

import flax.nnx as nnx
import jax
import jax.numpy as jnp


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class AnchorConfig:
    """Configuration of the trainable instruction anchor.

    Attributes:
        enabled: Whether the anchor module is instantiated.
        rank: Bottleneck rank of the residual adapter.  ``rank=0`` means that only
            an additive bias is learned.
        use_bias: Whether to learn an additive bias vector on top of the low-rank
            residual.  The bias is shared by all text tokens.
        scale_init: Initial value of the learnable residual scale.  The adapter
            output is zero-initialised, so the model starts as an exact identity
            mapping and training departs from the frozen policy.
        detach_input: If true, gradients do not flow back into the (frozen)
            backbone.  This is only relevant if the backbone is *not* frozen and
            is kept for controlled ablations.
    """

    enabled: bool = False
    rank: int = 8
    use_bias: bool = True
    scale_init: float = 1.0
    detach_input: bool = False


@dataclasses.dataclass(frozen=True)
class LangCondConfig:
    """Configuration of the direct instruction-conditioning channel (DIM).

    The prefix VLM already computes a scene-aware instruction representation.
    DIM pools the task tokens of that representation and injects it into the
    action expert's adaRMS conditioning, so language does not have to survive
    the cross-attention bottleneck.  The channel is gated by a scalar initialised
    to zero, which makes the model an exact copy of the pre-trained policy at
    initialisation.

    Attributes:
        enabled: Whether the DIM module is instantiated.
        hidden_dim: Bottleneck width of the projection MLP.
        gate_init: Initial value of the scalar gate (0 keeps the channel off).
        detach_z: If true, gradients do not flow back into the prefix VLM.
    """

    enabled: bool = False
    hidden_dim: int = 256
    gate_init: float = 0.0
    detach_z: bool = False


@dataclasses.dataclass(frozen=True)
class IgarConfig:
    """Configuration of the IGAR-style inference-time attention recalibration.

    The defaults follow the values reported in the IGAR paper for attention-based
    decoders (pi0.5 / OpenVLA-OFT): rho=0.4, p=0.6, first 16 layers, gamma=3.0,
    top-k=5.  Sink detection uses a relative threshold by default because our
    implementation operates on key activations rather than hidden states; set
    ``tau_mode="absolute"`` and ``tau=20`` to reproduce the paper's threshold.
    """

    enabled: bool = False
    # Number of transformer layers (from the bottom) on which IGAR is applied.
    layers: int = 16
    # Maximum fraction of the visual attention mass that may be owned by visual
    # sinks for a head/query pair to be considered "grounding critical".
    rho: float = 0.4
    # Minimum visual attention mass for a head/query pair to be selected.
    alpha: float = 0.01
    # Decay factor applied to text-sink attention before reallocation.
    p: float = 0.6
    # Spike thresholds for sink detection.  With ``tau_mode="relative"`` (the
    # default) ``tau`` is a multiple of the mean token strength, which is robust
    # to the different activation scales of hidden states, keys and attention
    # probabilities.  ``tau_mode="absolute"`` reproduces the paper's absolute
    # threshold (tau=20 for hidden states).
    tau: float = 2.0
    tau_mode: Literal["relative", "absolute"] = "relative"
    gamma: float = 3.0
    top_k: int = 5
    eps: float = 1e-6
    # Where the sink signal comes from.  ``key_norm`` uses the key activations
    # that are already available in the attention module (cheap and cache
    # friendly).  ``attention`` detects sinks from the attention distribution
    # itself.  ``key_norm`` is the default and is closer to the hidden-state
    # spike analysis of the paper.
    sink_source: Literal["key_norm", "attention"] = "key_norm"


# ---------------------------------------------------------------------------
# Trainable instruction anchor
# ---------------------------------------------------------------------------


class _Kernel(nnx.Module):
    """Bias-free linear layer that owns exactly one ``kernel`` parameter.

    ``nnx.Linear(..., use_bias=False)`` keeps a ``None``-valued bias parameter,
    which is dropped when the checkpoint is saved and therefore breaks reloading.
    This tiny module avoids that by not creating a bias parameter at all.
    """

    def __init__(self, in_features: int, out_features: int, *, zero_init: bool, rngs: nnx.Rngs):
        if zero_init:
            kernel = jnp.zeros((in_features, out_features), dtype=jnp.float32)
        else:
            kernel = nnx.initializers.lecun_normal()(rngs.params(), (in_features, out_features), jnp.float32)
        self.kernel = nnx.Param(kernel)

    def __call__(self, x: jax.Array) -> jax.Array:
        return x @ self.kernel[...].astype(x.dtype)


class InstructionAnchor(nnx.Module):
    """A low-rank residual adapter applied to text-token embeddings.

    The mapping is::

        h' = h + scale * Up(Swish(Down(h))) + bias

    ``Up`` is zero-initialised and ``scale`` starts at 1.0, so at initialisation
    ``h' == h`` exactly.  The adapter is intentionally applied to the whole text
    stream (task instruction + discretised state) because pi0.5 packs both into a
    single token sequence; see the README for a discussion.
    """

    def __init__(
        self,
        width: int,
        *,
        rank: int = 8,
        use_bias: bool = True,
        scale_init: float = 1.0,
        detach_input: bool = False,
        rngs: nnx.Rngs,
    ):
        self.width = width
        self.rank = rank
        self.detach_input = detach_input
        if rank > 0:
            self.down = _Kernel(width, rank, zero_init=False, rngs=rngs)
            self.up = _Kernel(rank, width, zero_init=True, rngs=rngs)
        else:
            # rank=0 is the "bias only" ablation.
            self.down = None
            self.up = None
        self.scale = nnx.Param(jnp.asarray(scale_init, dtype=jnp.float32))
        self.bias = nnx.Param(jnp.zeros((width,), dtype=jnp.float32)) if use_bias else None

    def __call__(self, x: jax.Array) -> jax.Array:
        """Anchor a ``[..., width]`` text embedding tensor."""
        x_in = jax.lax.stop_gradient(x) if self.detach_input else x
        h = x_in.astype(jnp.float32)
        out = h
        if self.up is not None:
            delta = self.up(nnx.swish(self.down(h)))
            out = out + self.scale.value * delta
        if self.bias is not None:
            out = out + self.bias.value
        return out.astype(x.dtype)


def count_anchor_params(config: AnchorConfig, width: int) -> int:
    """Utility used by the README / tests to report the parameter budget."""
    if not config.enabled:
        return 0
    if config.rank <= 0:
        return 1 + (width if config.use_bias else 0)
    n = width * config.rank + config.rank * width + 1
    if config.use_bias:
        n += width
    return n


# ---------------------------------------------------------------------------
# Direct instruction modulation (DIM)
# ---------------------------------------------------------------------------


def pool_task_tokens(hidden: jax.Array, mask: jax.Array | None) -> jax.Array:
    """Masked mean-pool of task tokens.

    Args:
        hidden: ``[B, S, D]`` prefix hidden states of the text segment.
        mask: ``[B, S]`` boolean mask (task tokens only), or ``None`` to pool
            the whole segment.

    Returns:
        ``[B, D]`` pooled instruction representation.
    """
    dtype = hidden.dtype
    hidden = hidden.astype(jnp.float32)
    if mask is None:
        return jnp.mean(hidden, axis=1).astype(dtype)

    weights = mask.astype(jnp.float32)[..., None]
    denom = jnp.maximum(jnp.sum(weights, axis=1), 1.0)
    return (jnp.sum(hidden * weights, axis=1) / denom).astype(dtype)


class LanguageConditioner(nnx.Module):
    """Low-capacity MLP that maps a pooled instruction vector to adaRMS bias.

    The output is multiplied by a scalar gate that starts at zero, so the
    module is an exact no-op at initialisation.  Unlike a gated residual whose
    output projection is zero-initialised, the gate itself receives a non-zero
    gradient on the first step, which lets the projection start learning
    immediately afterwards.
    """

    def __init__(
        self,
        text_width: int,
        action_width: int,
        *,
        hidden_dim: int = 256,
        gate_init: float = 0.0,
        detach_z: bool = False,
        rngs: nnx.Rngs,
    ):
        self.detach_z = detach_z
        self.proj_in = nnx.Linear(text_width, hidden_dim, rngs=rngs)
        self.proj_out = nnx.Linear(hidden_dim, action_width, rngs=rngs)
        self.gate = nnx.Param(jnp.asarray(gate_init, dtype=jnp.float32))

    def __call__(self, z: jax.Array) -> jax.Array:
        """Map ``[B, text_width]`` instruction vectors to ``[B, action_width]``."""
        z_in = jax.lax.stop_gradient(z) if self.detach_z else z
        h = z_in.astype(jnp.float32)
        h = nnx.swish(self.proj_in(h))
        out = self.proj_out(h)
        return (self.gate.value * out).astype(z.dtype)


# ---------------------------------------------------------------------------
# IGAR-style attention recalibration
# ---------------------------------------------------------------------------


def _spike_sink_mask(
    keys: jax.Array,
    *,
    tau: float,
    tau_mode: str,
    gamma: float,
    top_k: int,
    eps: float,
) -> jax.Array:
    """Detect sink tokens from key activations.

    Args:
        keys: ``[B, S, K, H]`` key tensor (after RoPE is fine).

    Returns:
        Boolean mask ``[B, S]`` that is true for detected sink tokens.
    """
    # Reduce over the (single) KV head and keep [B, S, H].
    if keys.shape[2] == 1:
        feats = keys[:, :, 0, :]
    else:
        feats = jnp.max(jnp.abs(keys), axis=2)

    abs_feats = jnp.abs(feats)
    # Spike ratio phi(d) = max_s |H_s,d| / (mean_s |H_s,d| + eps), shape [B, H].
    spike = jnp.max(abs_feats, axis=1) / (jnp.mean(abs_feats, axis=1) + eps)

    # Select the top-k dimensions that also exceed gamma.
    k = min(top_k, spike.shape[-1])
    top_vals, _ = jax.lax.top_k(spike, k)
    dim_threshold = top_vals[:, -1:]
    selected_dims = (spike >= dim_threshold) & (spike > gamma)  # [B, H]

    # Token-level strength = max over selected dims.
    masked = jnp.where(selected_dims[:, None, :], abs_feats, 0.0)
    strength = jnp.max(masked, axis=-1)  # [B, S]
    if tau_mode == "relative":
        threshold = tau * (jnp.mean(strength, axis=-1, keepdims=True) + eps)
    else:
        threshold = jnp.full_like(strength[:, :1], tau)
    return strength > threshold


def igar_recalibrate(
    probs: jax.Array,
    keys: jax.Array,
    *,
    num_image_tokens: int,
    suffix_len: int,
    layer_id: jax.Array,
    cfg: IgarConfig,
) -> jax.Array:
    """Recalibrate attention probabilities for one transformer layer.

    This function is vectorised over batch, KV heads, query heads and queries.  It
    implements the three stages of IGAR: sink detection, grounding-head selection
    and mass redistribution.

    Args:
        probs: Attention probabilities ``[B, K, G, T, S]``.
        keys: Key tensor ``[B, S, K, H]`` (the same keys that produced ``probs``).
        num_image_tokens: Static number of visual tokens at the beginning of the
            sequence.
        suffix_len: Number of action tokens at the end of the sequence (0 during
            prefix prefill).
        layer_id: Scalar layer index (a tracer under ``nn.scan``).
        cfg: IGAR configuration.

    Returns:
        Recalibrated probabilities with the same shape as ``probs``.
    """
    b, k_heads, g_heads, t_len, s_len = probs.shape
    prefix_len = s_len - suffix_len
    if num_image_tokens <= 0 or prefix_len <= num_image_tokens:
        return probs

    # --- token role masks ------------------------------------------------
    pos = jnp.arange(s_len)
    visual = pos < num_image_tokens
    text = (pos >= num_image_tokens) & (pos < prefix_len)

    # --- stage 1: sink detection ----------------------------------------
    if cfg.sink_source == "key_norm":
        sinks = _spike_sink_mask(
            keys,
            tau=cfg.tau,
            tau_mode=cfg.tau_mode,
            gamma=cfg.gamma,
            top_k=cfg.top_k,
            eps=cfg.eps,
        )
    else:
        # Attention-based fallback: a token is a sink if it receives more than
        # ``tau`` times the mean attention mass (or an absolute mass when
        # ``tau_mode="absolute"``).
        mass = probs.mean(axis=(1, 2, 3))  # [B, S]
        if cfg.tau_mode == "relative":
            threshold = cfg.tau * (jnp.mean(mass, axis=-1, keepdims=True) + cfg.eps)
        else:
            threshold = jnp.full_like(mass[:, :1], cfg.tau)
        sinks = mass > threshold
    sinks = sinks[:, None, None, None, :]  # [B, 1, 1, 1, S]
    visual_sink = sinks & visual[None, None, None, None, :]
    text_sink = sinks & text[None, None, None, None, :]
    text_nonsink = (~sinks) & text[None, None, None, None, :]

    # --- stage 2: grounding-head selection ------------------------------
    f = probs.dtype
    vis_mass = jnp.sum(probs * visual[None, None, None, None, :].astype(f), axis=-1)  # [B,K,G,T]
    vis_sink_mass = jnp.sum(probs * visual_sink.astype(f), axis=-1)
    num_visual_sinks = jnp.sum(visual_sink.astype(f), axis=-1)  # [B,1,1,1,1] broadcast

    c1 = (vis_sink_mass <= cfg.rho * vis_mass + cfg.eps) | (num_visual_sinks <= 0.5)
    c2 = vis_mass >= cfg.alpha
    has_text_budget = jnp.sum(text_nonsink.astype(f), axis=-1) > 0.5  # [B,1,1,1,1]

    # Only action queries are recalibrated.  The queries correspond to the last
    # ``t_len`` positions of the full sequence.
    query_start = s_len - t_len
    is_action_query = (query_start + jnp.arange(t_len)) >= prefix_len  # [T]
    selected = c1 & c2 & is_action_query[None, None, None, :] & has_text_budget
    selected = selected & (layer_id < cfg.layers)

    # --- stage 3: redistribution ----------------------------------------
    freed = (1.0 - cfg.p) * jnp.sum(probs * text_sink.astype(f), axis=-1)[..., None]
    denom = jnp.sum(probs * text_nonsink.astype(f), axis=-1)[..., None] + cfg.eps
    scaled = probs * (1.0 - (1.0 - cfg.p) * text_sink.astype(f))
    redistributed = scaled + freed * probs * text_nonsink.astype(f) / denom

    return jnp.where(selected[..., None], redistributed, probs)
