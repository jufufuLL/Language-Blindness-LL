#!/usr/bin/env python
"""Diagnose whether the language instruction actually influences the policy.

Repeated ``policy.infer`` calls use different RNG states, so action differences
between two runs are dominated by sampling noise.  This script passes an
explicit, fixed noise vector to every call so that the only variable is the
prompt (and, optionally, the checkpoint).

Typical usage (run on a GPU node)::

    .venv/bin/python scripts/diagnose_prompt_sensitivity.py \
        --config-a pi05_llbot_lora \
        --checkpoint-a /path/to/pi05_llbot_lora/.../10000 \
        --config-b pi05_llbot_anchor \
        --checkpoint-b checkpoints/pi05_llbot_anchor/llbot_anchor_bag1124/2999 \
        --prompts "把杯子放到盘子上" "把红色杯子放到盘子上" "把蓝色杯子放到盘子上" "不要动"

Interpretation:
  * Prompt-to-prompt differences ~0  -> the policy ignores language (or the
    prompt never reaches the model).
  * A vs B differences ~0 on the same prompt -> the anchor is effectively the
    identity, i.e. the baseline and the anchor model are the same policy.
"""

import argparse
import dataclasses
import gc
import pathlib
import sys

import numpy as np

# Make the repo importable when the script is launched from the repo root.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

from openpi.models import anchoring  # noqa: E402
from openpi.policies import policy_config as _policy_config  # noqa: E402
from openpi.training import config as _config  # noqa: E402

ACTION_HORIZON = 10
ACTION_DIM = 32
STATE_DIM = 20
CAMERA_KEYS = ("stereo_left_eye", "stereo_right_eye", "right_hand")
DEFAULT_PROMPTS = (
    "把杯子放到盘子上",
    "把红色杯子放到盘子上",
    "把蓝色杯子放到盘子上",
    "不要动",
)


def make_observation(prompt: str, obs_npz: str | None) -> dict:
    if obs_npz is not None:
        data = np.load(obs_npz)
        images = {key: data[f"images_{key}"].astype(np.uint8) for key in CAMERA_KEYS}
        state = data["state"].astype(np.float32)
    else:
        # Zero images are enough to answer "does the prompt change the action?".
        images = {key: np.zeros((224, 224, 3), dtype=np.uint8) for key in CAMERA_KEYS}
        state = np.zeros((STATE_DIM,), dtype=np.float32)
    return {"state": state, "images": images, "prompt": prompt}


def load_policy(config_name: str, checkpoint: str, enable_igar: bool = False):
    train_config = _config.get_config(config_name)
    if enable_igar:
        igar = anchoring.IgarConfig(
            enabled=True,
            layers=ARGS.igar_layers,
            rho=ARGS.igar_rho,
            alpha=ARGS.igar_alpha,
            p=ARGS.igar_p,
            tau=ARGS.igar_tau,
            tau_mode=ARGS.igar_tau_mode,
            gamma=ARGS.igar_gamma,
            top_k=ARGS.igar_top_k,
            sink_source=ARGS.igar_sink_source,
        )
        train_config = dataclasses.replace(
            train_config, model=dataclasses.replace(train_config.model, igar=igar)
        )
    return _policy_config.create_trained_policy(train_config, checkpoint)


def run_prompts(policy, prompts, noise) -> dict[str, np.ndarray]:
    actions = {}
    for prompt in prompts:
        observation = make_observation(prompt, ARGS.obs_npz)
        result = policy.infer(observation, noise=noise)
        actions[prompt] = np.asarray(result["actions"], dtype=np.float32)
    return actions


def run_prompts_multi(policy, prompts, noises) -> dict[str, list[np.ndarray]]:
    actions = {}
    for prompt in prompts:
        observation = make_observation(prompt, ARGS.obs_npz)
        actions[prompt] = [
            np.asarray(policy.infer(observation, noise=noise)["actions"], dtype=np.float32)
            for noise in noises
        ]
    return actions


def sensitivity_report(label: str, actions_by_prompt: dict[str, list[np.ndarray]]) -> None:
    """Summarise prompt sensitivity over several fixed noise seeds.

    The leave-one-out nearest-centroid accuracy is a threshold-free measure of
    whether the action chunk carries information about the instruction:
    ~1/num_prompts means the policy is blind, ~1.0 means it is discriminative.
    """
    prompts = list(actions_by_prompt)
    seeds = len(next(iter(actions_by_prompt.values())))
    print(f"\n=== {label}: prompt sensitivity over {seeds} noise seeds ===")
    for i in range(len(prompts)):
        for j in range(i + 1, len(prompts)):
            diffs = []
            for a, b in zip(actions_by_prompt[prompts[i]], actions_by_prompt[prompts[j]]):
                denom = np.linalg.norm(a) + np.linalg.norm(b) + 1e-8
                diffs.append(np.linalg.norm(a - b) / denom)
            print(f"  {prompts[i]!r} vs {prompts[j]!r}: mean Δ={np.mean(diffs):.6f}")

    if len(prompts) < 2:
        return
    correct = 0
    total = 0
    for prompt in prompts:
        for k in range(seeds):
            centroids = {}
            for other in prompts:
                # Exclude the test noise seed from *every* prompt's centroid:
                # the same noise seed is shared across prompts, so keeping it
                # in another prompt's centroid leaks the test sample itself.
                vals = [actions_by_prompt[other][m] for m in range(seeds) if m != k]
                centroids[other] = np.mean(np.stack(vals), axis=0)
            dists = {
                other: np.linalg.norm(actions_by_prompt[prompt][k] - centroids[other])
                for other in prompts
            }
            pred = min(dists, key=dists.get)
            correct += int(pred == prompt)
            total += 1
    print(
        f"  leave-one-out action classifier accuracy: {correct / total:.3f} "
        f"(chance={1 / len(prompts):.3f})"
    )


def pairwise_report(label: str, actions: dict[str, np.ndarray]) -> None:
    prompts = list(actions)
    print(f"\n=== {label}: per-prompt action statistics ===")
    for prompt in prompts:
        act = actions[prompt]
        print(f"  {prompt!r}: shape={act.shape} mean={act.mean():+.6f} std={act.std():.6f}")

    print(f"\n=== {label}: pairwise max |delta| (same noise) ===")
    for i in range(len(prompts)):
        for j in range(i + 1, len(prompts)):
            diff = np.abs(actions[prompts[i]] - actions[prompts[j]])
            print(
                f"  {prompts[i]!r} vs {prompts[j]!r}: "
                f"max={diff.max():.6f} mean={diff.mean():.6f}"
            )


def compare_models(actions_a: dict[str, np.ndarray], actions_b: dict[str, np.ndarray]) -> None:
    print("\n=== A (baseline) vs B (anchor): same prompt, same noise ===")
    for prompt in actions_a:
        if prompt not in actions_b:
            continue
        diff = np.abs(actions_a[prompt] - actions_b[prompt])
        print(f"  {prompt!r}: max={diff.max():.6f} mean={diff.mean():.6f}")


def main():
    global ARGS
    parser = argparse.ArgumentParser(description="Prompt-sensitivity diagnostic")
    parser.add_argument("--config-a", required=True, help="baseline config name")
    parser.add_argument("--checkpoint-a", required=True, help="baseline checkpoint dir")
    parser.add_argument("--config-b", default=None, help="optional second config (e.g. pi05_llbot_anchor)")
    parser.add_argument("--checkpoint-b", default=None, help="optional second checkpoint dir")
    parser.add_argument("--prompts", nargs="+", default=list(DEFAULT_PROMPTS))
    parser.add_argument("--noise-seed", type=int, default=0)
    parser.add_argument(
        "--noise-seeds",
        type=int,
        default=1,
        help="run each prompt with N fixed noise seeds and report a leave-one-out action classifier",
    )
    parser.add_argument(
        "--obs-npz",
        default=None,
        help="optional real observation: state [20] + images_{stereo_left_eye,stereo_right_eye,right_hand}",
    )
    parser.add_argument("--out", default=None, help="optional npz path to save the action arrays")

    # IGAR switches: apply to A and/or B independently so they can be compared
    # against their own non-IGAR counterpart with the same noise.
    parser.add_argument("--igar-a", action="store_true", help="enable IGAR on model A")
    parser.add_argument("--igar-b", action="store_true", help="enable IGAR on model B")
    parser.add_argument("--igar-layers", type=int, default=16)
    parser.add_argument("--igar-rho", type=float, default=0.4)
    parser.add_argument("--igar-alpha", type=float, default=0.01)
    parser.add_argument("--igar-p", type=float, default=0.6)
    parser.add_argument("--igar-tau", type=float, default=2.0)
    parser.add_argument("--igar-tau-mode", default="relative", choices=("relative", "absolute"))
    parser.add_argument("--igar-gamma", type=float, default=3.0)
    parser.add_argument("--igar-top-k", type=int, default=5)
    parser.add_argument("--igar-sink-source", default="key_norm", choices=("key_norm", "attention"))
    ARGS = parser.parse_args()
    if (ARGS.config_b is None) != (ARGS.checkpoint_b is None):
        parser.error("--config-b and --checkpoint-b must be provided together")

    noises = [
        np.random.default_rng(ARGS.noise_seed + i)
        .standard_normal((ACTION_HORIZON, ACTION_DIM))
        .astype(np.float32)
        for i in range(max(1, ARGS.noise_seeds))
    ]
    noise = noises[0]

    label_a = "A " + ARGS.config_a + (" +IGAR" if ARGS.igar_a else "")
    print(f"Loading {label_a}: checkpoint={ARGS.checkpoint_a}")
    policy_a = load_policy(ARGS.config_a, ARGS.checkpoint_a, ARGS.igar_a)
    if ARGS.noise_seeds > 1:
        actions_multi_a = run_prompts_multi(policy_a, ARGS.prompts, noises)
        sensitivity_report(label_a, actions_multi_a)
        actions_a = {p: v[0] for p, v in actions_multi_a.items()}
    else:
        actions_a = run_prompts(policy_a, ARGS.prompts, noise)
        pairwise_report(label_a, actions_a)

    actions_b = None
    if ARGS.config_b is not None:
        label_b = "B " + ARGS.config_b + (" +IGAR" if ARGS.igar_b else "")
        print(f"\nLoading {label_b}: checkpoint={ARGS.checkpoint_b}")
        del policy_a
        gc.collect()
        policy_b = load_policy(ARGS.config_b, ARGS.checkpoint_b, ARGS.igar_b)
        if ARGS.noise_seeds > 1:
            actions_multi_b = run_prompts_multi(policy_b, ARGS.prompts, noises)
            sensitivity_report(label_b, actions_multi_b)
            actions_b = {p: v[0] for p, v in actions_multi_b.items()}
        else:
            actions_b = run_prompts(policy_b, ARGS.prompts, noise)
            pairwise_report(label_b, actions_b)
        compare_models(actions_a, actions_b)

    if ARGS.out:
        payload = {f"a::{k}": v for k, v in actions_a.items()}
        if actions_b is not None:
            payload.update({f"b::{k}": v for k, v in actions_b.items()})
        np.savez(ARGS.out, **payload)
        print(f"\nSaved actions to {ARGS.out}")


if __name__ == "__main__":
    main()
