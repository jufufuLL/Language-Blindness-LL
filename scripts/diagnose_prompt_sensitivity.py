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
import gc
import pathlib
import sys

import numpy as np

# Make the repo importable when the script is launched from the repo root.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))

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


def load_policy(config_name: str, checkpoint: str):
    train_config = _config.get_config(config_name)
    return _policy_config.create_trained_policy(train_config, checkpoint)


def run_prompts(policy, prompts, noise) -> dict[str, np.ndarray]:
    actions = {}
    for prompt in prompts:
        observation = make_observation(prompt, ARGS.obs_npz)
        result = policy.infer(observation, noise=noise)
        actions[prompt] = np.asarray(result["actions"], dtype=np.float32)
    return actions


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
        "--obs-npz",
        default=None,
        help="optional real observation: state [20] + images_{stereo_left_eye,stereo_right_eye,right_hand}",
    )
    parser.add_argument("--out", default=None, help="optional npz path to save the action arrays")
    ARGS = parser.parse_args()
    if (ARGS.config_b is None) != (ARGS.checkpoint_b is None):
        parser.error("--config-b and --checkpoint-b must be provided together")

    noise = np.random.default_rng(ARGS.noise_seed).standard_normal(
        (ACTION_HORIZON, ACTION_DIM)
    ).astype(np.float32)

    print(f"Loading A: config={ARGS.config_a} checkpoint={ARGS.checkpoint_a}")
    policy_a = load_policy(ARGS.config_a, ARGS.checkpoint_a)
    actions_a = run_prompts(policy_a, ARGS.prompts, noise)
    pairwise_report("A " + ARGS.config_a, actions_a)

    actions_b = None
    if ARGS.config_b is not None:
        print(f"\nLoading B: config={ARGS.config_b} checkpoint={ARGS.checkpoint_b}")
        del policy_a
        gc.collect()
        policy_b = load_policy(ARGS.config_b, ARGS.checkpoint_b)
        actions_b = run_prompts(policy_b, ARGS.prompts, noise)
        pairwise_report("B " + ARGS.config_b, actions_b)
        compare_models(actions_a, actions_b)

    if ARGS.out:
        payload = {f"a::{k}": v for k, v in actions_a.items()}
        if actions_b is not None:
            payload.update({f"b::{k}": v for k, v in actions_b.items()})
        np.savez(ARGS.out, **payload)
        print(f"\nSaved actions to {ARGS.out}")


if __name__ == "__main__":
    main()
