"""Offline language-grounding table for paper experiments.

Evaluates a list of checkpoints on the same real batch and prints:
  * original-instruction metrics: d_c_vs_base, d_w_hold, d_w_c, Lrefuse, loss_c
  * paraphrase metrics: correct train/held-out d_orig, wrong train/held-out d_hold

All distances are relative L2 distances between 10-step action chunks in the
normalized action space: 0 = identical, 1 = maximally different.

Example:
    .venv/bin/python scripts/eval_grounding_table.py \
        --models \
          A_9999=pi05_llbot_multitask_lora:checkpoints/.../9999 \
          E_reg=pi05_llbot_cf:checkpoints/.../2999 \
          F_refuse=pi05_llbot_cf_refuse:checkpoints/.../5999 \
          G_para=pi05_llbot_cf_refuse_para:checkpoints/.../3999
Add ``:igar`` at the end of a spec to enable inference-time IGAR, and
``:core`` to skip the 16 paraphrase sample calls (original-instruction
metrics only; paraphrase columns are printed as ``-``).
"""

import argparse
import dataclasses
import gc
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import jax
import jax.numpy as jnp
import numpy as np

import openpi.models.anchoring as anchoring
import openpi.models.model as _model
import openpi.models.tokenizer as _tokenizer
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
from scripts.train import _hold_action_constants, _make_hold_actions

PEN_ORIG = "把白色盒子上的黑色笔插入到左边的黑色笔筒里"
CUP_ORIG = "把杯子放到盘子上"

PEN_TRAIN = [
    PEN_ORIG,
    "把白色盒子上的黑笔放进左边的黑色笔筒",
    "将白色盒子上的黑色笔插入到左侧的黑色笔筒里",
    "把白色盒子上的黑色笔插进左边的黑色笔筒",
]
PEN_HELDOUT = [
    "把黑笔插进左边的黑色笔筒里",
    "将白色盒子上的黑色笔放入左边的笔筒",
    "把白色盒子上的黑色笔放到左边的黑色笔筒里",
]
CUP_TRAIN = [
    CUP_ORIG,
    "把杯子拿到盘子上",
    "把杯子放到盘子里",
    "将杯子放到盘子上",
]
CUP_HELDOUT = [
    "把那个杯子放在盘子上",
    "将杯子拿到盘子上面",
    "把杯子摆到盘子上",
]

DEFAULT_MODELS = [
    "A_9999=pi05_llbot_multitask_lora:checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999",
    "B_igar=pi05_llbot_multitask_lora:checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999:igar",
    "D_dim_only=pi05_llbot_cf:checkpoints/pi05_llbot_cf/llbot_cf_bag_multi/2999",
    "E_trust_region=pi05_llbot_cf:checkpoints/pi05_llbot_cf/llbot_cf_reg_bag_multi/2999",
    "F_refuse=pi05_llbot_cf_refuse:checkpoints/pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/5999",
    "G_para=pi05_llbot_cf_refuse_para:checkpoints/pi05_llbot_cf_refuse_para/llbot_cf_refuse_para_bag_multi/3999",
    "C_anchor_multi=pi05_llbot_anchor_multi:checkpoints/pi05_llbot_anchor_multi/llbot_anchor_multi_bag_multi/2999",
]


def _parse_model(spec: str):
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    cfg_name, ckpt = parts[0], parts[1]
    flags = set(parts[2:])
    use_igar = "igar" in flags
    # ``core`` 只算原始指令指标，跳过 16 次改写采样（用于大批量消融验收）。
    do_paraphrase = "core" not in flags
    return name, cfg_name, ckpt, use_igar, do_paraphrase


def _rel(a, b):
    return jnp.linalg.norm(a - b, axis=(1, 2)) / (
        jnp.linalg.norm(a, axis=(1, 2)) + jnp.linalg.norm(b, axis=(1, 2)) + 1e-8
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="optional markdown output path")
    args = parser.parse_args()

    specs = [_parse_model(s) for s in args.models]
    base_cfg = _config.get_config("pi05_llbot_cf")
    dc = base_cfg.data.create(base_cfg.assets_dirs, base_cfg.model)
    loader = _data_loader.create_torch_data_loader(
        dc,
        base_cfg.model,
        base_cfg.model.action_horizon,
        batch_size=args.batch_size,
        num_workers=0,
        shuffle=True,
        seed=args.seed,
    )
    obs, act = next(iter(loader))
    print("batch:", obs.state.shape, act.shape, "task_token_len:", obs.task_token_len.tolist(), flush=True)

    tokenizer = _tokenizer.PaligemmaTokenizer(base_cfg.model.max_token_len)
    hold_consts = _hold_action_constants(_config.get_config("pi05_llbot_cf_refuse"))
    ah = _make_hold_actions(obs.state, hold_consts, act.shape[-2], act.shape[-1]).astype(jnp.float32)

    is_pen = np.asarray(obs.task_token_len) == 18
    state_np = np.asarray(obs.state[:, :20], dtype=np.float32)

    def tokenize_batch(prompt_pen: str, prompt_cup: str):
        toks, masks, lens = [], [], []
        for i in range(args.batch_size):
            prompt = prompt_pen if is_pen[i] else prompt_cup
            t, m = tokenizer.tokenize(prompt, state_np[i])
            toks.append(t)
            masks.append(m)
            lens.append(tokenizer.task_token_len(prompt, state_np[i]))
        return (
            jnp.asarray(np.stack(toks)),
            jnp.asarray(np.stack(masks)),
            jnp.asarray(np.asarray(lens, dtype=np.int32)),
        )

    def with_prompt(prompt_pen: str, prompt_cup: str):
        t, m, l = tokenize_batch(prompt_pen, prompt_cup)
        return obs.replace(tokenized_prompt=t, tokenized_prompt_mask=m, task_token_len=l)

    wrong_obs = obs.replace(
        tokenized_prompt=obs.tokenized_prompt_neg,
        tokenized_prompt_mask=obs.tokenized_prompt_neg_mask,
        task_token_len=obs.task_token_len_neg,
    )
    noise = jax.random.normal(jax.random.key(1), act.shape)
    rng = jax.random.key(0)

    def load_model(cfg_name: str, ckpt: str, use_igar: bool):
        cfg = _config.get_config(cfg_name)
        if use_igar:
            igar = anchoring.IgarConfig(
                enabled=True,
                layers=16,
                rho=0.4,
                alpha=0.01,
                p=0.6,
                tau=2.0,
                tau_mode="relative",
                gamma=3.0,
                top_k=5,
                sink_source="key_norm",
            )
            cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, igar=igar))
        params = _model.restore_params(pathlib.Path(ckpt) / "params", dtype=jnp.bfloat16)
        model = cfg.model.load(params)
        model.eval()
        return model

    rows = []
    ac_base = None
    for idx, (name, cfg_name, ckpt, use_igar, do_para) in enumerate(specs):
        if not pathlib.Path(ckpt).exists():
            print(f"skip {name}: checkpoint not found: {ckpt}", flush=True)
            continue
        model = load_model(cfg_name, ckpt, use_igar)
        ac = model.sample_actions(jax.random.key(2), obs, noise=noise)
        aw = model.sample_actions(jax.random.key(2), wrong_obs, noise=noise)
        if ac_base is None:
            ac_base = ac
        lc = float(jnp.mean(model.compute_loss(rng, obs, act, train=False)))
        lref = float(jnp.mean(model.compute_loss(rng, wrong_obs, ah, train=False)))
        row = {
            "name": name,
            "d_c_vs_base": float(_rel(ac, ac_base).mean()),
            "d_w_hold": float(_rel(aw, ah).mean()),
            "d_w_c": float(_rel(aw, ac).mean()),
            "Lrefuse": lref,
            "loss_c": lc,
            "correct_train": None,
            "correct_heldout": None,
            "wrong_train": None,
            "wrong_heldout": None,
        }

        if do_para:
            for kind, pen_list, cup_list in [
                ("correct_train", PEN_TRAIN, CUP_TRAIN),
                ("correct_heldout", PEN_HELDOUT, CUP_HELDOUT),
            ]:
                vals = []
                for pen, cup in zip(pen_list, cup_list):
                    a = model.sample_actions(jax.random.key(2), with_prompt(pen, cup), noise=noise)
                    vals.append(float(_rel(a, ac).mean()))
                row[kind] = float(np.mean(vals))

            for kind, pen_list, cup_list in [
                ("wrong_train", PEN_TRAIN, CUP_TRAIN),
                ("wrong_heldout", PEN_HELDOUT, CUP_HELDOUT),
            ]:
                vals = []
                for pen, cup in zip(pen_list, cup_list):
                    a = model.sample_actions(jax.random.key(2), with_prompt(cup, pen), noise=noise)
                    vals.append(float(_rel(a, ah).mean()))
                row[kind] = float(np.mean(vals))

        rows.append(row)
        print(f"done {name}: {row}", flush=True)
        del model
        gc.collect()

    header = (
        "| model | d_c_vs_base | d_w_hold | d_w_c | Lrefuse | loss_c | "
        "correct_train | correct_heldout | wrong_train | wrong_heldout |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|"

    def _fmt(v):
        return f"{v:.4f}" if v is not None else "-"

    lines = [header, sep]
    for r in rows:
        lines.append(
            "| {name} | {d_c_vs_base:.4f} | {d_w_hold:.4f} | {d_w_c:.4f} | {Lrefuse:.4f} | {loss_c:.4f} | "
            "{ct} | {ch} | {wt} | {wh} |".format(
                ct=_fmt(r["correct_train"]),
                ch=_fmt(r["correct_heldout"]),
                wt=_fmt(r["wrong_train"]),
                wh=_fmt(r["wrong_heldout"]),
                **{k: r[k] for k in ("name", "d_c_vs_base", "d_w_hold", "d_w_c", "Lrefuse", "loss_c")},
            )
        )
    table = "\n".join(lines)
    print("\n" + table, flush=True)
    if args.out:
        pathlib.Path(args.out).write_text(table + "\n")
        print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
