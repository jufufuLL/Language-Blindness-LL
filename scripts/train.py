import dataclasses
import functools
import logging
import platform
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


def _take_batch(tree, n):
    """Slice every array leaf to the first ``n`` samples."""
    return jax.tree.map(lambda x: x[:n] if hasattr(x, "shape") else x, tree)


def _hold_action_constants(config: _config.TrainConfig) -> dict[str, jnp.ndarray]:
    """Precompute constants for synthesising the refusal (hold) target.

    Hold means: zero delta for delta dims (arms/head), and the current gripper
    state for absolute dims (grippers).  Both are converted to the model's
    normalized action space using the data config's norm stats.
    """
    data_config = config.data.create(config.assets_dirs, config.model)
    stats = data_config.norm_stats
    if stats is None:
        raise ValueError("refusal loss requires norm stats")
    a_mean = np.asarray(stats["actions"].mean, dtype=np.float32)
    a_std = np.asarray(stats["actions"].std, dtype=np.float32)
    s_mean = np.asarray(stats["state"].mean, dtype=np.float32)
    s_std = np.asarray(stats["state"].std, dtype=np.float32)

    mask = np.asarray(config.counterfactual.refuse_delta_mask, dtype=bool)
    if mask.size == 0:
        mask = np.ones_like(a_mean, dtype=bool)
    if mask.shape[0] != a_mean.shape[0]:
        raise ValueError(f"refuse_delta_mask length {mask.shape[0]} != action dims {a_mean.shape[0]}")

    abs_idx = np.where(~mask)[0]
    base = np.where(mask, -a_mean / a_std, 0.0).astype(np.float32)
    return {
        "base": jnp.asarray(base),
        "abs_idx": jnp.asarray(abs_idx, dtype=jnp.int32),
        "grip_scale": jnp.asarray(s_std[abs_idx] / a_std[abs_idx], dtype=jnp.float32),
        "grip_bias": jnp.asarray((s_mean[abs_idx] - a_mean[abs_idx]) / a_std[abs_idx], dtype=jnp.float32),
    }


def _make_hold_actions(state: at.Array, hold_consts: dict[str, jnp.ndarray], horizon: int, action_dim: int):
    """Build the normalized hold action chunk for every sample in ``state``."""
    base = hold_consts["base"]
    abs_idx = hold_consts["abs_idx"]
    batch = state.shape[0]
    hold = jnp.broadcast_to(base[None, :], (batch, base.shape[0]))
    if abs_idx.shape[0] > 0:
        grip = state[:, abs_idx] * hold_consts["grip_scale"] + hold_consts["grip_bias"]
        hold = hold.at[:, abs_idx].set(grip)
    if action_dim > hold.shape[-1]:
        hold = jnp.pad(hold, ((0, 0), (0, action_dim - hold.shape[-1])))
    return jnp.broadcast_to(hold[:, None, :], (batch, horizon, action_dim))


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()
    cf = config.counterfactual

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch
    # Keep the original correct-prompt observation for the trust-region term;
    # prompt dropout below must not affect it.
    reg_obs = observation
    reg_actions = actions
    hold_consts = _hold_action_constants(config) if cf.enabled and cf.lambda_refuse > 0.0 else None

    # Prompt dropout: replace the instruction with the null prompt on a random
    # subset so the same checkpoint can be used with classifier-free guidance.
    if cf.enabled and cf.prompt_dropout > 0.0 and observation.tokenized_prompt_null is not None:
        drop_rng = jax.random.fold_in(train_rng, 0xD1A)
        batch_size = observation.state.shape[0]
        drop = jax.random.bernoulli(drop_rng, cf.prompt_dropout, (batch_size,))
        observation = observation.replace(
            tokenized_prompt=jnp.where(
                drop[:, None], observation.tokenized_prompt_null, observation.tokenized_prompt
            ),
            tokenized_prompt_mask=jnp.where(
                drop[:, None], observation.tokenized_prompt_null_mask, observation.tokenized_prompt_mask
            ),
        )
        if observation.task_token_len is not None and observation.task_token_len_null is not None:
            observation = observation.replace(
                task_token_len=jnp.where(drop, observation.task_token_len_null, observation.task_token_len)
            )

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        loss_c = jnp.mean(chunked_loss)
        aux: dict[str, at.Array] = {"loss_c": loss_c}
        if not cf.enabled:
            return loss_c, aux

        total = loss_c
        aux_obs, aux_actions = observation, actions
        loss_ref = loss_c
        if cf.aux_batch_size and cf.aux_batch_size < observation.state.shape[0]:
            aux_obs = _take_batch(observation, cf.aux_batch_size)
            aux_actions = actions[: cf.aux_batch_size]
            # Compare the prompts on exactly the same sub-batch so the hinge is
            # not biased by a batch-mean mismatch.
            loss_ref = jnp.mean(model.compute_loss(rng, aux_obs, aux_actions, train=True))
        aux["loss_ref"] = loss_ref

        # Trust region: keep the *correct-prompt* velocity close to the frozen
        # baseline (DIM gate = 0).  Without this, CIR can improve the relative
        # gap by degrading the correct behavior as well.
        if cf.lambda_reg > 0.0:
            reg_obs_aux, reg_actions_aux = reg_obs, reg_actions
            if cf.aux_batch_size and cf.aux_batch_size < observation.state.shape[0]:
                reg_obs_aux = _take_batch(reg_obs, cf.aux_batch_size)
                reg_actions_aux = reg_actions[: cf.aux_batch_size]
            v_c, _ = model.compute_velocity(rng, reg_obs_aux, reg_actions_aux, train=True, dim_scale=1.0)
            v_b, _ = model.compute_velocity(rng, reg_obs_aux, reg_actions_aux, train=True, dim_scale=0.0)
            loss_reg = jnp.mean(jnp.square(v_c - jax.lax.stop_gradient(v_b)))
            aux["loss_reg"] = loss_reg
            total = total + cf.lambda_reg * loss_reg

        # Counterfactual ranking: the correct instruction must fit the
        # demonstrated action better than another task's instruction.
        wrong_obs = None
        if (cf.lambda_wrong > 0.0 or cf.lambda_refuse > 0.0) and observation.tokenized_prompt_neg is not None:
            wrong_obs = aux_obs.replace(
                tokenized_prompt=aux_obs.tokenized_prompt_neg,
                tokenized_prompt_mask=aux_obs.tokenized_prompt_neg_mask,
                task_token_len=aux_obs.task_token_len_neg,
            )
        if cf.lambda_wrong > 0.0 and wrong_obs is not None:
            loss_w = jnp.mean(model.compute_loss(rng, wrong_obs, aux_actions, train=True))
            aux["loss_w"] = loss_w
            total = total + cf.lambda_wrong * jax.nn.relu(cf.margin_wrong - (loss_w - loss_ref))

        # Refusal / abstain supervision: on the wrong prompt the policy must
        # hold its current pose instead of executing the visually salient task.
        if cf.lambda_refuse > 0.0 and wrong_obs is not None:
            hold_actions = _make_hold_actions(
                aux_obs.state, hold_consts, aux_actions.shape[-2], aux_actions.shape[-1]
            )
            loss_refuse = jnp.mean(model.compute_loss(rng, wrong_obs, hold_actions.astype(aux_actions.dtype), train=True))
            aux["loss_refuse"] = loss_refuse
            total = total + cf.lambda_refuse * loss_refuse

        # Unconditional ranking: removing the task must hurt the fit.  This is
        # the training-time counterpart of the CFG inference knob.
        if cf.lambda_null > 0.0 and observation.tokenized_prompt_null is not None:
            null_obs = aux_obs.replace(
                tokenized_prompt=aux_obs.tokenized_prompt_null,
                tokenized_prompt_mask=aux_obs.tokenized_prompt_null_mask,
                task_token_len=aux_obs.task_token_len_null,
            )
            loss_0 = jnp.mean(model.compute_loss(rng, null_obs, aux_actions, train=True))
            aux["loss_0"] = loss_0
            total = total + cf.lambda_null * jax.nn.relu(cf.margin_null - (loss_0 - loss_ref))

        return total, aux

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    info.update(aux)
    if getattr(model, "lang_cond", None) is not None:
        info["lang_gate"] = model.lang_cond.gate.value
    return new_state, info


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            if step == 0:
                logging.info("info types: %s", {k: type(v).__name__ for k, v in reduced_info.items()})
            info_str = ", ".join(
                f"{k}={float(v):.4f}" if hasattr(v, "dtype") or isinstance(v, (int, float)) else f"{k}={v}"
                for k, v in reduced_info.items()
            )
            pbar.write(f"Step {step}: {info_str}")
            wandb.log(reduced_info, step=step)
            infos = []
        batch = next(data_iter)

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
