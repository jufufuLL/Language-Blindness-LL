"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Literal, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.anchoring as anchoring
import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.pi0_fast as pi0_fast
import openpi.models.tokenizer as _tokenizer
import openpi.policies.aloha_policy as aloha_policy
import openpi.policies.droid_policy as droid_policy
import openpi.policies.libero_policy as libero_policy
import openpi.policies.llbot_policy as llbot_policy
import openpi.shared.download as _download
import openpi.shared.nnx_utils as nnx_utils
import openpi.shared.normalize as _normalize
import openpi.training.droid_rlds_dataset as droid_rlds_dataset
import openpi.training.misc.polaris_config as polaris_config
import openpi.training.misc.roboarena_config as roboarena_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None

    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False

    # Additional LeRobot repos concatenated with ``repo_id`` for multi-task training.
    # Used by the torch dataset loader; empty means single-repo behaviour.
    multi_repo_ids: Sequence[str] = ()

    # Only used for RLDS data loader (ie currently only used for DROID).
    rlds_data_dir: str | None = None
    # Action space for DROID dataset.
    action_space: droid_rlds_dataset.DroidActionSpace | None = None
    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = ()


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None
    # Optional mapping from a task string to a counterfactual task string.  Used
    # by the CIR auxiliary loss; the null prompt is attached in the same step.
    negative_prompt_mapping: dict[str, str] | None = None
    # Optional paraphrase lists keyed by canonical task string.  When set, the
    # prompt and counterfactual prompt are randomly rewritten during training
    # (held-out evaluation paraphrases must not be included here).
    paraphrases: dict[str, list[str]] | None = None
    # Attach only a null prompt (classifier-free guidance without a counterfactual).
    add_null_prompt: bool = False

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        prompt_transforms: list[_transforms.DataTransformFn] = []
        if self.negative_prompt_mapping and self.paraphrases:
            prompt_transforms.append(
                _transforms.ParaphrasePrompt(self.negative_prompt_mapping, self.paraphrases)
            )
        elif self.negative_prompt_mapping:
            prompt_transforms.append(_transforms.NegativePrompt(self.negative_prompt_mapping))
        elif self.add_null_prompt:
            prompt_transforms.append(_transforms.NullPrompt())

        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        *prompt_transforms,
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        *prompt_transforms,
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(model_config.action_dim),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class SimpleDataConfig(DataConfigFactory):
    # Factory for the data transforms.
    data_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=GroupFactory)
    # Factory for the model transforms.
    model_transforms: tyro.conf.Suppress[GroupFactory] = dataclasses.field(default_factory=ModelTransformFactory)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=self.data_transforms(model_config),
            model_transforms=self.model_transforms(model_config),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotAlohaDataConfig(DataConfigFactory):
    # If true, will convert joint dimensions to deltas with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions: bool = True
    # If provided, will be injected into the input data if the "prompt" key is not present.
    default_prompt: str | None = None
    # If true, this will convert the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model. People who
    # use standard Aloha data should set this to true.
    adapt_to_pi: bool = True

    # Repack transforms.
    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {"cam_high": "observation.images.top"},
                        "state": "observation.state",
                        "actions": "action",
                    }
                )
            ]
        )
    )
    # Action keys that will be used to read the action sequence from the dataset.
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[aloha_policy.AlohaInputs(adapt_to_pi=self.adapt_to_pi)],
            outputs=[aloha_policy.AlohaOutputs(adapt_to_pi=self.adapt_to_pi)],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLLbotDataConfig(DataConfigFactory):
    """LLbot机器人数据配置

    数据集（LeRobot 格式）关键字段：
    - observation.state / action: 20维 = 左臂8 + 右臂8 + 左夹爪 + 右夹爪 + head_pan + head_tilt
    - 图像: observation.images.stereo_left_eye / stereo_right_eye / right_hand
    - 任务描述: task（经 prompt_from_task 注入为 prompt）
    """

    use_delta_joint_actions: bool = True
    default_prompt: str | None = None
    # Task string -> counterfactual task string.  Enables CIR + CFG training.
    negative_prompt_mapping: tyro.conf.Suppress[dict[str, str] | None] = None
    # Optional paraphrase lists keyed by canonical task string.  When set, the
    # prompt and counterfactual prompt are randomly rewritten during training.
    paraphrases: tyro.conf.Suppress[dict[str, list[str]] | None] = None
    # Attach a null prompt even when no counterfactual mapping is provided.
    add_null_prompt: bool = False

    repack_transforms: tyro.conf.Suppress[_transforms.Group] = dataclasses.field(
        default=_transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "images": {
                            "stereo_left_eye": "observation.images.stereo_left_eye",
                            "stereo_right_eye": "observation.images.stereo_right_eye",
                            "right_hand": "observation.images.right_hand",
                        },
                        "state": "observation.state",
                        "actions": "action",
                        "prompt": "prompt",
                    }
                )
            ]
        )
    )
    action_sequence_keys: Sequence[str] = ("action",)
    # Optional extra LeRobot repos to concatenate with ``repo_id`` for multi-task
    # training.  Each repo keeps its own task strings (prompt), so instructions
    # can differ across tasks.  Empty means the normal single-repo behaviour.
    multi_repo_ids: Sequence[str] = ()

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[llbot_policy.LLbotInputs()],
            outputs=[llbot_policy.LLbotOutputs()],
        )

        if self.use_delta_joint_actions:
            # 数据布局实际是 [左臂8, 右臂8, 左夹爪, 右夹爪, head_pan, head_tilt]
            delta_action_mask = _transforms.make_bool_mask(8, 8, -1, -1, 2)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(
            default_prompt=self.default_prompt,
            negative_prompt_mapping=self.negative_prompt_mapping,
            paraphrases=self.paraphrases,
            add_null_prompt=self.add_null_prompt,
        )(model_config)

        base_config = self.create_base_config(assets_dirs, model_config)
        if self.multi_repo_ids:
            base_config = dataclasses.replace(
                base_config, multi_repo_ids=tuple(self.multi_repo_ids)
            )

        return dataclasses.replace(
            base_config,
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class RLDSDroidDataConfig(DataConfigFactory):
    """
    Config for training on DROID, using RLDS data format (for efficient training on larger datasets).
    """

    rlds_data_dir: str | None = None
    action_space: droid_rlds_dataset.DroidActionSpace | None = None

    # Filtering options. Can pass a path to a dictionary that maps episodes to timestep ranges
    # to tuples denoting ranges of time steps to keep (start, end). Episodes are uniquely identified with
    # f"{recording_folderpath}--{file_path}", both of which are present in the RLDS episode metadata.

    # List of datasets to sample from: name, version, weight, and optionally filter_dict_path
    datasets: Sequence[droid_rlds_dataset.RLDSDataset] = (
        droid_rlds_dataset.RLDSDataset(
            name="droid",
            version="1.0.1",
            weight=1.0,
            filter_dict_path="gs://openpi-assets/droid/droid_sample_ranges_v1_0_1.json",
        ),
    )

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "observation/image",
                        "observation/wrist_image_left": "observation/wrist_image",
                        "observation/joint_position": "observation/joint_position",
                        "observation/gripper_position": "observation/gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )

        if self.action_space == droid_rlds_dataset.DroidActionSpace.JOINT_POSITION:
            # Data loader returns absolute joint position actions -- convert to delta actions for training.
            delta_action_mask = _transforms.make_bool_mask(7, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory()(model_config)

        assert self.rlds_data_dir is not None, "Need to set rlds data dir for RLDS data loader."

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            rlds_data_dir=self.rlds_data_dir,
            action_space=self.action_space,
            datasets=self.datasets,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotDROIDDataConfig(DataConfigFactory):
    """
    Example data config for custom DROID dataset in LeRobot format.
    To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
    """

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/exterior_image_1_left": "exterior_image_1_left",
                        "observation/exterior_image_2_left": "exterior_image_2_left",
                        "observation/wrist_image_left": "wrist_image_left",
                        "observation/joint_position": "joint_position",
                        "observation/gripper_position": "gripper_position",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )
        # We assume joint *velocity* actions, so we should *not* apply an additional delta transform.
        data_transforms = _transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=model_config.model_type)],
            outputs=[droid_policy.DroidOutputs()],
        )
        model_transforms = ModelTransformFactory()(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class CounterfactualConfig:
    """Auxiliary losses that make the instruction a causal variable.

    ``wrong`` swaps the prompt for another task's instruction, ``null`` removes
    the task instruction entirely.  Both hinges only require the correct prompt
    to be better by ``margin``; well-separated pairs receive no extra gradient.
    """

    enabled: bool = False
    lambda_wrong: float = 0.5
    lambda_null: float = 0.25
    # Trust-region: keep the correct-prompt velocity close to the frozen
    # baseline (DIM gate = 0).  This prevents CIR from improving the relative
    # gap by degrading the correct behavior.
    lambda_reg: float = 0.0
    # Refusal / abstain supervision: on the *wrong* prompt (another task's
    # instruction) the policy should hold its current pose instead of
    # executing the visually salient task.  The hold target is synthesised
    # from the current state: zero delta for delta dims, current state for
    # absolute dims (grippers).
    lambda_refuse: float = 0.0
    # Boolean mask over the (unpadded) action dims: True = delta, False =
    # absolute.  Empty means "all dims are delta".  LLbot uses
    # ``make_bool_mask(8, 8, -1, -1, 2)``.
    refuse_delta_mask: tuple[bool, ...] = ()
    margin_wrong: float = 0.02
    margin_null: float = 0.01
    prompt_dropout: float = 0.1
    # Compute the auxiliary losses on a sub-batch to keep peak memory low.
    # Set to 0 to use the full batch.
    aux_batch_size: int = 8


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    # Optional path to a PyTorch checkpoint to load weights from.
    pytorch_weight_path: str | None = None

    # Precision for PyTorch training.
    pytorch_training_precision: Literal["bfloat16", "float32"] = "bfloat16"

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99
    # Auxiliary counterfactual instruction ranking loss (CIR).
    counterfactual: CounterfactualConfig = dataclasses.field(default_factory=CounterfactualConfig)

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)

    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")


# ---------------------------------------------------------------------------
# LLbot Phase-2 refusal 配置工厂（消融 / 多 seed 共用）
# ---------------------------------------------------------------------------
_LLBOT_TASK_PEN = "把白色盒子上的黑色笔插入到左边的黑色笔筒里"
_LLBOT_TASK_CUP = "把杯子放到盘子上"
_LLBOT_NEG_MAPPING = {_LLBOT_TASK_PEN: _LLBOT_TASK_CUP, _LLBOT_TASK_CUP: _LLBOT_TASK_PEN}
_LLBOT_PARAPHRASES = {
    _LLBOT_TASK_PEN: [
        _LLBOT_TASK_PEN,
        _LLBOT_TASK_PEN,
        "把白色盒子上的黑笔放进左边的黑色笔筒",
        "将白色盒子上的黑色笔插入到左侧的黑色笔筒里",
        "把白色盒子上的黑色笔插进左边的黑色笔筒",
    ],
    _LLBOT_TASK_CUP: [
        _LLBOT_TASK_CUP,
        _LLBOT_TASK_CUP,
        "把杯子拿到盘子上",
        "把杯子放到盘子里",
        "将杯子放到盘子上",
    ],
}


def _llbot_refuse_config(
    name: str,
    *,
    weight_loader: weight_loaders.WeightLoader,
    num_train_steps: int,
    lambda_reg: float = 200.0,
    seed: int = 42,
    paraphrases: dict[str, list[str]] | None = None,
) -> TrainConfig:
    """构造与 pi05_llbot_cf_refuse / cf_refuse_para 同构的配置。

    冻结主干与 LoRA，只训练 DIM（lang_cond）；损失为
    L_c + lambda_reg * L_reg + 1.0 * L_refuse。
    """
    return TrainConfig(
        name=name,
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            lang_cond=anchoring.LangCondConfig(enabled=True, hidden_dim=256),
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag_multi",
            multi_repo_ids=("bag1029_47", "bag1124"),
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag_multi"),
            negative_prompt_mapping=dict(_LLBOT_NEG_MAPPING),
            paraphrases=paraphrases,
        ),
        weight_loader=weight_loader,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-3,
            decay_steps=num_train_steps,
            decay_lr=1e-4,
        ),
        counterfactual=CounterfactualConfig(
            enabled=True,
            lambda_wrong=0.0,
            lambda_null=0.0,
            lambda_reg=lambda_reg,
            lambda_refuse=1.0,
            refuse_delta_mask=_transforms.make_bool_mask(8, 8, -1, -1, 2),
            margin_wrong=0.002,
            margin_null=0.001,
            prompt_dropout=0.1,
            aux_batch_size=8,
        ),
        num_train_steps=num_train_steps,
        batch_size=32,
        fsdp_devices=1,
        num_workers=4,
        log_interval=50,
        save_interval=1_000,
        keep_period=2_000,
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lang_cond.*")),
        ema_decay=None,
        seed=seed,
    )


# Use `get_config` if you need to get a config by name in your code.
_CONFIGS = [
    #
    # Inference Aloha configs.
    #
    TrainConfig(
        name="pi0_aloha",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi05_aloha",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_towel",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="fold the towel",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    TrainConfig(
        name="pi0_aloha_tupperware",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            assets=AssetsConfig(asset_id="trossen"),
            default_prompt="open the tupperware and put the food on the plate",
        ),
        policy_metadata={"reset_pose": [0, -1.5, 1.5, 0, 0, 0]},
    ),
    #
    # Inference DROID configs.
    #
    TrainConfig(
        name="pi0_droid",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi0_fast_droid",
        model=pi0_fast.Pi0FASTConfig(action_dim=8, action_horizon=10),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI0_FAST)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    TrainConfig(
        name="pi05_droid",
        model=pi0_config.Pi0Config(action_horizon=15, pi05=True),
        data=SimpleDataConfig(
            assets=AssetsConfig(asset_id="droid"),
            data_transforms=lambda model: _transforms.Group(
                inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
                outputs=[droid_policy.DroidOutputs()],
            ),
            base_config=DataConfig(
                prompt_from_task=True,
            ),
        ),
    ),
    #
    # Fine-tuning Libero configs.
    #
    # These train configs define the hyperparameters for fine-tuning the base model on your own dataset.
    # They are used to define key elements like the dataset you are training on, the base checkpoint you
    # are using, and other hyperparameters like how many training steps to run or what learning rate to use.
    # For your own dataset, you can copy this class and modify the dataset name, and data transforms based on
    # the comments below.
    TrainConfig(
        # Change the name to reflect your model and dataset.
        name="pi0_libero",
        # Here you define the model config -- In this example we use pi0 as the model
        # architecture and perform *full* finetuning. in the examples below we show how to modify
        # this to perform *low-memory* (LORA) finetuning and use pi0-FAST as an alternative architecture.
        model=pi0_config.Pi0Config(),
        # Here you define the dataset you are training on. In this example we use the Libero
        # dataset. For your own dataset, you can change the repo_id to point to your dataset.
        # Also modify the DataConfig to use the new config you made for your dataset above.
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(
                # This flag determines whether we load the prompt (i.e. the task instruction) from the
                # ``task`` field in the LeRobot dataset. If set to True, the prompt will show up in
                # a field called ``prompt`` in the input dict. The recommended setting is True.
                prompt_from_task=True,
            ),
            extra_delta_transform=True,
        ),
        # Here you define which pre-trained checkpoint you want to load to initialize the model.
        # This should match the model config you chose above -- i.e. in this case we use the pi0 base model.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        # Below you can define other hyperparameters like the learning rate, number of training steps, etc.
        # Check the base TrainConfig class for a full list of available hyperparameters.
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_libero_low_mem_finetune",
        # Here is an example of loading a pi0 model for LoRA fine-tuning.
        model=pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        # The freeze filter defines which parameters should be frozen during training.
        # We have a convenience function in the model config that returns the default freeze filter
        # for the given model config for LoRA finetuning. Just make sure it matches the model config
        # you chose above.
        freeze_filter=pi0_config.Pi0Config(
            paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi0_fast_libero",
        # Here is an example of loading a pi0-FAST model for full finetuning.
        # Modify action_dim and action_horizon to match your dataset (action horizon is equal to
        # the desired action chunk length).
        # The max_token_len is the maximum number of (non-image) tokens the model can handle.
        # This includes the tokenized prompt, proprioceptive state, and (FAST-tokenized) action tokens.
        # Choosing this value too small may chop off tokens at the end of your sequence (the code will throw
        # a warning), while choosing it too large will waste memory (since we pad each batch element to the
        # max_token_len). A good rule of thumb is to use approx 180 for single-arm robots, and approx 250 for
        # two-arm robots. Generally, err on the lower side here first, and potentially increase the value if
        # you see many warnings being thrown during training.
        model=pi0_fast.Pi0FASTConfig(action_dim=7, action_horizon=10, max_token_len=180),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        # Note that we load the pi0-FAST base model checkpoint here.
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
    ),
    TrainConfig(
        name="pi0_fast_libero_low_mem_finetune",
        # Here is an example of loading a pi0-FAST model for LoRA finetuning.
        # For setting action_dim, action_horizon, and max_token_len, see the comments above.
        model=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=True,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        num_train_steps=30_000,
        # Again, make sure to match the model config above when extracting the freeze filter
        # that specifies which parameters should be frozen during LoRA finetuning.
        freeze_filter=pi0_fast.Pi0FASTConfig(
            action_dim=7, action_horizon=10, max_token_len=180, paligemma_variant="gemma_2b_lora"
        ).get_freeze_filter(),
        # Turn off EMA for LoRA finetuning.
        ema_decay=None,
    ),
    TrainConfig(
        name="pi05_libero",
        model=pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        batch_size=256,
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=10_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=0.999,
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        pytorch_weight_path="/path/to/your/pytorch_weight_path",
        num_train_steps=30_000,
    ),
    #
    # Fine-tuning LLbot configs.
    #
    # 新机器人 LLbot（20维双臂+头部，3路相机）全量微调配置（单卡 A800 80GB 跑，约 40GB 峰值）。
    # 全量微调：不注入 LoRA，也不冻结参数（freeze_filter 保持默认的 nnx.Nothing）。
    # 若单卡放不下（如 40GB 卡），再考虑 fsdp_devices=2/4 做参数分片。
    # 数据集需放在 openpi/datasets/<repo_id>（或 HF_LEROBOT_HOME）下。
    TrainConfig(
        name="pi05_llbot",
        # 默认的 paligemma_variant="gemma_2b" / action_expert_variant="gemma_300m" 即全量微调。
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag1029",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag1029"),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        # 全量微调推荐与 pi05 官方微调一致的较小学习率；decay_lr == peak_lr，warmup 之后是恒定 lr，
        # 因此之后想「续训加步数」直接 --resume 并把 num_train_steps 调大即可，不必重跑学习率曲线。
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=10_000,
            decay_lr=5e-5,
        ),
        # bag1029：50 episodes / 16023 帧 / 单任务。单卡 batch_size=16 时约 1000 步 = 1 个 epoch，
        # 10000 步 ≈ 10 个 epoch。全量微调在单任务小数据上 10 epoch 已偏多，
        # 按保存的中间 ckpt 挑最优，过拟合就取早期 ckpt。
        num_train_steps=10_000,
        # 单卡 80GB：batch 16 时峰值约 40GB（参数6+梯度6+Adam12+EMA6+激活）；放不下就降到 8 并关 EMA。
        batch_size=16,
        fsdp_devices=1,  # 单卡训练；开 FSDP 需 ≥2 卡且改成 2/4
        num_workers=4,  # 3 路视频解码，worker 太少会成为瓶颈；GPU 利用率上不去可加到 8
        log_interval=50,
        # 全量微调每份 checkpoint：params(12.5G) + Adam m/v(25G) + EMA 副本(12.5G)；
        # 存盘时 orbax 会把这些数组**保留在主机内存**里写盘（异步线程持有，直到写完），
        # 所以峰值 ≈ 进程常驻(~40G) + 待写数组(50G) ≈ 90G，正好撞穿 90G 的 cgroup 配额。
        # 关掉 EMA 后待写数组降到 37.5G（峰值 ≈78G），此时可以保留每 1000 步存一次的粒度。
        save_interval=1_000,
        keep_period=2_000,  # 保留 2000/4000/6000/8000/10000 共 5 份
        # 关 EMA 的原因：EMA 副本会让每次 checkpoint 多 12.5G 的待写数组 + 写盘 cache，
        # 在 100G 内存配额下非常接近上限（实测 90G 时在 step1000 存盘后被 kill）。
        # 若管理员提高 mem 配额，可改回 0.999。
        ema_decay=None,
    ),

    # LoRA 低显存微调（单卡约 24–35GB）。与全量微调共用同一份数据/统计量，仅替换两处：
    # 1) 两个 variant 换成 *_lora；2) freeze_filter 冻结主干、只训 LoRA 层。
    TrainConfig(
        name="pi05_llbot_lora",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag1124",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag1124"),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        # 与全量微调同样用 5e-5 恒定 lr；若 loss 早早走平，可把 peak_lr 提到 1e-4（LoRA 常吃更大 lr）。
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=20_000,
            decay_lr=5e-5,
        ),
        # batch_size=32（单卡）时约 500 步 = 1 个 epoch，8000 步 ≈ 16 个 epoch。
        # 可训练参数少、过拟合慢，所以步数比全量微调多一些。
        num_train_steps=20_000,
        batch_size=32,
        fsdp_devices=1,  # LoRA 单卡即可；真要 2 卡就跑 batch_size=64 + fsdp_devices=2
        num_workers=4,  # 3 路视频解码，worker 太少会成为瓶颈
        log_interval=50,
        save_interval=2_500,
        keep_period=2_500,
        # freeze_filter 必须和上面的 model config 一模一样。
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        # LoRA 关闭 EMA（openpi 官方 low-mem 微调也是 None）。
        ema_decay=None,
    ),

    # 多任务指令实验：把 bag1029_47（黑笔→笔筒，已剔除坏数据）与 bag1124（杯子→盘子）
    # 拼在一起训练，让语言指令真正区分两种行为。用于验证「微调后语言通路是否还能用」。
    # 两个 repo 的 task 文本由各自的 PromptFromLeRobotTask 注入，互不覆盖。
    TrainConfig(
        name="pi05_llbot_multitask_lora",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ),
        data=LeRobotLLbotDataConfig(
            # repo_id 只作为 assets/输出目录名；实际数据来自 multi_repo_ids。
            repo_id="bag_multi",
            multi_repo_ids=("bag1029_47", "bag1124"),
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag_multi"),
        ),
        # 使用本地的 pi05_base（旧项目里已下载好的权重），避免依赖 gs:// 网络。
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/LL_openpi_1014/models/openpi-assets/checkpoints/pi05_base/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=10_000,
            decay_lr=5e-5,
        ),
        # 两套数据合计 ~26k 帧；batch=32 时约 820 步/epoch，10000 步 ≈ 12 epoch。
        num_train_steps=10_000,
        batch_size=32,
        fsdp_devices=1,
        num_workers=4,
        log_interval=50,
        save_interval=2_500,
        keep_period=2_500,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
        ).get_freeze_filter(),
        ema_decay=None,
    ),
    # Phase-1 反事实快实验：从双任务 LoRA checkpoint 出发，冻结主干与 LoRA，
    # 只训练 DIM（直接指令调制），并加入 CIR（换指令排序损失）和 prompt dropout。
    # 不需要新数据，用来先验证“直接语言通道”能否把语言通路重新激活。
    TrainConfig(
        name="pi05_llbot_cf",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            lang_cond=anchoring.LangCondConfig(enabled=True, hidden_dim=256),
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag_multi",
            multi_repo_ids=("bag1029_47", "bag1124"),
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag_multi"),
            # 两条训练任务互为反事实负样本；同时附加空指令用于 CFG。
            negative_prompt_mapping={
                "把白色盒子上的黑色笔插入到左边的黑色笔筒里": "把杯子放到盘子上",
                "把杯子放到盘子上": "把白色盒子上的黑色笔插入到左边的黑色笔筒里",
            },
        ),
        # 从双任务 LoRA 的最终 checkpoint 续训；lang_cond 是新参数，保持随机初始化。
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999/params",
            missing_regex=".*(lora|lang_cond).*",
        ),
        # DIM-only 阶段：主干和 LoRA 全部冻结，只训练约 1M 参数的 lang_cond。
        # 因此可以用较大的学习率（与 anchor 阶段同量级）。
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-3,
            decay_steps=3_000,
            decay_lr=1e-4,
        ),
        counterfactual=CounterfactualConfig(
            enabled=True,
            lambda_wrong=0.5,
            lambda_null=0.25,
            # trust-region：正确指令的动作速度必须贴近 gate=0 的冻结基线，
            # 防止 CIR 通过“把正确行为也变差”来拉大相对 gap。
            lambda_reg=5.0,
            # 双任务 LoRA 收敛后 flow loss ≈ 0.008，margin 取它的 25%/12.5%，
            # 避免 hinge 永远激活、把错误指令的 loss 无限推高。
            margin_wrong=0.002,
            margin_null=0.001,
            prompt_dropout=0.1,
            aux_batch_size=8,
        ),
        num_train_steps=3_000,
        batch_size=32,
        fsdp_devices=1,
        num_workers=4,
        log_interval=50,
        save_interval=500,
        keep_period=1_000,
        # 冻结除 DIM 之外的全部参数（含 LoRA），先单独验证“直接语言通道”假设。
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lang_cond.*")),
        ema_decay=None,
    ),
    # Phase-2 拒绝/弃权（refusal）训练：在 trust-region DIM checkpoint 之上，
    # 对“错误指令 + 当前场景”合成 hold 目标（delta=0、夹爪保持当前开合），
    # 让模型在看到不属于当前场景的指令时保持不动，而不是执行视觉上显著的错误任务。
    # 仍然只训练 DIM（主干与 LoRA 冻结），trust-region 继续钉住正确指令行为。
    TrainConfig(
        name="pi05_llbot_cf_refuse",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            lang_cond=anchoring.LangCondConfig(enabled=True, hidden_dim=256),
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag_multi",
            multi_repo_ids=("bag1029_47", "bag1124"),
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag_multi"),
            negative_prompt_mapping={
                "把白色盒子上的黑色笔插入到左边的黑色笔筒里": "把杯子放到盘子上",
                "把杯子放到盘子上": "把白色盒子上的黑色笔插入到左边的黑色笔筒里",
            },
        ),
        # 从 trust-region DIM checkpoint 续训；该 checkpoint 已包含 lang_cond 参数。
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_cf/llbot_cf_reg_bag_multi/2999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-3,
            decay_steps=6_000,
            decay_lr=1e-4,
        ),
        counterfactual=CounterfactualConfig(
            enabled=True,
            # 错误指令的监督已由 refusal loss 直接给出（hold），不再需要
            # CIR-wrong hinge；null hinge 暂时关闭以节省显存。
            lambda_wrong=0.0,
            lambda_null=0.0,
            # refusal loss 的梯度比 CIR 大两个量级（loss_refuse≈1.5 vs loss_c≈0.01），
            # 因此 trust-region 权重要相应放大，否则正确指令会被带偏。
            lambda_reg=200.0,
            lambda_refuse=1.0,
            refuse_delta_mask=_transforms.make_bool_mask(8, 8, -1, -1, 2),
            margin_wrong=0.002,
            margin_null=0.001,
            prompt_dropout=0.1,
            aux_batch_size=8,
        ),
        num_train_steps=6_000,
        batch_size=32,
        fsdp_devices=1,
        num_workers=4,
        log_interval=50,
        save_interval=1_000,
        keep_period=2_000,
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lang_cond.*")),
        ema_decay=None,
    ),
    # Phase-2b 改写鲁棒性训练：在 refusal 5999 之上加入训练期改写（paraphrase）增强。
    # 正 prompt 和 negative prompt 都从对应任务的训练改写下采样，held-out 改写只用于评测。
    # 原始指令在列表中重复两次，降低对原始精确句子的退化风险。
    TrainConfig(
        name="pi05_llbot_cf_refuse_para",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            lang_cond=anchoring.LangCondConfig(enabled=True, hidden_dim=256),
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag_multi",
            multi_repo_ids=("bag1029_47", "bag1124"),
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag_multi"),
            negative_prompt_mapping={
                "把白色盒子上的黑色笔插入到左边的黑色笔筒里": "把杯子放到盘子上",
                "把杯子放到盘子上": "把白色盒子上的黑色笔插入到左边的黑色笔筒里",
            },
            paraphrases={
                "把白色盒子上的黑色笔插入到左边的黑色笔筒里": [
                    "把白色盒子上的黑色笔插入到左边的黑色笔筒里",
                    "把白色盒子上的黑色笔插入到左边的黑色笔筒里",
                    "把白色盒子上的黑笔放进左边的黑色笔筒",
                    "将白色盒子上的黑色笔插入到左侧的黑色笔筒里",
                    "把白色盒子上的黑色笔插进左边的黑色笔筒",
                ],
                "把杯子放到盘子上": [
                    "把杯子放到盘子上",
                    "把杯子放到盘子上",
                    "把杯子拿到盘子上",
                    "把杯子放到盘子里",
                    "将杯子放到盘子上",
                ],
            },
        ),
        # 从 refusal 5999 续训，保留已学到的拒绝行为。
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/5999/params"
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-3,
            decay_steps=4_000,
            decay_lr=1e-4,
        ),
        counterfactual=CounterfactualConfig(
            enabled=True,
            lambda_wrong=0.0,
            lambda_null=0.0,
            lambda_reg=200.0,
            lambda_refuse=1.0,
            refuse_delta_mask=_transforms.make_bool_mask(8, 8, -1, -1, 2),
            margin_wrong=0.002,
            margin_null=0.001,
            prompt_dropout=0.1,
            aux_batch_size=8,
        ),
        num_train_steps=4_000,
        batch_size=32,
        fsdp_devices=1,
        num_workers=4,
        log_interval=50,
        save_interval=1_000,
        keep_period=2_000,
        freeze_filter=nnx.Not(nnx_utils.PathRegex(".*lang_cond.*")),
        ema_decay=None,
    ),
    #
    # 论文消融配置（2026-12-22 夜间批量）：refusal-only / λ_reg=5 / 多 seed。
    #
    # 1) refusal-only：直接从 9999 初始化 DIM（跳过 E 的 CIR 预热），
    #    只训练 DIM + 合成拒绝（λ_reg=200, λ_refuse=1.0），6000 步。
    _llbot_refuse_config(
        "pi05_llbot_cf_refuse_only",
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999/params",
            missing_regex=".*(lora|lang_cond).*",
        ),
        num_train_steps=6_000,
        seed=42,
    ),
    # 2) λ_reg 消融：与 F（λ_reg=200）同设置，只把 λ_reg 降为 5。
    _llbot_refuse_config(
        "pi05_llbot_cf_refuse_reg5",
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_cf/llbot_cf_reg_bag_multi/2999/params"
        ),
        num_train_steps=6_000,
        lambda_reg=5.0,
        seed=42,
    ),
    # 3) 多 seed 复现：E 阶段复用 pi05_llbot_cf + CLI --seed；
    #    F/G 阶段用下列配置（weight_loader 指向对应 seed 的上一阶段产物）。
    _llbot_refuse_config(
        "pi05_llbot_cf_refuse_seed123",
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_cf/llbot_cf_reg_bag_multi_seed123/2999/params"
        ),
        num_train_steps=6_000,
        seed=123,
    ),
    _llbot_refuse_config(
        "pi05_llbot_cf_refuse_para_seed123",
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_cf_refuse_seed123/llbot_cf_refuse_bag_multi_seed123/5999/params"
        ),
        num_train_steps=4_000,
        seed=123,
        paraphrases=_LLBOT_PARAPHRASES,
    ),
    _llbot_refuse_config(
        "pi05_llbot_cf_refuse_seed456",
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_cf/llbot_cf_reg_bag_multi_seed456/2999/params"
        ),
        num_train_steps=6_000,
        seed=456,
    ),
    _llbot_refuse_config(
        "pi05_llbot_cf_refuse_para_seed456",
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_cf_refuse_seed456/llbot_cf_refuse_bag_multi_seed456/5999/params"
        ),
        num_train_steps=4_000,
        seed=456,
        paraphrases=_LLBOT_PARAPHRASES,
    ),
    #
    # Language-blindness / instruction-anchor configs.
    #
    # Stage-2 训练：在已经真机验证过的 pi05_llbot checkpoint 之上，冻结全部主干，
    # 只训练一个约 3.4 万参数的 instruction anchor（rank=8 的低秩残差 + bias）。
    # 训练数据与 stage-1 完全相同，prompt 中刻意不含颜色等区分性属性词。
    # 使用前必须把 weight_loader 的路径改成你自己的 stage-1 checkpoint。
    TrainConfig(
        name="pi05_llbot_anchor",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            # stage-1 用的是 LoRA（pi05_llbot_lora），这里必须用相同的 *_lora 结构，
            # 否则 checkpoint 里的 LoRA 参数对不上。anchor 训练时 LoRA 也会被冻结。
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            anchor=anchoring.AnchorConfig(enabled=True, rank=8, use_bias=True),
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag1124",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag1124"),
        ),
        # 指向 stage-1 全量微调得到的 checkpoint（把 10000 换成你实际选中的 step）。
        # missing_regex 让 instruction_anchor 的参数保持随机初始化，其余参数全部加载。
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/LL_openpi_1014/checkpoints/pi05_llbot_lora/llbot_lora_bag1124/10000/params",
            missing_regex=".*(lora|instruction_anchor).*",
        ),
        # 只训练 anchor，参数量极小；学习率可以比全量微调高一个量级。
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-3,
            decay_steps=3_000,
            decay_lr=1e-4,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=3_000,
        batch_size=16,
        fsdp_devices=1,
        num_workers=4,
        log_interval=50,
        save_interval=500,
        keep_period=1_000,
        ema_decay=None,
        # 冻结除 anchor 之外的所有参数（含 LoRA）。
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            anchor=anchoring.AnchorConfig(enabled=True, rank=8, use_bias=True),
        ).get_freeze_filter(),
    ),
    # 多任务 Anchor 公平对照：从多任务 LoRA 9999 初始化，数据与 9999 相同
    # （bag1029_47 + bag1124），只训练约 3.4 万参数的 instruction_anchor。
    # 现有 pi05_llbot_anchor 是单任务 bag1124，不能和 9999 直接比较。
    TrainConfig(
        name="pi05_llbot_anchor_multi",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            anchor=anchoring.AnchorConfig(enabled=True, rank=8, use_bias=True),
        ),
        data=LeRobotLLbotDataConfig(
            repo_id="bag_multi",
            multi_repo_ids=("bag1029_47", "bag1124"),
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(asset_id="bag_multi"),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "/public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/checkpoints/"
            "pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999/params",
            missing_regex=".*(lora|instruction_anchor).*",
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=100,
            peak_lr=1e-3,
            decay_steps=3_000,
            decay_lr=1e-4,
        ),
        optimizer=_optimizer.AdamW(clip_gradient_norm=1.0),
        num_train_steps=3_000,
        batch_size=16,
        fsdp_devices=1,
        num_workers=4,
        log_interval=50,
        save_interval=500,
        keep_period=1_000,
        ema_decay=None,
        freeze_filter=pi0_config.Pi0Config(
            pi05=True,
            action_horizon=10,
            paligemma_variant="gemma_2b_lora",
            action_expert_variant="gemma_300m_lora",
            anchor=anchoring.AnchorConfig(enabled=True, rank=8, use_bias=True),
        ).get_freeze_filter(),
    ),
    #
    # Fine-tuning Aloha configs.
    #
    # This is a test config that is used to illustate how train on a custom LeRobot dataset.
    # For instructions on how to convert and train on your own Aloha dataset see examples/aloha_real/README.md
    TrainConfig(
        name="pi0_aloha_pen_uncap",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    TrainConfig(
        name="pi05_aloha_pen_uncap",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotAlohaDataConfig(
            repo_id="physical-intelligence/aloha_pen_uncap_diverse",
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets",
                asset_id="trossen",
            ),
            default_prompt="uncap the pen",
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        num_train_steps=20_000,
        batch_size=64,
    ),
    #
    # Fine-tuning DROID configs.
    #
    TrainConfig(
        # This config is for fine-tuning pi0-FAST-base on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi0_fast_full_droid_finetune",
        model=pi0_fast.Pi0FASTConfig(
            action_dim=8,
            action_horizon=16,
            max_token_len=180,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="<path_to_droid_rlds_dataset>",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_fast_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,  # 100k steps should be sufficient, takes ~2 days on 8x H100s
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=20_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05 on the *full* DROID dataset.
        # We use RLDS data loading to make training on this large dataset tractable.
        # For fine-tuning on your own DROID dataset, see below.
        name="pi05_full_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,
            action_horizon=16,
        ),
        data=RLDSDroidDataConfig(
            repo_id="droid",
            # Set this to the path to your DROID RLDS dataset (the parent directory of the `droid` directory).
            rlds_data_dir="/mnt/pi-data/kevin",
            action_space=droid_rlds_dataset.DroidActionSpace.JOINT_POSITION,
            assets=AssetsConfig(
                assets_dir="gs://openpi-assets/checkpoints/pi05_base/assets/",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=5e-5,
            decay_steps=1_000_000,
            decay_lr=5e-5,
        ),
        num_train_steps=100_000,
        batch_size=256,
        log_interval=100,
        save_interval=5000,
        keep_period=10_000,
        num_workers=0,  # Important: RLDS DataLoader requires num_workers=0, handles multi-processing internally
    ),
    TrainConfig(
        # This config is for fine-tuning pi05-DROID on a custom (smaller) DROID dataset.
        # Here, we use LeRobot data format (like for all other fine-tuning examples)
        # To convert your custom DROID dataset (<10s of hours) to LeRobot format, see examples/droid/convert_droid_data_to_lerobot.py
        name="pi05_droid_finetune",
        model=pi0_config.Pi0Config(
            pi05=True,
            action_dim=32,  # pi05 is trained with 32-dim actions
            action_horizon=16,
        ),
        data=LeRobotDROIDDataConfig(
            # Replace with your custom DROID LeRobot dataset repo id.
            repo_id="your_hf_username/my_droid_dataset",
            base_config=DataConfig(prompt_from_task=True),
            assets=AssetsConfig(
                # Important: reuse the original DROID norm stats during fine-tuning!
                assets_dir="gs://openpi-assets/checkpoints/pi05_droid/assets",
                asset_id="droid",
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_droid/params"),
        num_train_steps=20_000,
        batch_size=32,
    ),
    #
    # ALOHA Sim configs. This config is used to demonstrate how to train on a simple simulated environment.
    #
    TrainConfig(
        name="pi0_aloha_sim",
        model=pi0_config.Pi0Config(),
        data=LeRobotAlohaDataConfig(
            repo_id="lerobot/aloha_sim_transfer_cube_human",
            default_prompt="Transfer cube",
            use_delta_joint_actions=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi0_base/params"),
        num_train_steps=20_000,
    ),
    #
    # Debugging configs.
    #
    TrainConfig(
        name="debug",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        save_interval=100,
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_restore",
        data=FakeDataConfig(),
        batch_size=2,
        model=pi0_config.Pi0Config(paligemma_variant="dummy", action_expert_variant="dummy"),
        weight_loader=weight_loaders.CheckpointWeightLoader("./checkpoints/debug/debug/9/params"),
        overwrite=True,
        exp_name="debug",
        num_train_steps=10,
        wandb_enabled=False,
    ),
    TrainConfig(
        name="debug_pi05",
        model=pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy"),
        data=FakeDataConfig(),
        batch_size=2,
        num_train_steps=10,
        overwrite=True,
        exp_name="debug_pi05",
        wandb_enabled=False,
    ),
    # RoboArena & PolaRiS configs.
    *roboarena_config.get_roboarena_configs(),
    *polaris_config.get_polaris_configs(),
]

if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]
