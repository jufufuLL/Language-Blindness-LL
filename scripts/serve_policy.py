import dataclasses
import enum
import logging
import socket

import tyro

from openpi.models import anchoring
from openpi.models import pi0_config
from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_policy_server
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class IgarArgs:
    """Inference-time IGAR intervention (train-free baseline).

    Enable it on top of *any* checkpoint to obtain the IGAR comparison arm::

        python scripts/serve_policy.py --igar.enabled \\
            policy:checkpoint --policy.config=pi05_llbot --policy.dir=...

    IGAR does not add parameters, so it can be toggled without retraining.
    """

    enabled: bool = False
    # Number of bottom transformer layers to intervene on.
    layers: int = 16
    rho: float = 0.4
    alpha: float = 0.01
    p: float = 0.6
    tau: float = 2.0
    tau_mode: str = "relative"
    gamma: float = 3.0
    top_k: int = 5
    sink_source: str = "key_norm"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Inference-time IGAR attention recalibration (train-free baseline).
    igar: IgarArgs = dataclasses.field(default_factory=IgarArgs)

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def _with_igar(train_config: _config.TrainConfig, igar_args: IgarArgs) -> _config.TrainConfig:
    """Return a copy of ``train_config`` with IGAR switched on."""
    if not igar_args.enabled:
        return train_config
    model_config = train_config.model
    if not isinstance(model_config, pi0_config.Pi0Config):
        raise ValueError("IGAR is only implemented for Pi0/Pi0.5 checkpoints.")
    igar = anchoring.IgarConfig(
        enabled=True,
        layers=igar_args.layers,
        rho=igar_args.rho,
        alpha=igar_args.alpha,
        p=igar_args.p,
        tau=igar_args.tau,
        tau_mode=igar_args.tau_mode,  # type: ignore[arg-type]
        gamma=igar_args.gamma,
        top_k=igar_args.top_k,
        sink_source=igar_args.sink_source,  # type: ignore[arg-type]
    )
    return dataclasses.replace(train_config, model=dataclasses.replace(model_config, igar=igar))


def create_policy(args: Args) -> _policy.Policy:
    """Create a policy from the given arguments."""
    match args.policy:
        case Checkpoint():
            train_config = _with_igar(_config.get_config(args.policy.config), args.igar)
            return _policy_config.create_trained_policy(
                train_config, args.policy.dir, default_prompt=args.default_prompt
            )
        case Default():
            if args.igar.enabled:
                raise ValueError("IGAR requires an explicit checkpoint policy (policy:checkpoint).")
            return create_default_policy(args.env, default_prompt=args.default_prompt)


def main(args: Args) -> None:
    policy = create_policy(args)
    policy_metadata = policy.metadata

    # Record the policy's behavior.
    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
