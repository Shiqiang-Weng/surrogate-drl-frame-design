from __future__ import annotations

import copy
import multiprocessing as mp
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from ..action.design_space import ACTION_DIM, MAX_DISCRETE_ACTIONS
from ..environment.masked_discrete_env import GraphPaddingSpec, MaskedDiscreteSizingCasePoolEnv
from ..reward.config import RewardConfig
from ..state_encoder.struct_graph_encoder import GroupConditionedMaskableMultiInputActorCriticPolicy
from ..surrogate.structgnn import StructGNNSurrogate


ObservationPayload = dict[str, np.ndarray]


@dataclass(frozen=True)
class DistributedRolloutWorkerConfig:
    worker_id: int
    device: str
    num_envs: int
    case_ids: tuple[int, ...]
    dataset_root: str | None
    dataset_prefix: str | None
    padding_spec: GraphPaddingSpec
    seed: int
    sampling_mode: str
    reward_config: dict[str, Any]
    reference_initial_sizing: Mapping[str, Any] | None
    initial_sizing_mode: str
    policy_kwargs: dict[str, Any]
    learning_rate: float
    n_steps: int
    batch_size: int
    n_epochs: int
    gamma: float
    gae_lambda: float
    ent_coef: float
    clip_range: float
    vf_coef: float
    max_grad_norm: float
    target_kl: float | None
    monitor_path: str | None = None


@dataclass
class _WorkerRolloutPayload:
    worker_id: int
    num_envs: int
    steps: list[dict[str, Any]]
    last_observation: ObservationPayload
    last_episode_starts: np.ndarray
    last_values: np.ndarray
    episode_infos: list[dict[str, Any]]
    episode_successes: list[float]
    rollout_seconds: float


class _StaticMaskedDiscreteSizingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, padding_spec: GraphPaddingSpec) -> None:
        super().__init__()
        self.padding_spec = padding_spec
        float_max = np.finfo(np.float32).max
        self.action_space = spaces.Discrete(MAX_DISCRETE_ACTIONS)
        self.observation_space = spaces.Dict(
            {
                "node_features": spaces.Box(
                    low=-float_max,
                    high=float_max,
                    shape=(int(padding_spec.max_nodes), int(padding_spec.node_feature_dim)),
                    dtype=np.float32,
                ),
                "edge_features": spaces.Box(
                    low=-float_max,
                    high=float_max,
                    shape=(int(padding_spec.max_edges), int(padding_spec.edge_feature_dim)),
                    dtype=np.float32,
                ),
                "decision_features": spaces.Box(
                    low=-1.0,
                    high=1.0,
                    shape=(int(padding_spec.decision_feature_dim),),
                    dtype=np.float32,
                ),
                "edge_index": spaces.Box(
                    low=-1,
                    high=max(int(padding_spec.max_nodes) - 1, 0),
                    shape=(2, int(padding_spec.max_edges)),
                    dtype=np.int64,
                ),
                "edge_group_ids": spaces.Box(
                    low=-1,
                    high=max(ACTION_DIM - 1, 0),
                    shape=(int(padding_spec.max_edges),),
                    dtype=np.int64,
                ),
                "node_mask": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(int(padding_spec.max_nodes),),
                    dtype=np.float32,
                ),
                "edge_mask": spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(int(padding_spec.max_edges),),
                    dtype=np.float32,
                ),
            },
        )

    def _zero_observation(self) -> ObservationPayload:
        return {
            "node_features": np.zeros(
                (int(self.padding_spec.max_nodes), int(self.padding_spec.node_feature_dim)),
                dtype=np.float32,
            ),
            "edge_features": np.zeros(
                (int(self.padding_spec.max_edges), int(self.padding_spec.edge_feature_dim)),
                dtype=np.float32,
            ),
            "decision_features": np.zeros((int(self.padding_spec.decision_feature_dim),), dtype=np.float32),
            "edge_index": np.full((2, int(self.padding_spec.max_edges)), fill_value=-1, dtype=np.int64),
            "edge_group_ids": np.full((int(self.padding_spec.max_edges),), fill_value=-1, dtype=np.int64),
            "node_mask": np.zeros((int(self.padding_spec.max_nodes),), dtype=np.float32),
            "edge_mask": np.zeros((int(self.padding_spec.max_edges),), dtype=np.float32),
        }

    def action_masks(self) -> np.ndarray:
        return np.ones((self.action_space.n,), dtype=bool)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[ObservationPayload, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        return self._zero_observation(), {}

    def step(self, action: int) -> tuple[ObservationPayload, float, bool, bool, dict[str, Any]]:
        del action
        return self._zero_observation(), 0.0, True, False, {}


def build_rollout_proxy_vec_env(
    *,
    padding_spec: GraphPaddingSpec,
    num_envs: int,
) -> DummyVecEnv:
    resolved_num_envs = int(num_envs)
    if resolved_num_envs <= 0:
        raise ValueError("num_envs must be > 0.")
    return DummyVecEnv(
        [_build_static_env_factory(padding_spec=padding_spec) for _ in range(resolved_num_envs)],
    )


def _build_static_env_factory(*, padding_spec: GraphPaddingSpec):
    def _factory() -> _StaticMaskedDiscreteSizingEnv:
        return _StaticMaskedDiscreteSizingEnv(padding_spec=padding_spec)

    return _factory


def _split_num_envs(num_envs: int, num_workers: int) -> tuple[int, ...]:
    resolved_num_envs = int(num_envs)
    resolved_num_workers = int(num_workers)
    if resolved_num_envs <= 0:
        raise ValueError("num_envs must be > 0.")
    if resolved_num_workers <= 0:
        raise ValueError("num_workers must be > 0.")
    if resolved_num_envs < resolved_num_workers:
        raise ValueError(
            f"num_envs ({resolved_num_envs}) must be >= the number of rollout workers ({resolved_num_workers}).",
        )
    base = resolved_num_envs // resolved_num_workers
    remainder = resolved_num_envs % resolved_num_workers
    return tuple(base + (1 if worker_index < remainder else 0) for worker_index in range(resolved_num_workers))


def build_distributed_rollout_worker_configs(
    *,
    rollout_devices: Sequence[str],
    num_envs: int,
    case_ids: Sequence[int],
    dataset_root: str | Path | None,
    dataset_prefix: str | None,
    padding_spec: GraphPaddingSpec,
    seed: int,
    sampling_mode: str,
    reward_config: RewardConfig,
    reference_initial_sizing: Mapping[str, Any] | None,
    initial_sizing_mode: str,
    policy_kwargs: dict[str, Any],
    learning_rate: float,
    n_steps: int,
    batch_size: int,
    n_epochs: int,
    gamma: float,
    gae_lambda: float,
    ent_coef: float,
    clip_range: float,
    vf_coef: float,
    max_grad_norm: float,
    target_kl: float | None,
    monitor_dir: Path | None = None,
) -> tuple[DistributedRolloutWorkerConfig, ...]:
    resolved_devices = tuple(str(device).strip() for device in rollout_devices if str(device).strip())
    if len(resolved_devices) == 0:
        return ()
    env_splits = _split_num_envs(num_envs=int(num_envs), num_workers=len(resolved_devices))
    reward_payload = reward_config.as_dict()
    resolved_case_ids = tuple(int(case_id) for case_id in case_ids)
    resolved_dataset_root = str(dataset_root) if dataset_root is not None else None
    resolved_dataset_prefix = str(dataset_prefix).strip() if dataset_prefix is not None else None
    worker_configs: list[DistributedRolloutWorkerConfig] = []
    for worker_id, (device, worker_envs) in enumerate(zip(resolved_devices, env_splits, strict=True)):
        monitor_path = None
        if monitor_dir is not None:
            monitor_dir.mkdir(parents=True, exist_ok=True)
            monitor_path = str((monitor_dir / f"worker_{worker_id:02d}_monitor.csv").resolve())
        worker_configs.append(
            DistributedRolloutWorkerConfig(
                worker_id=int(worker_id),
                device=str(device),
                num_envs=int(worker_envs),
                case_ids=resolved_case_ids,
                dataset_root=resolved_dataset_root,
                dataset_prefix=resolved_dataset_prefix,
                padding_spec=padding_spec,
                seed=int(seed),
                sampling_mode=str(sampling_mode),
                reward_config=reward_payload,
                reference_initial_sizing=copy.deepcopy(reference_initial_sizing),
                initial_sizing_mode=str(initial_sizing_mode),
                policy_kwargs=copy.deepcopy(policy_kwargs),
                learning_rate=float(learning_rate),
                n_steps=int(n_steps),
                batch_size=int(batch_size),
                n_epochs=int(n_epochs),
                gamma=float(gamma),
                gae_lambda=float(gae_lambda),
                ent_coef=float(ent_coef),
                clip_range=float(clip_range),
                vf_coef=float(vf_coef),
                max_grad_norm=float(max_grad_norm),
                target_kl=float(target_kl) if target_kl is not None else None,
                monitor_path=monitor_path,
            ),
        )
    return tuple(worker_configs)


def _make_surrogate(
    device: str,
    *,
    dataset_root: str | Path | None = None,
    dataset_prefix: str | None = None,
) -> StructGNNSurrogate:
    surrogate_kwargs: dict[str, Any] = {"device": device}
    if dataset_root is not None:
        surrogate_kwargs["dataset_root"] = dataset_root
    if dataset_prefix:
        surrogate_kwargs["dataset_prefix"] = dataset_prefix
    return StructGNNSurrogate(**surrogate_kwargs)


def _build_real_env_factory(config: DistributedRolloutWorkerConfig, rank: int):
    worker_seed = int(config.seed) + int(config.worker_id) * 10_000 + int(rank)
    reward_config = RewardConfig(**config.reward_config)

    def _factory() -> MaskedDiscreteSizingCasePoolEnv:
        env = MaskedDiscreteSizingCasePoolEnv(
            case_ids=config.case_ids,
            surrogate=_make_surrogate(
                device=config.device,
                dataset_root=config.dataset_root,
                dataset_prefix=config.dataset_prefix,
            ),
            reward_config=reward_config,
            reference_initial_sizing=config.reference_initial_sizing,
            padding_spec=config.padding_spec,
            sampling_mode=config.sampling_mode,
            initial_sizing_mode=config.initial_sizing_mode,
        )
        env.reset(seed=worker_seed)
        return env

    return _factory


def _build_worker_vec_env(config: DistributedRolloutWorkerConfig):
    vec_env = DummyVecEnv(
        [_build_real_env_factory(config, rank) for rank in range(int(config.num_envs))],
    )
    if config.monitor_path is not None:
        return VecMonitor(vec_env, filename=str(config.monitor_path))
    return VecMonitor(vec_env)


def _build_worker_model(config: DistributedRolloutWorkerConfig) -> tuple[MaskablePPO, Any]:
    vec_env = _build_worker_vec_env(config)
    model = MaskablePPO(
        policy=GroupConditionedMaskableMultiInputActorCriticPolicy,
        env=vec_env,
        learning_rate=float(config.learning_rate),
        n_steps=int(config.n_steps),
        batch_size=int(config.batch_size),
        n_epochs=int(config.n_epochs),
        gamma=float(config.gamma),
        ent_coef=float(config.ent_coef),
        clip_range=float(config.clip_range),
        gae_lambda=float(config.gae_lambda),
        vf_coef=float(config.vf_coef),
        max_grad_norm=float(config.max_grad_norm),
        target_kl=float(config.target_kl) if config.target_kl is not None else None,
        seed=int(config.seed) + int(config.worker_id),
        device=str(config.device),
        verbose=0,
        policy_kwargs=config.policy_kwargs,
    )
    model._last_obs = vec_env.reset()
    model._last_episode_starts = np.ones((vec_env.num_envs,), dtype=bool)
    return model, vec_env


def _clone_observation(observation: Mapping[str, np.ndarray]) -> ObservationPayload:
    return {key: np.array(value, copy=True) for key, value in observation.items()}


def _policy_state_dict_to_cpu(model: MaskablePPO) -> dict[str, th.Tensor]:
    return {
        key: tensor.detach().cpu().clone()
        for key, tensor in model.policy.state_dict().items()
    }


def _collect_rollout_payload(
    *,
    model: MaskablePPO,
    env,
    n_rollout_steps: int,
    worker_id: int,
) -> _WorkerRolloutPayload:
    model.policy.set_training_mode(False)
    step_payloads: list[dict[str, Any]] = []
    episode_infos: list[dict[str, Any]] = []
    episode_successes: list[float] = []
    rollout_start = time.perf_counter()

    for _ in range(int(n_rollout_steps)):
        action_masks = get_action_masks(env)
        with th.no_grad():
            obs_tensor = obs_as_tensor(model._last_obs, model.device)  # type: ignore[arg-type]
            actions, values, log_probs = model.policy(obs_tensor, action_masks=action_masks)
        actions_np = actions.detach().cpu().numpy()
        new_obs, rewards, dones, infos = env.step(actions_np)
        rewards_array = np.asarray(rewards, dtype=np.float32).copy()
        actions_for_buffer = np.asarray(actions_np)
        if isinstance(model.action_space, spaces.Discrete):
            actions_for_buffer = actions_for_buffer.reshape(-1, 1)

        for env_index, done in enumerate(dones):
            if (
                done
                and infos[env_index].get("terminal_observation") is not None
                and infos[env_index].get("TimeLimit.truncated", False)
            ):
                terminal_obs = model.policy.obs_to_tensor(infos[env_index]["terminal_observation"])[0]
                with th.no_grad():
                    terminal_value = model.policy.predict_values(terminal_obs)[0]
                rewards_array[env_index] += float(model.gamma * float(terminal_value.detach().cpu().item()))
            if done and "episode" in infos[env_index]:
                episode_infos.append(dict(infos[env_index]["episode"]))
            if done and "is_success" in infos[env_index]:
                episode_successes.append(float(infos[env_index]["is_success"]))

        step_payloads.append(
            {
                "observations": _clone_observation(model._last_obs),  # type: ignore[arg-type]
                "actions": np.array(actions_for_buffer, copy=True),
                "rewards": np.array(rewards_array, copy=True),
                "episode_starts": np.array(model._last_episode_starts, copy=True),
                "values": values.detach().cpu().numpy().reshape(-1).copy(),
                "log_probs": log_probs.detach().cpu().numpy().reshape(-1).copy(),
                "action_masks": np.array(action_masks, copy=True),
            },
        )

        model._last_obs = _clone_observation(new_obs)
        model._last_episode_starts = np.asarray(dones, dtype=bool).copy()
        model.num_timesteps += int(env.num_envs)

    with th.no_grad():
        last_values = model.policy.predict_values(obs_as_tensor(model._last_obs, model.device))  # type: ignore[arg-type]

    return _WorkerRolloutPayload(
        worker_id=int(worker_id),
        num_envs=int(env.num_envs),
        steps=step_payloads,
        last_observation=_clone_observation(model._last_obs),  # type: ignore[arg-type]
        last_episode_starts=np.array(model._last_episode_starts, copy=True),
        last_values=last_values.detach().cpu().numpy().reshape(-1).copy(),
        episode_infos=episode_infos,
        episode_successes=episode_successes,
        rollout_seconds=float(time.perf_counter() - rollout_start),
    )


def _worker_main(connection, config: DistributedRolloutWorkerConfig) -> None:
    model = None
    vec_env = None
    try:
        model, vec_env = _build_worker_model(config)
        while True:
            command = connection.recv()
            command_name = str(command.get("command"))
            if command_name == "close":
                return
            if command_name != "collect":
                raise ValueError(f"Unsupported worker command: {command_name}")

            policy_state_dict = command.get("policy_state_dict")
            if not isinstance(policy_state_dict, dict):
                raise TypeError("policy_state_dict must be a state-dict mapping.")
            model.policy.load_state_dict(policy_state_dict, strict=True)
            payload = _collect_rollout_payload(
                model=model,
                env=vec_env,
                n_rollout_steps=int(config.n_steps),
                worker_id=int(config.worker_id),
            )
            connection.send({"type": "rollout", "payload": payload})
    except BaseException:
        connection.send(
            {
                "type": "error",
                "worker_id": int(config.worker_id),
                "traceback": traceback.format_exc(),
            },
        )
    finally:
        if vec_env is not None:
            vec_env.close()
        connection.close()


def _concat_observations(observations: Sequence[ObservationPayload]) -> ObservationPayload:
    if len(observations) == 0:
        raise ValueError("observations must not be empty.")
    keys = tuple(observations[0].keys())
    return {
        key: np.concatenate([np.asarray(observation[key]) for observation in observations], axis=0)
        for key in keys
    }


def _aggregate_rollouts(
    *,
    model: MaskablePPO,
    rollout_payloads: Sequence[_WorkerRolloutPayload],
) -> None:
    if len(rollout_payloads) == 0:
        raise ValueError("rollout_payloads must not be empty.")
    rollout_length = len(rollout_payloads[0].steps)
    if rollout_length <= 0:
        raise ValueError("rollout_payloads must contain at least one rollout step.")

    model.rollout_buffer.reset()
    for step_index in range(rollout_length):
        step_batches = [payload.steps[step_index] for payload in rollout_payloads]
        observations = _concat_observations([batch["observations"] for batch in step_batches])
        actions = np.concatenate([np.asarray(batch["actions"]) for batch in step_batches], axis=0)
        rewards = np.concatenate([np.asarray(batch["rewards"]) for batch in step_batches], axis=0)
        episode_starts = np.concatenate([np.asarray(batch["episode_starts"]) for batch in step_batches], axis=0)
        values = np.concatenate([np.asarray(batch["values"]) for batch in step_batches], axis=0)
        log_probs = np.concatenate([np.asarray(batch["log_probs"]) for batch in step_batches], axis=0)
        action_masks = np.concatenate([np.asarray(batch["action_masks"]) for batch in step_batches], axis=0)
        model.rollout_buffer.add(
            observations,
            actions,
            rewards,
            episode_starts,
            th.as_tensor(values, device=model.device),
            th.as_tensor(log_probs, device=model.device),
            action_masks=action_masks,
        )

    model._last_obs = _concat_observations([payload.last_observation for payload in rollout_payloads])
    model._last_episode_starts = np.concatenate(
        [np.asarray(payload.last_episode_starts) for payload in rollout_payloads],
        axis=0,
    )
    last_values = np.concatenate([np.asarray(payload.last_values) for payload in rollout_payloads], axis=0)
    model.rollout_buffer.compute_returns_and_advantage(
        last_values=th.as_tensor(last_values, device=model.device),
        dones=np.asarray(model._last_episode_starts, dtype=bool),
    )

    if model.ep_info_buffer is not None:
        for payload in rollout_payloads:
            model.ep_info_buffer.extend(payload.episode_infos)
    if model.ep_success_buffer is not None:
        for payload in rollout_payloads:
            model.ep_success_buffer.extend(payload.episode_successes)


def _start_workers(
    worker_configs: Sequence[DistributedRolloutWorkerConfig],
) -> tuple[mp.context.BaseContext, list[Any], list[Any]]:
    context = mp.get_context("spawn")
    parent_connections: list[Any] = []
    processes: list[Any] = []
    for config in worker_configs:
        parent_conn, child_conn = context.Pipe()
        process = context.Process(
            target=_worker_main,
            args=(child_conn, config),
            daemon=True,
        )
        process.start()
        child_conn.close()
        parent_connections.append(parent_conn)
        processes.append(process)
    return context, parent_connections, processes


def _close_workers(parent_connections: Sequence[Any], processes: Sequence[Any]) -> None:
    for connection in parent_connections:
        try:
            connection.send({"command": "close"})
        except (BrokenPipeError, EOFError, OSError):
            pass
    for connection in parent_connections:
        try:
            connection.close()
        except OSError:
            pass
    for process in processes:
        process.join(timeout=5.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2.0)


def distributed_maskable_ppo_learn(
    *,
    model: MaskablePPO,
    worker_configs: Sequence[DistributedRolloutWorkerConfig],
    total_timesteps: int,
    callback: BaseCallback | None = None,
    log_interval: int = 1,
    reset_num_timesteps: bool = True,
    tb_log_name: str = "MaskablePPO",
) -> MaskablePPO:
    resolved_worker_configs = tuple(worker_configs)
    if len(resolved_worker_configs) < 2:
        raise ValueError("distributed_maskable_ppo_learn requires at least two rollout workers.")

    total_timesteps, callback = model._setup_learn(
        int(total_timesteps),
        callback,
        bool(reset_num_timesteps),
        str(tb_log_name),
        False,
    )
    callback.on_training_start(locals(), globals())

    _, parent_connections, processes = _start_workers(resolved_worker_configs)
    iteration = 0
    aggregate_envs = int(sum(config.num_envs for config in resolved_worker_configs))
    try:
        while model.num_timesteps < total_timesteps:
            callback.on_rollout_start()
            collector_start = time.perf_counter()
            policy_state_dict = _policy_state_dict_to_cpu(model)
            for connection in parent_connections:
                connection.send(
                    {
                        "command": "collect",
                        "policy_state_dict": policy_state_dict,
                    },
                )

            rollout_payloads: list[_WorkerRolloutPayload] = []
            for connection in parent_connections:
                try:
                    message = connection.recv()
                except EOFError as err:
                    raise RuntimeError("A distributed rollout worker exited before sending its rollout payload.") from err
                if str(message.get("type")) == "error":
                    raise RuntimeError(
                        f"Distributed rollout worker {message.get('worker_id')} failed:\n{message.get('traceback', '')}",
                    )
                rollout_payloads.append(message["payload"])

            collector_seconds = float(time.perf_counter() - collector_start)
            _aggregate_rollouts(model=model, rollout_payloads=rollout_payloads)
            model.num_timesteps += int(model.n_steps) * aggregate_envs
            model.logger.record("distributed/worker_count", int(len(resolved_worker_configs)))
            model.logger.record("distributed/rollout_envs", int(aggregate_envs))
            model.logger.record("distributed/collector_seconds", collector_seconds)
            model.logger.record(
                "distributed/worker_rollout_seconds_max",
                float(max(payload.rollout_seconds for payload in rollout_payloads)),
            )
            model.logger.record(
                "distributed/rollout_batch_size",
                int(int(model.n_steps) * int(aggregate_envs)),
            )

            callback.update_locals(
                {
                    "distributed_rollout_payloads": rollout_payloads,
                    "n_steps": int(model.n_steps),
                },
            )
            continue_training = callback.on_step()
            callback.on_rollout_end()
            if not continue_training:
                break

            iteration += 1
            model._update_current_progress_remaining(model.num_timesteps, total_timesteps)
            if log_interval is not None and iteration % int(log_interval) == 0:
                model.dump_logs(iteration)

            update_start = time.perf_counter()
            model.train()
            model.logger.record("distributed/update_seconds", float(time.perf_counter() - update_start))
    finally:
        _close_workers(parent_connections, processes)
        callback.on_training_end()

    return model
