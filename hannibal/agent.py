"""StarAgent, the network Hannibal plays with, and its PPO training.

Each step the observation (map image, resources, entity tokens) is encoded, fused and
run through an LSTM and an MLP trunk. Four heads read the result: a factorized action
head (action type, then action), a pointer that picks the target entity, a Gaussian
head for the action's continuous parameters, and the critic. Scaffold, the base
class, turns the chosen action into game commands and computes the reward.
"""

from dataclasses import dataclass
from itertools import chain

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sc2.data import Result
from torch.amp import GradScaler, autocast

from hannibal.networks import (
    MLP,
    EntityEncoder,
    FactorizedActionHead,
    ImageFeatureExtractor,
    ParameterHead,
    TargetPointerHead,
)
from hannibal.rollout import RolloutBuffer, RunningMeanStd
from hannibal.scaffold import (
    ACTION_IDS,
    ACTION_LOCAL_INDEX,
    ACTION_TYPE_FOR_ACTION,
    ACTION_TYPE_NAMES,
    ACTIONS_BY_TYPE,
    ATTACK_TARGET_ACTIONS,
    ENTITY_BUDGETS,
    ENTITY_GROUP_ENEMY_STRUCTURE,
    ENTITY_GROUP_ENEMY_UNIT,
    ENTITY_GROUP_OWN_STRUCTURE,
    ENTITY_X_COLUMN,
    ENTITY_Y_COLUMN,
    N_ACTION_PARAMS,
    N_ENTITY_FEATURES,
    N_UNIT_TYPES,
    RETREAT_TARGET_ACTIONS,
    Scaffold,
)

# Bump when the network's shape or inputs change. Checkpoints from another
# architecture cannot be loaded; train.py keeps each architecture's runs apart.
ARCH_VERSION = 4   # 4: SiLU trunk, reward and PPO reworked (3: one action per unit)

# Continuous params the policy outputs: quantity and aggression. The attack/retreat
# position (execution params 2-3) comes from the target pointer instead.
N_POLICY_PARAMS = 2

# Modules saved in a checkpoint, by checkpoint key.
@dataclass
class _LearnerCounters:
    ppo_updates_total: int = 0
    warmup_completed: bool = False


# What StarAgent.share_learner shares besides the CHECKPOINT_MODULES.
_LEARNER_ATTRIBUTES = (
    "params", "optimizer", "scheduler", "scaler", "return_rms", "_learner", "_base_lr",
    "lr_warmup_steps", "lr_schedule",
)

CHECKPOINT_MODULES = (
    "image_extractor", "resource_extractor", "entity_extractor", "fusion_norm", "lstm",
    "mlp", "factorized_action_head", "target_head", "param_head", "critic",
)

# PPO statistics that are totals or settings, not per-update measurements: a round
# reports their latest value instead of their mean (see StarAgent.pop_stats).
LATEST_VALUE_STATS = frozenset({
    "ppo/updates_total", "ppo/updates_in_episode", "ppo/learning_rate",
})

# The reward of a game's result, added to its last step and never scaled by the stage's
# shaping_scale. It outweighs all of the shaping a game can earn (Scaffold's weights add
# up to 4.75). A game that reaches its time limit ends in a tie, which counts almost as
# a loss: running out the clock is no way out of a lost game.
WIN_REWARD = 10.0
LOSS_REWARD = -10.0
TIE_REWARD = -8.0


class StarAgent(Scaffold):
    def __init__(self,
                name = "StarAgent",
                lr = 3e-4,
                n_layers = 2,
                image_channels = (32, 64, 64),
                image_dim = 256,
                resource_dim = 128,
                entity_dim = 256,
                hidden_size = 512,
                n_lstm_layers = 1,
                n_transformer_layers = 2,
                n_critic_layers = 2,
                critic_hidden_size = 512,
                n_heads = 4,
                transformer_hidden_size = 128,
                lstm_hidden_size = 512,
                rollout_size = 2048,
                minibatch_size = 256,
                seq_len = 64,
                entity_budgets = ENTITY_BUDGETS,
                reward_weights = None,
                train_mode = True,
                use_critic: bool = True,
                min_attack_supply: float = 16.0,
                min_attack_units: int = 12,
                attack_defend_radius: float = 30.0,
                normalize_returns = True,
                device = 'cuda' if torch.cuda.is_available() else 'cpu',
                buffer_device = 'cuda' if torch.cuda.is_available() else 'cpu',
                compile_model: bool = False,
                compile_backend: str = "inductor",
                compile_mode: str = "default",
                compile_dynamic: bool = True,
                compile_on_cpu: bool = False,
                ent_coef: float = 0.05,
                vf_coef: float = 0.5,
                clip_range_vf: float | None = 0.2,
                normalize_advantage: bool = True,
                target_kl: float | None = 0.03,
                gamma: float = 0.999,
                lam: float = 0.99,
                clip_range: float = 0.2,
                max_grad_norm: float = 0.5,
                lr_schedule: str | None = "constant",
                lr_total_updates: int = 12000,
                lr_warmup_steps: int = 0,
                precision: str = "bf16",
                entropy_target: float | None = None,
                param_supervised_coef: float = 0.1,
                ppo_epochs: int = 3,
                enable_coords: bool = True,
                log_level = 0):
        super().__init__(
            entity_budgets,
            reward_weights,
            log_level,
            min_attack_supply=min_attack_supply,
            min_attack_units=min_attack_units,
            attack_defend_radius=attack_defend_radius,
        )

        self.name = name
        self.n_layers = n_layers
        self.hidden_size = hidden_size
        self.n_lstm_layers = n_lstm_layers
        self.n_transformer_layers = n_transformer_layers
        self.n_heads = n_heads
        self.transformer_hidden_size = transformer_hidden_size
        self.lstm_hidden_size = lstm_hidden_size
        self.fusion_dim = image_dim + resource_dim + entity_dim
        self.device = device
        print(f"Using device: {self.device}")
        # Mixed precision in bfloat16, which has fp32's range: fp16 overflowed in the PPO
        # update and needed a loss scale that kept collapsing. "fp32" turns it off.
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be 'bf16' or 'fp32', not {precision!r}")
        self.use_amp = (
            precision == "bf16" and self.device.startswith("cuda") and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        self.buffer_device = buffer_device
        self.compile_model = bool(compile_model)
        self.compile_backend = compile_backend
        self.compile_mode = compile_mode
        self.compile_dynamic = compile_dynamic
        self.compile_on_cpu = compile_on_cpu
        self._compile_warned = False
        # Filled during games and read once a round by the trainer: see pop_stats().
        self._update_stats: list[dict[str, float]] = []
        self._episode_stats: dict[str, float] = {}
        self._episode_reward_sum = 0.0
        self._episode_reward_count = 0
        # (action, succeeded) of the last step, whose reward the next observation settles.
        self._last_action: tuple[int, bool] | None = None
        self.scaler = GradScaler(self.device, enabled=False)   # bfloat16 needs no loss scale
        self._learner = _LearnerCounters()   # shared with actors: see share_learner()
        self._ppo_updates_in_episode = 0
        self.use_critic = bool(use_critic)
        self.normalize_returns = normalize_returns
        self.return_rms = RunningMeanStd()
        self.gamma = gamma
        self._gamma_base = gamma        # what apply_curriculum(gamma=None) returns to
        self.lam = lam
        self.clip_range = clip_range
        self.max_grad_norm = max_grad_norm
        self.ppo_update_epochs = ppo_epochs
        self.lr_schedule = lr_schedule
        self.lr_total_updates = int(lr_total_updates)
        self.lr_warmup_steps = lr_warmup_steps
        self.entropy_target = entropy_target
        self._entropy_target_base = entropy_target
        self._use_return_normalization = normalize_returns
        self.ent_coef = ent_coef
        self._ent_coef_adaptive = ent_coef
        self._ent_coef_base = ent_coef
        self.vf_coef = vf_coef
        self.clip_range_vf = clip_range_vf
        self.normalize_advantage = normalize_advantage
        self.target_kl = target_kl
        self.param_supervised_coef = param_supervised_coef
        self.enable_coords = bool(enable_coords)
        # Per-stage curriculum settings; train.py sets them with apply_curriculum().
        self.shaping_scale = 1.0
        self._locked_actions = torch.zeros(0, dtype=torch.long)

        self.rollout_buffer = RolloutBuffer(device=buffer_device)
        self.rollout_buffer.reset()
        self.rollout_size = rollout_size
        self.minibatch_size = minibatch_size
        self.seq_len = seq_len
        assert self.seq_len <= self.minibatch_size, "seq_len must be less than or equal to minibatch_size"
        assert self.rollout_size % self.minibatch_size == 0, "rollout_size must be divisible by minibatch_size"
        # Observation encoders. Their outputs are concatenated, normalized and fed to
        # the LSTM; the entity tokens are also used by the target pointer.
        self.image_extractor = ImageFeatureExtractor(
            in_channels=self.observation_space[0][0],
            channels=tuple(image_channels),
            out_dim=image_dim,
            input_size=self.observation_space[0][1],
        )
        self.resource_extractor = MLP(
            input_dim=self.observation_space[1],
            hidden_dim=resource_dim,
            output_dim=resource_dim,
            n_layers=n_layers,
            layer_norm=True,
            init_orthogonal=True,
        )
        self.entity_extractor = EntityEncoder(
            n_unit_types=N_UNIT_TYPES,
            n_numeric=N_ENTITY_FEATURES - 2,   # minus the type and group columns
            d_model=transformer_hidden_size,
            n_heads=n_heads,
            n_layers=n_transformer_layers,
            out_dim=entity_dim,
            max_tokens=max(self.entity_budgets),
        )
        self.fusion_norm = nn.LayerNorm(self.fusion_dim)

        self.lstm = nn.LSTM(
            input_size=self.fusion_dim,
            hidden_size=lstm_hidden_size,
            num_layers=n_lstm_layers,
            batch_first=True,
        )

        # Shallow, normalized heads: an 8-layer plain ReLU stack erased the
        # observation (identical action probabilities for every state at init).
        self.mlp = MLP(
            input_dim=lstm_hidden_size,
            hidden_dim=hidden_size,
            output_dim=hidden_size,
            n_layers=n_layers,
            layer_norm=True,
            init_orthogonal=True,
        )
        self.critic = MLP(
            input_dim=lstm_hidden_size,
            hidden_dim=critic_hidden_size,
            output_dim=1,
            n_layers=n_critic_layers,
            layer_norm=True,
            init_orthogonal=True,
        )
        self.param_head = ParameterHead(
            input_dim=hidden_size,
            n_params=N_POLICY_PARAMS,
            hidden_dim=128,
        )
        self.action_type_sizes = [len(ACTIONS_BY_TYPE[idx]) for idx in range(len(ACTION_TYPE_NAMES))]
        self.factorized_action_head = FactorizedActionHead(
            input_dim=hidden_size,
            action_type_sizes=self.action_type_sizes,
        )
        self.target_head = TargetPointerHead(
            state_dim=hidden_size,
            token_dim=transformer_hidden_size,
        )
        self.train_mode = train_mode
        modules = [
            self.image_extractor,
            self.resource_extractor,
            self.entity_extractor,
            self.fusion_norm,
            self.lstm,
            self.mlp,
            self.factorized_action_head,
            self.target_head,
            self.param_head,
        ]
        if self.use_critic:
            modules.insert(-1, self.critic)
        for module in modules:
            module.to(self.device)
            module.train(self.train_mode)
        if not self.use_critic:
            self.critic.to(self.device)
            self.critic.eval()
        self._maybe_compile_modules()
        self.params = list(chain(
            self.image_extractor.parameters(),
            self.resource_extractor.parameters(),
            self.entity_extractor.parameters(),
            self.fusion_norm.parameters(),
            self.lstm.parameters(),
            self.mlp.parameters(),
            self.factorized_action_head.parameters(),
            self.target_head.parameters(),
            self.param_head.parameters(),
        ))
        if self.use_critic:
            self.params.extend(self.critic.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=lr)
        self._base_lr = lr
        # The LR schedule counts PPO updates, about 4 a game; lr_total_updates should cover
        # the whole run. "constant" keeps the LR.
        if self.lr_schedule in (None, "constant"):
            self.scheduler = None
        elif self.lr_schedule == "cosine":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.lr_total_updates, eta_min=lr / 10
            )
        elif self.lr_schedule == "linear":
            self.scheduler = torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1.0, end_factor=0.1, total_iters=self.lr_total_updates
            )
        else:
            raise ValueError(f"lr_schedule must be constant, cosine or linear, not {self.lr_schedule!r}")
        self.round_number = 0

    # The counters live in _learner so that actors sharing this agent's network (see
    # share_learner) count PPO updates and the LR warmup together.
    @property
    def _ppo_updates_total(self) -> int:
        return self._learner.ppo_updates_total

    @_ppo_updates_total.setter
    def _ppo_updates_total(self, value: int):
        self._learner.ppo_updates_total = value

    @property
    def _warmup_completed(self) -> bool:
        return self._learner.warmup_completed

    @_warmup_completed.setter
    def _warmup_completed(self, value: bool):
        self._learner.warmup_completed = value

    def share_learner(self, learner: "StarAgent"):
        """Play with and train learner's network, for running games in parallel.

        This agent drops its own network and uses learner's modules, optimizer, LR
        scheduler, AMP scaler, return statistics and update counters, all by reference:
        a PPO update by either changes both. What belongs to one game stays separate:
        the rollout buffer, the LSTM state, the per-game stats and the curriculum
        settings. Each agent runs a PPO update when its own buffer fills, so the other
        agents' buffers hold steps of a slightly older policy, which PPO's importance
        ratio accounts for. Load a checkpoint into learner before sharing it.
        """
        if not self.train_mode or not learner.train_mode:
            raise ValueError("share_learner joins two training agents")
        for name in (*CHECKPOINT_MODULES, *_LEARNER_ATTRIBUTES):
            setattr(self, name, getattr(learner, name))

    def set_round_number(self, round_num: int):
        """Set the current training round number."""
        self.round_number = round_num

    def apply_curriculum(self, *, shaping_scale: float, ent_coef: float, locked_actions=(),
                         gamma: float | None = None):
        """Per-stage training settings (see curriculum.py); call between games.

        shaping_scale multiplies the dense shaped reward; the win/loss reward is never
        scaled, so lowering it hands the objective over to winning. ent_coef replaces the
        entropy bonus. locked_actions (action names) are masked out on top of the
        legality mask, which keeps whole tech tiers out of early exploration. gamma
        replaces the PPO discount, which the reward shaping uses too; None restores the
        one the agent was made with. A longer horizon lets later stages credit early
        decisions with the result of a longer game.
        """
        unknown = sorted(set(locked_actions) - set(ACTION_IDS))
        if unknown:
            raise ValueError(f"Unknown action names in locked_actions: {unknown}")
        self.shaping_scale = float(shaping_scale)
        self.gamma = float(gamma) if gamma is not None else self._gamma_base
        # Returns change scale when the shaping or the discount does: start the return
        # statistics over then. They are shared between the parallel games (share_learner),
        # so the first game of a new stage resets them for all.
        settings = (self.shaping_scale, self.gamma)
        if self.return_rms.settings != settings:
            self.return_rms.reset()
            self.return_rms.settings = settings
        self.ent_coef = float(ent_coef)
        self._ent_coef_base = float(ent_coef)
        self._ent_coef_adaptive = float(ent_coef)
        self._locked_actions = torch.tensor(
            sorted(ACTION_IDS[name] for name in set(locked_actions)), dtype=torch.long
        )

    def pop_stats(self) -> dict[str, float]:
        """What happened since the last call, for the trainer to log once a round: the
        last finished game's env/* values, and the ppo/* values of the PPO updates since,
        averaged over the updates (LATEST_VALUE_STATS keep their latest value instead).
        Empty if there was neither."""
        updates, self._update_stats = self._update_stats, []
        stats, self._episode_stats = self._episode_stats, {}
        for key in dict.fromkeys(key for update in updates for key in update):
            values = [update[key] for update in updates if key in update]
            stats[key] = values[-1] if key in LATEST_VALUE_STATS else sum(values) / len(values)
        return stats

    def hyperparameters(self) -> dict[str, object]:
        """The PPO settings and the reward weights, to record with a training run."""
        return {
            "lr": self._base_lr,
            "gamma": self.gamma,
            "lam": self.lam,
            "clip_range": self.clip_range,
            "clip_range_vf": self.clip_range_vf,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
            "target_kl": self.target_kl,
            "entropy_target": self._entropy_target_base,
            "param_supervised_coef": self.param_supervised_coef,
            "normalize_advantage": self.normalize_advantage,
            "normalize_returns": self.normalize_returns,
            "use_critic": self.use_critic,
            "ppo_epochs": self.ppo_update_epochs,
            "rollout_size": self.rollout_size,
            "minibatch_size": self.minibatch_size,
            "seq_len": self.seq_len,
            "lr_schedule": self.lr_schedule,
            "lr_total_updates": self.lr_total_updates,
            "lr_warmup_steps": self.lr_warmup_steps,
            "amp": self.use_amp,
            "reward_weights": dict(self._reward_weights),
        }

    @staticmethod
    def gae(rewards, values, dones, bootstrap_value=None, gamma=0.99, lam=0.95):
        if bootstrap_value is None:
            bootstrap_value = torch.tensor(0.0, device=values.device, dtype=values.dtype)
        else:
            bootstrap_value = torch.as_tensor(bootstrap_value, device=values.device, dtype=values.dtype)

        values_next = torch.cat([values, bootstrap_value.view(1)])
        advantages = torch.zeros_like(rewards)
        last_advantage = 0.0

        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            next_value = values_next[t + 1]

            delta = rewards[t] + gamma * next_value * mask - values[t]
            last_advantage = delta + gamma * lam * last_advantage * mask

            advantages[t] = last_advantage

        returns = advantages + values
        return advantages, returns

    @staticmethod
    def _sequence_chunks(T: int, seq_len: int, dones) -> list[tuple[int, int]]:
        """Split steps [0, T) into chunks of at most seq_len that never cross an episode end."""
        boundaries = set(range(0, T, seq_len))
        boundaries.update(d + 1 for d in torch.nonzero(dones > 0).flatten().tolist() if d + 1 < T)
        starts = sorted(boundaries)
        return [(start, starts[i + 1] if i + 1 < len(starts) else T) for i, start in enumerate(starts)]

    def _reset_lstm_state(self, batch_size: int = 1):
        zeros = lambda: torch.zeros(
            self.n_lstm_layers, batch_size, self.lstm_hidden_size,
            device=self.device, dtype=torch.float32,
        )
        self.lstm_state = (zeros(), zeros())

    def _compile_module(self, module, name: str):
        if not self.compile_model:
            return module
        if not hasattr(torch, "compile"):
            if not self._compile_warned:
                print("Warning: torch.compile not available; skipping compilation.")
                self._compile_warned = True
            return module
        if self.device == "cpu" and not self.compile_on_cpu:
            if not self._compile_warned:
                print("Warning: torch.compile disabled on CPU; skipping compilation.")
                self._compile_warned = True
            return module
        compile_kwargs = {
            "backend": self.compile_backend,
            "mode": self.compile_mode,
        }
        try:
            return torch.compile(module, **compile_kwargs, dynamic=self.compile_dynamic)
        except TypeError:
            try:
                return torch.compile(module, **compile_kwargs)
            except Exception as exc:
                print(f"Warning: torch.compile failed for {name}: {exc}")
                return module
        except Exception as exc:
            print(f"Warning: torch.compile failed for {name}: {exc}")
            return module

    def _maybe_compile_modules(self):
        if not self.compile_model:
            return
        compile_targets = [
            "image_extractor",
            "resource_extractor",
            "entity_extractor",
            "lstm",
            "mlp",
            "critic",
        ]
        for name in compile_targets:
            module = getattr(self, name)
            compiled = self._compile_module(module, name)
            setattr(self, name, compiled)
        for name in compile_targets:
            getattr(self, name).train(self.train_mode)
        if not self.use_critic:
            self.critic.eval()

    def _amp_autocast(self):
        return autocast(device_type="cuda" if self.use_amp else "cpu", dtype=torch.bfloat16, enabled=self.use_amp)

    def _encode(self, image, resources, entities, mask):
        """Observation batch -> (fused features for the LSTM, per-entity token outputs)."""
        image_features = self.image_extractor(image)
        resource_features = self.resource_extractor(resources)
        tokens, entity_features = self.entity_extractor(entities, mask)
        fused = self.fusion_norm(torch.cat([image_features, resource_features, entity_features], dim=-1))
        return fused, tokens

    @staticmethod
    def _target_valid_mask(entities, mask, actions):
        """(B, N + 1) bool: what each step's action may target; the last column is "no target".

        attack_push: an enemy unit or structure, or no target (scripted default target).
        retreat_to_location: one of our structures (no target only if we have none).
        Any other action: only "no target", so its target log-prob is exactly 0.
        """
        group = entities[..., 1].round().long()
        tokens = mask > 0.5
        enemy = tokens & ((group == ENTITY_GROUP_ENEMY_UNIT) | (group == ENTITY_GROUP_ENEMY_STRUCTURE))
        own_structure = tokens & (group == ENTITY_GROUP_OWN_STRUCTURE)
        attack_ids = torch.tensor(sorted(ATTACK_TARGET_ACTIONS), device=actions.device)
        retreat_ids = torch.tensor(sorted(RETREAT_TARGET_ACTIONS), device=actions.device)
        is_attack = torch.isin(actions, attack_ids)
        is_retreat = torch.isin(actions, retreat_ids)
        candidates = (enemy & is_attack.unsqueeze(1)) | (own_structure & is_retreat.unsqueeze(1))
        allow_none = is_attack | ~candidates.any(dim=1)
        return torch.cat([candidates, allow_none.unsqueeze(1)], dim=1)

    def _target_distribution(self, state, tokens, valid):
        logits = self.target_head(state, tokens).float()
        neg = torch.finfo(logits.dtype).min
        logits = torch.nan_to_num(logits, nan=neg, posinf=neg, neginf=neg).masked_fill(~valid, neg)
        return torch.distributions.Categorical(logits=logits, validate_args=False)

    @staticmethod
    def _execution_params(action_params, entities, target: int) -> np.ndarray:
        """Policy outputs -> the N_ACTION_PARAMS vector `_execute_action` reads."""
        params = np.zeros(N_ACTION_PARAMS, dtype=np.float32)
        params[:N_POLICY_PARAMS] = action_params.squeeze(0).cpu().numpy()
        if target < len(entities):
            params[2] = entities[target, ENTITY_X_COLUMN]
            params[3] = entities[target, ENTITY_Y_COLUMN]
        return params

    def _get_unwrapped(self, module):
        if hasattr(module, '_orig_mod'):
            return module._orig_mod
        return module

    def _compute_param_targets(self, action_idx: int) -> torch.Tensor:
        """Supervised prior for (quantity, aggression): the middle of the range.

        (The quantity target was (mid - lo) / (hi - lo), which is always 0.5.)
        """
        del action_idx
        return torch.full((N_POLICY_PARAMS,), 0.5, dtype=torch.float32)

    def load_checkpoint(self, checkpoint_path, load_optimizer: bool = True, load_scheduler: bool = True):
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        version = checkpoint.get('arch_version', 1)
        if version != ARCH_VERSION:
            raise ValueError(
                f"{checkpoint_path} was saved by model architecture {version}, but this code is "
                f"architecture {ARCH_VERSION}; its weights don't fit. Use a checkpoint trained with "
                f"this code (train.py writes them to checkpoints/arch{ARCH_VERSION}/)."
            )
        for name in CHECKPOINT_MODULES:
            self._get_unwrapped(getattr(self, name)).load_state_dict(checkpoint[name])
        if 'return_rms' in checkpoint:
            self.return_rms.load_state_dict(checkpoint['return_rms'])
        self._ppo_updates_total = int(checkpoint.get('ppo_updates_total', 0))
        if load_optimizer and 'optimizer' in checkpoint:
            try:
                self.optimizer.load_state_dict(checkpoint['optimizer'])
            except (ValueError, RuntimeError) as exc:
                print(
                    f"Warning: optimizer state mismatch in {checkpoint_path}: {exc}. "
                    "Skipping optimizer/scheduler load."
                )
                load_scheduler = False
        if load_scheduler and checkpoint.get('scheduler') is not None and self.scheduler is not None:
            try:
                self.scheduler.load_state_dict(checkpoint['scheduler'])
            except (ValueError, RuntimeError) as exc:
                print(
                    f"Warning: scheduler state mismatch in {checkpoint_path}: {exc}. "
                    "Skipping scheduler load."
                )
        if 'total_actions' in checkpoint and checkpoint['total_actions'] != self.total_actions:
            print(
                f"Warning: checkpoint total_actions ({checkpoint['total_actions']}) "
                f"!= expected total_actions ({self.total_actions}); keeping current total_actions."
            )

    def save_checkpoint(self, checkpoint_path):
        checkpoint = {name: self._get_unwrapped(getattr(self, name)).state_dict() for name in CHECKPOINT_MODULES}
        checkpoint.update({
            'arch_version': ARCH_VERSION,
            'return_rms': self.return_rms.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'scheduler': self.scheduler.state_dict() if self.scheduler is not None else None,
            'total_actions': self.total_actions,
            'ppo_updates_total': self._ppo_updates_total,
        })
        torch.save(checkpoint, checkpoint_path)

    def choose_action(self, image, resources, entities, action_mask=None):
        """Sample one step's action.

        Returns (action, log_prob, value, action_params, param_log_prob, target).
        log_prob covers the action type, the action and, for attack/retreat, the
        target. target is an entity row, or len(entities) for "no target".
        """
        image = torch.from_numpy(image).unsqueeze(0).to(self.device, dtype=torch.float32)
        resources = torch.from_numpy(resources).unsqueeze(0).to(self.device, dtype=torch.float32)
        entities = torch.from_numpy(entities).unsqueeze(0).to(self.device, dtype=torch.float32)
        image = torch.nan_to_num(image)
        resources = torch.nan_to_num(resources)
        entities = torch.nan_to_num(entities)
        token_mask = (entities[..., 0] > 0).float()
        # Mask bookkeeping stays on the CPU (where the mask is built) to avoid a
        # GPU sync per action type; only the final masks are moved to the device.
        if action_mask is None:
            action_mask = torch.ones(self.total_actions, dtype=torch.bool)
        else:
            action_mask = torch.as_tensor(action_mask, dtype=torch.bool).cpu()
        if not action_mask.any():
            action_mask = torch.zeros_like(action_mask)
            action_mask[0] = True
        if not bool(torch.isfinite(self.lstm_state[0]).all() & torch.isfinite(self.lstm_state[1]).all()):
            self._reset_lstm_state()

        with torch.no_grad():
            combined, tokens = self._encode(image, resources, entities, token_mask)
            combined = combined.unsqueeze(1)
            lstm_out, self.lstm_state = self.lstm(combined, self.lstm_state)
            lstm_out = lstm_out.squeeze(1)

            self.lstm_state = (
                self.lstm_state[0].detach(),
                self.lstm_state[1].detach()
            )

            mlp_out = self.mlp(lstm_out)

            # ── Factorized discrete action ───────────────────────────────────
            type_logits, action_logits_list = self.factorized_action_head(mlp_out)
            type_logits_min = torch.finfo(type_logits.dtype).min
            type_logits = torch.nan_to_num(
                type_logits,
                nan=type_logits_min,
                posinf=type_logits_min,
                neginf=type_logits_min,
            )

            per_type_masks = []
            for type_id in range(len(ACTION_TYPE_NAMES)):
                type_actions = ACTIONS_BY_TYPE[type_id]
                per_type_masks.append(action_mask[type_actions])

            type_valid = torch.stack([mask.any() for mask in per_type_masks])
            if not type_valid.any():
                type_valid = torch.zeros_like(type_valid)
                type_valid[0] = True
            type_logits = type_logits.masked_fill(~type_valid.to(self.device), type_logits_min)

            type_dist = torch.distributions.Categorical(logits=type_logits, validate_args=False)
            type_sample = type_dist.sample()
            type_log_prob = type_dist.log_prob(type_sample)

            chosen_type = int(type_sample.item())
            action_logits = action_logits_list[chosen_type]
            action_logits_min = torch.finfo(action_logits.dtype).min
            action_logits = torch.nan_to_num(
                action_logits,
                nan=action_logits_min,
                posinf=action_logits_min,
                neginf=action_logits_min,
            )
            action_mask_local = per_type_masks[chosen_type]
            if not action_mask_local.any():
                action_mask_local = torch.zeros_like(action_mask_local)
                action_mask_local[0] = True
            action_logits = action_logits.masked_fill(~action_mask_local.to(self.device), action_logits_min)
            action_dist = torch.distributions.Categorical(logits=action_logits, validate_args=False)
            action_local = action_dist.sample()
            action_log_prob = action_dist.log_prob(action_local)

            action_idx = ACTIONS_BY_TYPE[chosen_type][int(action_local.item())]
            action = torch.as_tensor([action_idx], device=self.device, dtype=torch.long)
            log_probs = type_log_prob + action_log_prob

            # ── Target pointer (attack / retreat only) ───────────────────────
            target = entities.shape[1]
            if action_idx in ATTACK_TARGET_ACTIONS or action_idx in RETREAT_TARGET_ACTIONS:
                valid = self._target_valid_mask(entities, token_mask, action)
                target_dist = self._target_distribution(mlp_out, tokens, valid)
                target_sample = target_dist.sample()
                log_probs = log_probs + target_dist.log_prob(target_sample)
                target = int(target_sample.item())

            # ── Continuous action parameters ─────────────────────────────────
            if self.enable_coords:
                action_params, param_log_prob = self.param_head.sample(mlp_out)
                action_params = torch.nan_to_num(action_params, nan=0.5, posinf=1.0, neginf=0.0)
                param_log_prob = torch.nan_to_num(param_log_prob, nan=0.0, posinf=0.0, neginf=0.0)
            else:
                action_params = torch.full(
                    (1, N_POLICY_PARAMS),
                    0.5,
                    device=self.device,
                    dtype=torch.float32,
                )
                param_log_prob = torch.zeros((1,), device=self.device, dtype=torch.float32)

            if self.use_critic:
                value = self.critic(lstm_out).squeeze(-1)
            else:
                value = torch.zeros((1,), device=self.device, dtype=torch.float32)
            return action, log_probs, value, action_params, param_log_prob, target

    def _estimate_bootstrap_value(self, image, resources, entities, mask, lstm_state=None):
        image_t = torch.as_tensor(image, dtype=torch.float32, device=self.device).unsqueeze(0)
        resources_t = torch.as_tensor(resources, dtype=torch.float32, device=self.device).unsqueeze(0)
        entities_t = torch.as_tensor(entities, dtype=torch.float32, device=self.device).unsqueeze(0)
        image_t = torch.nan_to_num(image_t)
        resources_t = torch.nan_to_num(resources_t)
        entities_t = torch.nan_to_num(entities_t)
        mask_t = torch.as_tensor(mask, dtype=torch.bool, device=self.device).unsqueeze(0)
        if lstm_state is None:
            lstm_state = self.lstm_state
        h0, c0 = lstm_state
        h0 = h0.detach()
        c0 = c0.detach()

        if not self.use_critic:
            return torch.tensor(0.0, device=self.device)
        with torch.no_grad():
            combined, _ = self._encode(image_t, resources_t, entities_t, mask_t.float())
            combined = combined.unsqueeze(1)
            lstm_out, _ = self.lstm(combined, (h0, c0))
            lstm_out = lstm_out.squeeze(1)
            value = self.critic(lstm_out)

        return value.squeeze(-1)
    
    def ppo_update(
        self,
        epochs=5,
        eps_clip=None,
        bootstrap_value=None,
        minibatch_size=64,
    ):
        if eps_clip is None:
            eps_clip = self.clip_range
        if len(self.rollout_buffer.rewards) == 0:
            return {}
        mb_count = 0
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        entropy_sum = 0.0
        total_loss_sum = 0.0
        approx_kl_sum = 0.0
        clip_frac_sum = 0.0
        param_sup_loss_sum = 0.0
        explained_var_sum = 0.0
        explained_var_count = 0
        grad_norms = []  # each optimizer step's gradient norm before clipping, on the device
        T = len(self.rollout_buffer.rewards)
        images_buf    = torch.stack(self.rollout_buffer.images)
        resources_buf = torch.stack(self.rollout_buffer.resources)
        entities_buf  = torch.stack(self.rollout_buffer.entities)
        masks_buf     = torch.stack(self.rollout_buffer.masks)
        if len(self.rollout_buffer.action_masks) == len(self.rollout_buffer.rewards):
            action_masks_buf = torch.stack(self.rollout_buffer.action_masks)
        else:
            action_masks_buf = torch.ones(
                (len(self.rollout_buffer.rewards), self.total_actions),
                dtype=torch.bool,
                device=self.rollout_buffer.device,
            )

        target_device = torch.device(self.device)

        def _maybe_to_device(tensor, dtype=None):
            if tensor.device == target_device:
                return tensor if dtype is None else tensor.to(dtype=dtype)
            return tensor.to(device=target_device, dtype=dtype)

        # Every per-step quantity is flattened to shape (T,). The stored log-probs are
        # (1,) per step; left as (T, 1) they broadcast against the new (T,) log-probs
        # into a T x T ratio matrix, comparing each step with every other step.
        actions       = _maybe_to_device(torch.stack(self.rollout_buffer.actions)).reshape(T)
        action_types  = _maybe_to_device(torch.stack(self.rollout_buffer.action_types)).reshape(T)
        action_locals = _maybe_to_device(torch.stack(self.rollout_buffer.action_locals)).reshape(T)
        targets       = _maybe_to_device(torch.stack(self.rollout_buffer.targets)).reshape(T)
        old_log_probs = _maybe_to_device(torch.stack(self.rollout_buffer.log_probs)).reshape(T)
        rewards       = _maybe_to_device(torch.stack(self.rollout_buffer.rewards)).reshape(T)
        dones         = _maybe_to_device(torch.stack(self.rollout_buffer.dones)).reshape(T)
        values        = _maybe_to_device(torch.stack(self.rollout_buffer.values)).reshape(T)

        # ── Action parameters (optional – buffer may not have them yet) ──────
        _buf_params    = getattr(self.rollout_buffer, 'action_params', None)
        _buf_plp       = getattr(self.rollout_buffer, 'param_log_probs', None)
        _buf_targets   = getattr(self.rollout_buffer, 'param_targets', None)
        has_params = (
            self.enable_coords
            and _buf_params is not None
            and len(_buf_params) == len(self.rollout_buffer.rewards)
        )
        has_param_targets = (
            self.enable_coords
            and _buf_targets is not None
            and len(_buf_targets) == len(self.rollout_buffer.rewards)
        )
        if has_params:
            old_action_params   = _maybe_to_device(torch.stack(_buf_params), dtype=torch.float32).reshape(T, -1)
            old_param_log_probs = _maybe_to_device(torch.stack(_buf_plp),   dtype=torch.float32).reshape(T)
        else:
            old_action_params   = None
            old_param_log_probs = None
        if has_param_targets:
            param_targets = _maybe_to_device(torch.stack(_buf_targets), dtype=torch.float32).reshape(T, -1)
        else:
            param_targets = None

        advantages, returns = self.gae(rewards, values, dones, bootstrap_value=bootstrap_value, gamma=self.gamma, lam=self.lam)
        if self.normalize_advantage and len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        returns_norm = returns
        if self.normalize_returns:
            self.return_rms.update(returns)
            if self.return_rms.count >= 10:
                returns_norm = self.return_rms.normalize(returns)

        rollout_explained_var = None
        if self.use_critic:
            with torch.no_grad():
                ret_var_all = returns.var(unbiased=False)
                if ret_var_all > 1e-6:
                    rollout_explained_var = 1.0 - (returns - values).var(unbiased=False) / (ret_var_all + 1e-8)
                else:
                    rollout_explained_var = returns.new_tensor(0.0)

        seq_len = self.seq_len
        chunks = self._sequence_chunks(T, seq_len, dones)
        chunks_per_step = max(1, minibatch_size // seq_len)
        target_entropy_sum = 0.0

        epochs_run = 0
        for _ in range(epochs):
            epoch_kl_sum, epoch_kl_count = 0.0, 0
            # Every rollout step is used once per epoch. Each chunk starts from the LSTM
            # state stored at its first step, so the chunks are shuffled freely, and
            # minibatch_size // seq_len of them are accumulated per optimizer step.
            order = torch.randperm(len(chunks)).tolist()
            shuffled = [chunks[i] for i in order]
            groups = [shuffled[i:i + chunks_per_step] for i in range(0, len(shuffled), chunks_per_step)]
            for group in groups:
                group_steps = sum(end - start for start, end in group)
                self.optimizer.zero_grad()
                for start, end in group:
                    sl = slice(start, end)

                    h0 = self.rollout_buffer.h_states[start]
                    c0 = self.rollout_buffer.c_states[start]
                    h0 = _maybe_to_device(h0.view(self.n_lstm_layers, 1, self.lstm_hidden_size).detach())
                    c0 = _maybe_to_device(c0.view(self.n_lstm_layers, 1, self.lstm_hidden_size).detach())

                    mb_entities = _maybe_to_device(entities_buf[sl], dtype=torch.float32)
                    mb_token_mask = _maybe_to_device(masks_buf[sl], dtype=torch.float32)
                    with self._amp_autocast():
                        combined, tokens = self._encode(
                            _maybe_to_device(images_buf[sl], dtype=torch.float32),
                            _maybe_to_device(resources_buf[sl], dtype=torch.float32),
                            mb_entities,
                            mb_token_mask,
                        )
                    combined = combined.float().unsqueeze(0)

                    lstm_out, _ = self.lstm(combined, (h0, c0))
                    lstm_out = lstm_out.squeeze(0)

                    mb_act    = actions[sl]
                    mb_type   = action_types[sl]
                    mb_local  = action_locals[sl]
                    mb_target = targets[sl]
                    mb_oldlp  = old_log_probs[sl]
                    mb_adv    = advantages[sl]
                    mb_ret    = returns_norm[sl]

                    with self._amp_autocast():
                        mlp_out = self.mlp(lstm_out)
                        type_logits, action_logits_list = self.factorized_action_head(mlp_out)
                        # Build every distribution in fp32, as choose_action does, so the
                        # PPO ratio is not skewed by fp16 rounding of the log-probs.
                        type_logits = type_logits.float()

                        mb_action_mask = _maybe_to_device(action_masks_buf[sl], dtype=torch.bool)
                        per_type_masks = []
                        type_valid = []
                        for type_id in range(len(ACTION_TYPE_NAMES)):
                            type_actions = ACTIONS_BY_TYPE[type_id]
                            mask_local = mb_action_mask[:, type_actions]
                            per_type_masks.append(mask_local)
                            type_valid.append(mask_local.any(dim=1))
                        type_valid = torch.stack(type_valid, dim=1)
                        no_type_valid = ~type_valid.any(dim=1)
                        if no_type_valid.any():
                            type_valid = type_valid.clone()
                            type_valid[no_type_valid, 0] = True
                        type_valid = type_valid | F.one_hot(
                            mb_type,
                            num_classes=len(ACTION_TYPE_NAMES),
                        ).to(dtype=torch.bool)

                        type_logits_min = torch.finfo(type_logits.dtype).min
                        type_logits = torch.nan_to_num(
                            type_logits,
                            nan=type_logits_min,
                            posinf=type_logits_min,
                            neginf=type_logits_min,
                        )
                        type_logits = type_logits.masked_fill(~type_valid, type_logits_min)
                        type_dist = torch.distributions.Categorical(logits=type_logits, validate_args=False)
                        type_log_probs = type_dist.log_prob(mb_type)
                        type_entropy = type_dist.entropy()

                        action_log_prob = type_log_probs.new_zeros(mb_type.shape)
                        action_entropy = type_entropy.new_zeros(mb_type.shape)
                        for type_id, action_logits in enumerate(action_logits_list):
                            idx = (mb_type == type_id).nonzero(as_tuple=False).squeeze(-1)
                            if idx.numel() == 0:
                                continue
                            action_logits = action_logits.float()
                            action_logits_min = torch.finfo(action_logits.dtype).min
                            action_logits = torch.nan_to_num(
                                action_logits[idx],
                                nan=action_logits_min,
                                posinf=action_logits_min,
                                neginf=action_logits_min,
                            )
                            mask_local = per_type_masks[type_id][idx]
                            no_action_valid = ~mask_local.any(dim=1)
                            if no_action_valid.any():
                                mask_local = mask_local.clone()
                                mask_local[no_action_valid, 0] = True
                            action_logits = action_logits.masked_fill(~mask_local, action_logits_min)
                            action_dist = torch.distributions.Categorical(logits=action_logits, validate_args=False)
                            action_log_prob[idx] = action_dist.log_prob(mb_local[idx])
                            action_entropy[idx] = action_dist.entropy()

                        target_valid = self._target_valid_mask(mb_entities, mb_token_mask, mb_act)
                        target_dist = self._target_distribution(mlp_out, tokens, target_valid)
                        target_log_prob = target_dist.log_prob(mb_target)
                        target_entropy = target_dist.entropy()

                        log_probs_new = type_log_probs + action_log_prob + target_log_prob
                        # The entropy bonus leaves the target pointer out: rewarding its
                        # entropy pushed it off "no target" (the scripted default) onto
                        # random enemy units.
                        entropies = type_entropy + action_entropy
                        if self.use_critic:
                            new_values = self.critic(lstm_out).squeeze(-1).float()
                        else:
                            new_values = torch.zeros_like(mb_ret)

                        ratios = torch.exp(log_probs_new - mb_oldlp.detach())
                        surr1  = ratios * mb_adv
                        surr2  = torch.clamp(ratios, 1 - eps_clip, 1 + eps_clip) * mb_adv

                        policy_loss  = -torch.min(surr1, surr2).mean()
                        if self.use_critic:
                            old_values = values[sl]
                            if self._use_return_normalization and self.return_rms.count >= 10:
                                ret_mean = self.return_rms.mean.item()
                                ret_std = float(torch.sqrt(self.return_rms.var + 1e-8))
                                old_std = (old_values - ret_mean) / (ret_std + 1e-8)
                                new_std = (new_values - ret_mean) / (ret_std + 1e-8)
                                if self.clip_range_vf is not None:
                                    v_std_clipped = old_std + torch.clamp(
                                        new_std - old_std, -self.clip_range_vf, self.clip_range_vf
                                    )
                                    value_loss_unclipped = (mb_ret - new_std).pow(2)
                                    value_loss_clipped   = (mb_ret - v_std_clipped).pow(2)
                                else:
                                    value_loss_unclipped = (mb_ret - new_std).pow(2)
                                    value_loss_clipped   = value_loss_unclipped
                                new_values_for_ev = new_std
                            else:
                                value_loss_unclipped = (mb_ret - new_values).pow(2)
                                value_loss_clipped   = value_loss_unclipped
                                new_values_for_ev = new_values
                            value_loss   = torch.max(value_loss_unclipped, value_loss_clipped).mean()
                        else:
                            value_loss = policy_loss.new_tensor(0.0)
                        entropy_bonus = entropies.mean()
                        ent_coef = self._ent_coef_adaptive
                        if self.entropy_target is not None:
                            entropy_error = self.entropy_target - entropy_bonus.item()
                            self._ent_coef_adaptive = self._ent_coef_adaptive * (1.0 + 0.01 * entropy_error)
                            self._ent_coef_adaptive = max(1e-8, self._ent_coef_adaptive)
                            ent_coef = self._ent_coef_adaptive

                        # ── Parameter head loss (PPO-style for continuous params) ─
                        # We treat the parameter head as a Gaussian policy and apply
                        # the advantage-weighted log-prob loss: −A * log π(params|s).
                        # This teaches the model which param values lead to better outcomes.
                        param_mean, param_std = self.param_head(mlp_out)  # (T, n_params)
                        param_mean, param_std = param_mean.float(), param_std.float()
                        if has_params and old_action_params is not None:
                            mb_old_params   = old_action_params[sl]      # (T, n_params)
                            mb_old_param_lp = old_param_log_probs[sl]    # (T,)
                            param_dist     = torch.distributions.Normal(param_mean, param_std, validate_args=False)
                            # Use raw logit of the stored sigmoid output as the sample
                            mb_params_raw  = torch.log(mb_old_params.clamp(1e-6, 1 - 1e-6) /
                                                       (1 - mb_old_params.clamp(1e-6, 1 - 1e-6)))
                            new_param_lp   = (param_dist.log_prob(mb_params_raw)
                                              - torch.log(mb_old_params * (1 - mb_old_params) + 1e-6)
                                             ).sum(dim=-1)
                            param_ratios   = torch.exp(new_param_lp - mb_old_param_lp.detach())
                            param_surr1    = param_ratios * mb_adv
                            param_surr2    = torch.clamp(param_ratios, 1 - eps_clip, 1 + eps_clip) * mb_adv
                            param_loss     = -torch.min(param_surr1, param_surr2).mean()
                        else:
                            param_loss = policy_loss.new_tensor(0.0)

                        if has_param_targets and param_targets is not None:
                            mb_param_targets = param_targets[sl]
                            param_supervised_loss = F.smooth_l1_loss(torch.sigmoid(param_mean), mb_param_targets)
                        else:
                            param_supervised_loss = policy_loss.new_tensor(0.0)

                        loss = (
                            policy_loss
                            + self.vf_coef * value_loss
                            - ent_coef * entropy_bonus
                            + 0.5 * param_loss
                            + self.param_supervised_coef * param_supervised_loss
                        )

                    with torch.no_grad():
                        approx_kl = (mb_oldlp - log_probs_new).mean()
                        clip_frac = (ratios - 1.0).abs().gt(eps_clip).float().mean()
                        if self.use_critic:
                            ret_var = mb_ret.var(unbiased=False)
                            if ret_var > 1e-6:
                                explained_var = 1.0 - (mb_ret - new_values_for_ev).var(unbiased=False) / (ret_var + 1e-8)
                                explained_var_sum += float(explained_var.detach().cpu())
                                explained_var_count += 1
                            else:
                                explained_var = mb_ret.new_tensor(0.0)
                        else:
                            explained_var = policy_loss.new_tensor(0.0)

                    # Weight by chunk length so the step averages over all steps in the group.
                    weighted_loss = loss * ((end - start) / group_steps)
                    weighted_loss.backward()

                    mb_count += 1
                    policy_loss_sum += float(policy_loss.detach().cpu())
                    value_loss_sum += float(value_loss.detach().cpu())
                    entropy_sum += float(entropy_bonus.detach().cpu())
                    target_entropy_sum += float(target_entropy.mean().detach().cpu())
                    total_loss_sum += float(loss.detach().cpu())
                    approx_kl_sum += float(approx_kl.detach().cpu())
                    epoch_kl_sum += float(approx_kl.detach().cpu()) * (end - start)
                    epoch_kl_count += end - start
                    clip_frac_sum += float(clip_frac.detach().cpu())
                    param_sup_loss_sum += float(param_supervised_loss.detach().cpu())

                grad_norms.append(torch.nn.utils.clip_grad_norm_(self.params, max_norm=self.max_grad_norm))
                self.optimizer.step()

            # The first epoch always runs, so every rollout is learned from once, even if
            # the other games' updates made it a little stale. Later epochs stop once the
            # policy has moved target_kl away from the one that played the rollout.
            epochs_run += 1
            epoch_kl = epoch_kl_sum / max(1, epoch_kl_count)
            if self.target_kl is not None and epoch_kl > self.target_kl:
                break

        self._ppo_updates_total += 1
        self._ppo_updates_in_episode += 1
        if not self._warmup_completed and self.lr_warmup_steps > 0:
            warmup_factor = (self._ppo_updates_total + 1) / self.lr_warmup_steps
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self._base_lr * min(warmup_factor, 1.0)
            if self._ppo_updates_total >= self.lr_warmup_steps:
                self._warmup_completed = True
        elif self.scheduler is not None:
            self.scheduler.step()

        denom = max(1, mb_count)
        ev_denom = max(1, explained_var_count)
        stats = {
            "ppo/policy_loss": policy_loss_sum / denom,
            "ppo/value_loss": value_loss_sum / denom,
            "ppo/entropy": entropy_sum / denom,
            "ppo/target_entropy": target_entropy_sum / denom,
            "ppo/total_loss": total_loss_sum / denom,
            "ppo/approx_kl": approx_kl_sum / denom,
            "ppo/clip_frac": clip_frac_sum / denom,
            "ppo/param_supervised_loss": param_sup_loss_sum / denom,
            "ppo/explained_var": explained_var_sum / ev_denom,
            "ppo/explained_var_rollout": float(rollout_explained_var.detach().cpu()) if rollout_explained_var is not None else 0.0,
            "ppo/adv_mean": float(advantages.mean().detach().cpu()),
            "ppo/adv_std": float(advantages.std().detach().cpu()) if T > 1 else 0.0,
            "ppo/updates_total": float(self._ppo_updates_total),
            "ppo/updates_in_episode": float(self._ppo_updates_in_episode),
            "ppo/learning_rate": float(self.scheduler.get_last_lr()[0]) if self.scheduler is not None else self._base_lr,
            "ppo/minibatches": float(mb_count),
            "ppo/epochs": float(epochs_run),
        }
        if grad_norms:
            # A non-finite norm (a step that blew up) is left out of the mean.
            norms = torch.stack(grad_norms).float()
            norms = norms[torch.isfinite(norms)]
            if norms.numel():
                stats["ppo/grad_norm"] = float(norms.mean())
        self._update_stats.append(dict(stats))

        self.rollout_buffer.reset()
        return stats

    async def on_start(self):
        self.client.game_step = 4
        self._ent_coef_adaptive = self._ent_coef_base
        self.entropy_target = self._entropy_target_base
        self._episode_reward_sum = 0.0
        self._episode_reward_count = 0
        self._last_action = None
        self._reset_lstm_state()
        self.reset_cumulative_stats()
        # The buffer carries over from the last game; if it filled then, update now.
        self._pending_update = len(self.rollout_buffer) >= self.rollout_size
        self.step = 0
        self._ppo_updates_in_episode = 0

    async def on_step(self, iteration):
        image, resources, entities = self.get_observation()
        mask = (entities[:, 0] > 0).astype(np.float32)

        # The last step's reward: what changed between its observation and this one. It
        # goes into the last step's buffer entry before a PPO update reads the buffer.
        reward = self.shaping_scale * self._compute_step_reward()
        if self._last_action is not None:
            self._log_step(self.step, *self._last_action, reward)
            self._episode_reward_sum += reward
            if self.train_mode and len(self.rollout_buffer) > 0:
                self.rollout_buffer.rewards[-1] += reward

        if self.train_mode and self._pending_update:
            bootstrap_value = self._estimate_bootstrap_value(
                image,
                resources,
                entities,
                mask,
                lstm_state=self.lstm_state,
            )
            self.ppo_update(bootstrap_value=bootstrap_value, minibatch_size=self.minibatch_size, epochs=self.ppo_update_epochs)
            self._pending_update = False

        prev_lstm_state = self.lstm_state
        action_mask = await self.get_action_mask()
        if self._locked_actions.numel():
            action_mask[self._locked_actions] = False
        if not action_mask.any().item():
            action_mask = action_mask.clone()
            action_mask[0] = True
        action, log_prob, value, action_params, param_log_prob, target = self.choose_action(
            image,
            resources,
            entities,
            action_mask=action_mask,
        )
        action_idx = int(action.item())

        success = await self._execute_action(
            action_idx, action_params=self._execution_params(action_params, entities, target)
        )
        await self.cast_spells()
        self._last_action = (action_idx, success)
        self._episode_reward_count += 1

        self.step = iteration
        done = 1 if self.client._game_result is not None else 0
        if done:
            self._reset_lstm_state()

        if self.train_mode:
            self.rollout_buffer.add(
                obs=(image, resources, entities, mask),
                action=action_idx,
                log_prob=log_prob.detach(),
                reward=0.0,     # settled by the next observation, or by on_end
                done=done,
                value=value.detach(),
                lstm_state=prev_lstm_state,
                action_mask=action_mask,
            )
            self.rollout_buffer.add_policy_extras(
                ACTION_TYPE_FOR_ACTION[action_idx],
                ACTION_LOCAL_INDEX[action_idx],
                target,
                action_params=action_params if self.enable_coords else None,
                param_log_prob=param_log_prob if self.enable_coords else None,
                param_target=self._compute_param_targets(action_idx) if self.enable_coords else None,
            )
            if len(self.rollout_buffer) >= self.rollout_size:
                self._pending_update = True

    async def on_end(self, result):
        if result == Result.Victory:
            final_reward = WIN_REWARD
        elif result == Result.Defeat:
            final_reward = LOSS_REWARD
        else:
            final_reward = TIE_REWARD
        # The last step's reward is the result; nothing of the shaping is paid back.
        last_reward = final_reward
        if self._last_action is not None:
            self._log_step(self.step, *self._last_action, last_reward)

        if self.train_mode and len(self.rollout_buffer.rewards) > 0:
            self.rollout_buffer.rewards[-1] += last_reward
            self.rollout_buffer.dones[-1] = torch.as_tensor(
                1.0,
                dtype=torch.float32,
                device=self.rollout_buffer.device,
            )
        last_metrics = self._prev_metrics or {}
        episode_reward_sum = self._episode_reward_sum + last_reward
        episode_reward_count = max(1, self._episode_reward_count)
        self._episode_stats = {
            "env/final_reward": float(final_reward),
            # Φ and the trade balance at the last observation: how the game went apart
            # from its result.
            "env/final_potential": self.final_potential(),
            "env/trade_balance": last_metrics.get("value_killed", 0.0) - last_metrics.get("value_lost", 0.0),
            "env/episode_avg_reward": float(episode_reward_sum / episode_reward_count),
            "env/result": float(1 if result == Result.Victory else 0),
            "env/ppo_updates_in_episode": float(self._ppo_updates_in_episode),
            "env/episode_length": float(self.step + 1),
        }
        self._episode_reward_sum = 0.0
        self._episode_reward_count = 0
        # The finished game stays in the buffer, its last step marked done, and the next
        # game's steps follow it: PPO updates only on full rollouts of rollout_size steps,
        # never on a game's leftover. A due update runs at the next game's first step.
