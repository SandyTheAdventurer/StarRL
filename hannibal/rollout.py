"""What PPO trains on: the rollout buffer StarAgent fills during games, and the running
statistics that normalize returns for the critic."""

from typing import Any

import torch


class RunningMeanStd:
    """Running mean and variance of a stream of values, merged batch by batch."""
    def __init__(self, epsilon: float = 1e-4):
        self.epsilon = float(epsilon)
        # What the returns were computed under (StarAgent.apply_curriculum keeps the
        # stage's shaping_scale and gamma here); None until set.
        self.settings: tuple[float, float] | None = None
        self.reset()

    def reset(self):
        """Forget every value seen, in place (agents share this object)."""
        self.mean = torch.zeros((), dtype=torch.float64)
        self.var = torch.ones((), dtype=torch.float64)
        self.count = self.epsilon

    def update(self, x: torch.Tensor):
        if x.numel() == 0:
            return
        x = x.detach().to(dtype=torch.float64, device="cpu")
        batch_mean = x.mean()
        batch_var = x.var(unbiased=False)
        batch_count = x.numel()
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta * delta * self.count * batch_count / total_count
        new_var = m2 / total_count
        self.mean = new_mean
        self.var = new_var
        self.count = float(total_count)

    def normalize(self, x: torch.Tensor, eps: float = 1e-8):
        mean = self.mean.to(dtype=x.dtype, device=x.device)
        var = self.var.to(dtype=x.dtype, device=x.device)
        return (x - mean) / torch.sqrt(var + eps)

    def state_dict(self) -> dict[str, Any]:
        return {"mean": float(self.mean), "var": float(self.var), "count": float(self.count),
                "settings": list(self.settings) if self.settings is not None else None}

    def load_state_dict(self, state: dict[str, Any]):
        self.mean = torch.tensor(state["mean"], dtype=torch.float64)
        self.var = torch.tensor(state["var"], dtype=torch.float64)
        self.count = float(state["count"])
        settings = state.get("settings")
        self.settings = tuple(settings) if settings is not None else None


class RolloutBuffer:
    """The steps of one rollout, stored on `device`. Observations are kept in fp16 to
    halve their memory; the unit-type ids in them stay exact, as fp16 holds every
    integer up to 2048."""
    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.reset()

    def reset(self):
        self.images = []
        self.resources = []
        self.entities = []
        self.masks = []
        self.action_masks = []

        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.values = []

        self.h_states = []
        self.c_states = []

        self.action_types = []
        self.action_locals = []
        self.targets = []
        self.action_params = []
        self.param_log_probs = []
        self.param_targets = []

    def __len__(self):
        return len(self.rewards)

    def drop_unfinished(self):
        """Drop the steps after the last finished game (a game that crashed, say), so they
        are never joined to the next game's. Finished games stay."""
        done_at = [i for i, done in enumerate(self.dones) if float(done) > 0.5]
        keep = done_at[-1] + 1 if done_at else 0
        for name, values in vars(self).items():
            if isinstance(values, list):
                del values[keep:]

    def add_policy_extras(self, action_type: int, action_local: int, target: int,
                          action_params=None, param_log_prob=None, param_target=None):
        """Per-step data for the factorized action, target pointer and parameter heads."""
        self.action_types.append(torch.as_tensor(action_type, dtype=torch.long, device=self.device))
        self.action_locals.append(torch.as_tensor(action_local, dtype=torch.long, device=self.device))
        self.targets.append(torch.as_tensor(target, dtype=torch.long, device=self.device))
        if action_params is not None:
            self.action_params.append(action_params.detach().to(self.device))
            self.param_log_probs.append(param_log_prob.detach().to(self.device))
            self.param_targets.append(param_target.to(self.device))

    def add(self, obs, action, log_prob, reward, done, value, lstm_state, action_mask=None):
        img, res, ent, mask = obs
        self.images.append(torch.as_tensor(img, dtype=torch.float16, device=self.device))
        self.resources.append(torch.as_tensor(res, dtype=torch.float16, device=self.device))
        self.entities.append(torch.as_tensor(ent, dtype=torch.float16, device=self.device))
        self.masks.append(torch.as_tensor(mask, dtype=torch.float16, device=self.device))
        if action_mask is not None:
            self.action_masks.append(torch.as_tensor(action_mask, dtype=torch.bool, device=self.device))

        self.actions.append(torch.as_tensor(action, dtype=torch.long, device=self.device))
        self.log_probs.append(log_prob.detach().to(self.device))
        self.rewards.append(torch.as_tensor(reward, dtype=torch.float32, device=self.device))
        self.dones.append(torch.as_tensor(done, dtype=torch.float32, device=self.device))
        self.values.append(value.detach().to(self.device))

        h, c = lstm_state
        self.h_states.append(h.detach().to(self.device).squeeze(0))
        self.c_states.append(c.detach().to(self.device).squeeze(0))
