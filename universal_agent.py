#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
UNIVERSAL RL AGENT CORE (v1.3)

Абстрактный фреймворк для обучения PPO-агента.

Ядро не содержит доменной логики: переход среды, награда и риск-критерий
подключаются снаружи через transition_fn / reward_fn / risk_fn.
Демо-функции для запуска лежат в main() и не входят в ядро агента.

v1.2 (аудит 2026-12-23):
  #1  CONFIG_HASH через fields() вместо asdict — убрано падение при импорте
  #2  страховка squeeze(-1) + assert для advantages против [B, B] в PPO-лоссе
  #5  state_encoder_fn(context, agent) — контракт совпадает с README
  #6  сидирование глобальных torch/np RNG — воспроизводимая инициализация весов
  #7  корректная coding-декларация

v1.3 (аудит 2026-12-23):
  #8  РЕГРЕССИЯ v1.2: гвард `not episode_buffer` пропускал 1 элемент, и
      advantages.std() с ddof=1 давал NaN → веса NaN. Возвращён `< 2` —
      это не мёртвый код, а защита от NaN. При нормальном потоке (256)
      гвард не срабатывает.
  #9  _build_state: проверка ndim + приведение 1D-выхода энкодера к [1, D]
      (раньше 1D-энкодер давал 0D-тензоры и хрупкие формы в PPO-лоссе,
      3D-энкодер проходил проверку shape[-1], но ломал squeeze в буфере)
"""

import os
# Должно быть установлено ДО import torch: требуется для
# torch.use_deterministic_algorithms(True) на CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import asyncio
import json
import logging
import hashlib
import time
from dataclasses import dataclass, field, fields  # (#1) fields вместо asdict
from typing import Any, AsyncIterator, Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Beta, Categorical
from pydantic import BaseModel, Field
from dotenv import load_dotenv

try:
    import uvloop
except ImportError:  # Windows: uvloop недоступен, работаем на стандартном цикле
    uvloop = None

load_dotenv()


@dataclass
class Config:
    SEED: int = 42
    DEVICE: str = os.environ.get("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")

    # RL Params
    GAMMA: float = 0.99
    LAMBDA: float = 0.95
    CLIP_EPS: float = 0.2
    LEARNING_RATE: float = 3e-4
    GRAD_CLIP: float = 0.5
    ENTROPY_COEF: float = 0.01

    # Интенсивность: сырой сэмпл Beta в (0, 1) масштабируется в рабочий диапазон
    MAX_ACTION_INTENSITY: float = 0.05

    # Действия и масштабы признаков состояния
    NUM_ACTIONS: int = 3
    CAPACITY_SCALE: float = 1000.0
    REWARD_SCALE: float = 10000.0

    # 3 фичи контекста + нормированная ёмкость + нормированный cumulative_reward
    INPUT_DIM: int = 5

    # System
    BATCH_SIZE: int = 256      # размер буфера до PPO-обновления
    PPO_EPOCHS: int = 4
    BATCH_SIZE_PPO: int = 64
    MODEL_PATH: str = "universal_agent_final.pt"

    CONFIG_HASH: str = field(init=False, repr=False)

    def __post_init__(self):
        # (#1) asdict(self) падал с AttributeError: CONFIG_HASH объявлен с
        # init=False и не имеет значения в момент вызова. Идём по fields().
        payload = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name != "CONFIG_HASH"
        }
        self.CONFIG_HASH = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()


CONFIG = Config()

# (#6) Сидирование глобальных RNG. Без этого nn.Linear инициализируется через
# несидированный глобальный RNG PyTorch — веса не воспроизводимы между прогонами.
# use_deterministic_algorithms на это не влияет (он про операции, не про init).
torch.manual_seed(CONFIG.SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CONFIG.SEED)
np.random.seed(CONFIG.SEED)

# Детерминизм: на CPU строгий режим; на CUDA warn_only (часть операций CUDA
# не имеет детерминированной реализации, строгий режим уронил бы запуск).
if CONFIG.DEVICE == "cpu":
    torch.use_deterministic_algorithms(True)
else:
    torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.benchmark = False

G_GENERATOR = torch.Generator(device=CONFIG.DEVICE).manual_seed(CONFIG.SEED)

if uvloop is not None:
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s - %(levelname)s - %(message)s")


class ContextData(BaseModel):
    features: Dict[str, float]
    action_capacity: float = Field(gt=0)
    timestamp: float = Field(default_factory=time.time)
    metadata: Dict[str, Any] = Field(default_factory=dict)


@dataclass
class ActionResult:
    status: str
    action_id: int
    action_value: float
    action_intensity: float
    outcome: int
    net_reward: float
    logp_intensity: torch.Tensor
    logp_action: torch.Tensor
    value: torch.Tensor
    reward: torch.Tensor


def calculate_gae(rewards: torch.Tensor, values: torch.Tensor, dones: torch.Tensor,
                  gamma: float, lam: float) -> torch.Tensor:
    """GAE с учётом конца эпизода: у терминального шага next_value = 0 и
    накопление advantage обрывается."""
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros_like(values[0])
    n = rewards.shape[0]
    for t in reversed(range(n)):
        done = bool(dones[t])
        if t < n - 1 and not done:
            next_value = values[t + 1]
        else:
            next_value = torch.zeros_like(values[t])
        delta = rewards[t] + gamma * next_value - values[t]
        last_gae = delta + gamma * lam * (0.0 if done else 1.0) * last_gae
        advantages[t] = last_gae
    return advantages


class ActorCritic(nn.Module):
    def __init__(self, input_dim: int, num_actions: int):  # (#3) dunder восстановлен
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.intensity_alpha = nn.Linear(64, 1)
        self.intensity_beta = nn.Linear(64, 1)
        self.action_logits = nn.Linear(64, num_actions)
        self.value = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor):
        hidden = self.shared(x)
        # softplus вместо exp: стабильные alpha/beta без риска переполнения
        alpha = F.softplus(self.intensity_alpha(hidden)) + 1.0
        beta = F.softplus(self.intensity_beta(hidden)) + 1.0
        return (alpha, beta, self.action_logits(hidden)), self.value(hidden)


class UniversalAgent:
    """Универсальный PPO-агент. Ядро не знает предметную область: переход среды,
    награда и риск-критерий приходят снаружи."""

    def __init__(self, transition_fn=None, reward_fn=None, risk_fn=None,
                 state_encoder_fn=None, num_actions: int = CONFIG.NUM_ACTIONS):
        self.cumulative_reward = 0.0
        self.peak_reward = 0.0
        self.episode_buffer = []
        self.num_updates = 0
        self.device = CONFIG.DEVICE
        self.num_actions = num_actions

        self.transition_fn = transition_fn
        self.reward_fn = reward_fn
        self.risk_fn = risk_fn
        self.state_encoder_fn = state_encoder_fn

        self.agent = ActorCritic(input_dim=CONFIG.INPUT_DIM,
                                 num_actions=num_actions).to(self.device)
        self.optimizer = torch.optim.Adam(self.agent.parameters(),
                                          lr=CONFIG.LEARNING_RATE)
        self._input_dim = self.agent.shared[0].in_features
        self._perm_generator = torch.Generator().manual_seed(CONFIG.SEED)

    def _risk_ok(self) -> bool:
        if self.risk_fn is None:
            return True
        return bool(self.risk_fn({
            "cumulative_reward": self.cumulative_reward,
            "peak_reward": self.peak_reward,
            "steps_in_buffer": len(self.episode_buffer),
        }))

    def _build_state(self, context: ContextData) -> torch.Tensor:
        if self.state_encoder_fn is not None:
            # (#5) Контракт по README: вторым аргументом передаётся агент, а не
            # float. Пользователь сам решает, что взять: cumulative_reward,
            # peak_reward и т.д.
            state_vec = self.state_encoder_fn(context, self)
        else:
            feats = [float(v) for v in context.features.values()]
            feats.append(context.action_capacity / CONFIG.CAPACITY_SCALE)
            feats.append(self.cumulative_reward / CONFIG.REWARD_SCALE)
            state_vec = torch.as_tensor(feats, dtype=torch.float32,
                                        device=self.device).unsqueeze(0)

        # (#9) Приводим 1D-выход энкодера к [1, D] и проверяем ndim.
        # Раньше 1D-энкодер давал 0D-сэмплы (Beta(scalar)) и хрупкие формы
        # в PPO-лоссе, а 3D-энкодер проходил проверку shape[-1], но ломал
        # squeeze в буфере.
        if state_vec.ndim == 1:
            state_vec = state_vec.unsqueeze(0)
        if state_vec.ndim != 2 or state_vec.shape[-1] != self._input_dim:
            raise ValueError(
                f"state_encoder_fn должен вернуть [batch, {self._input_dim}], "
                f"получено {tuple(state_vec.shape)}. "
                f"Проверьте state_encoder_fn или состав features."
            )
        return state_vec

    async def step(self, context: ContextData, generator) -> ActionResult:
        if not self._risk_ok():
            zero = lambda: torch.tensor([0.0], device=self.device)
            return ActionResult("HALT", -1, 0.0, 0.0, 0, 0.0,
                                zero(), zero(), zero(), zero())

        state_vec = self._build_state(context)
        (alpha, beta, action_logits), value = self.agent(state_vec)

        intensity_dist = Beta(alpha.squeeze(-1), beta.squeeze(-1))
        raw_intensity = intensity_dist.sample(generator=generator)
        action_intensity = raw_intensity * CONFIG.MAX_ACTION_INTENSITY

        action_dist = Categorical(logits=action_logits)
        action_id = action_dist.sample(generator=generator)

        aid = int(action_id.item())
        inten = float(action_intensity.item())

        outcome = await self._environment_step(context, aid, inten)
        if self.reward_fn is not None:
            net_reward = float(self.reward_fn(context, aid, inten, outcome))
        else:
            net_reward = float(outcome)

        self.cumulative_reward += net_reward
        if self.cumulative_reward > self.peak_reward:
            self.peak_reward = self.cumulative_reward

        reward_tensor = torch.tensor([net_reward], device=self.device)

        logp_intensity = intensity_dist.log_prob(raw_intensity).detach()
        logp_action = action_dist.log_prob(action_id).detach()

        done = bool(context.metadata.get("done", False))

        result = ActionResult(
            status="OK",
            action_id=aid,
            action_value=inten,
            action_intensity=inten,
            outcome=outcome,
            net_reward=net_reward,
            logp_intensity=logp_intensity,
            logp_action=logp_action,
            value=value.squeeze(-1),
            reward=reward_tensor,
        )

        self.episode_buffer.append({
            "state": state_vec.squeeze(0).detach(),
            "action_intensity": raw_intensity.detach(),
            "action_id": action_id.detach(),
            "logp_intensity": logp_intensity,
            "logp_action": logp_action,
            "value": value.detach().squeeze(-1),
            "reward": reward_tensor,
            "done": done,
        })

        if len(self.episode_buffer) >= CONFIG.BATCH_SIZE:
            await self.update()

        return result

    async def _environment_step(self, context: ContextData, action_id: int,
                                intensity: float) -> int:
        """Переход среды. Ядро доменной логики не содержит: если transition_fn
        не задана, шаг невыполним — это контракт, а не заглушка по умолчанию."""
        if self.transition_fn is not None:
            return int(self.transition_fn(context, action_id, intensity))
        raise NotImplementedError(
            "transition_fn не задана: передайте функцию перехода среды "
            "в UniversalAgent(transition_fn=...)"
        )

    async def update(self):
        # (#8) РЕГРЕССИЯ v1.2: гвард `not episode_buffer` пропускал буфер из 1
        # элемента, и advantages.std() с ddof=1 давал NaN → веса NaN.
        # `< 2` — это не мёртвая ветка, а защита от NaN. В штатном потоке
        # update() вызывается при 256 элементах и сюда не доходит.
        if len(self.episode_buffer) < 2:
            return

        states = torch.stack([b["state"] for b in self.episode_buffer])
        actions_intensity = torch.stack([b["action_intensity"]
                                         for b in self.episode_buffer]).squeeze(-1)
        actions_id = torch.stack([b["action_id"]
                                  for b in self.episode_buffer]).squeeze(-1)
        old_values = torch.stack([b["value"] for b in self.episode_buffer])
        rewards = torch.stack([b["reward"] for b in self.episode_buffer])
        old_logp_intensity = torch.stack([b["logp_intensity"]
                                          for b in self.episode_buffer]).squeeze(-1)
        old_logp_action = torch.stack([b["logp_action"]
                                       for b in self.episode_buffer]).squeeze(-1)
        dones = torch.tensor([b["done"] for b in self.episode_buffer],
                             dtype=torch.bool, device=self.device)

        advantages = calculate_gae(rewards, old_values, dones,
                                   CONFIG.GAMMA, CONFIG.LAMBDA)
        returns = advantages + old_values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # (#2) Страховка против broadcasting [B, B]: если advantages когда-нибудь
        # придёт двумерным [N, 1], сжимаем до [N] — иначе ratio[B] * adv[B, 1]
        # даёт [B, B] и PPO-лосс считается по B^2 элементам.
        advantages = advantages.squeeze(-1)
        assert advantages.ndim == 1  # регрессионная защита

        self.num_updates += 1

        for _ in range(CONFIG.PPO_EPOCHS):
            idx = torch.randperm(states.shape[0], generator=self._perm_generator)
            for i in range(0, states.shape[0], CONFIG.BATCH_SIZE_PPO):
                batch = idx[i:i + CONFIG.BATCH_SIZE_PPO]
                (new_alpha, new_beta, new_logits), new_value = self.agent(states[batch])

                new_dist_intensity = Beta(new_alpha.squeeze(-1), new_beta.squeeze(-1))
                new_logp_intensity = new_dist_intensity.log_prob(actions_intensity[batch])
                ratio_intensity = torch.exp(new_logp_intensity - old_logp_intensity[batch])

                new_dist_action = Categorical(logits=new_logits)
                new_logp_action = new_dist_action.log_prob(actions_id[batch])
                ratio_action = torch.exp(new_logp_action - old_logp_action[batch])

                # advantages[batch] — [B], перемножение даёт [B], а не [B, B].
                surr1_i = ratio_intensity * advantages[batch]
                surr2_i = torch.clamp(ratio_intensity, 1.0 - CONFIG.CLIP_EPS,
                                      1.0 + CONFIG.CLIP_EPS) * advantages[batch]
                surr1_a = ratio_action * advantages[batch]
                surr2_a = torch.clamp(ratio_action, 1.0 - CONFIG.CLIP_EPS,
                                      1.0 + CONFIG.CLIP_EPS) * advantages[batch]

                value_loss = 0.5 * F.mse_loss(new_value.squeeze(-1),
                                              returns.squeeze(-1)[batch])
                entropy_bonus = ((new_dist_intensity.entropy()
                                  + new_dist_action.entropy()).mean()
                                 * CONFIG.ENTROPY_COEF)

                loss = (-(torch.min(surr1_i, surr2_i).mean()
                          + torch.min(surr1_a, surr2_a).mean())
                        + value_loss
                        - entropy_bonus)

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.agent.parameters(), CONFIG.GRAD_CLIP)
                self.optimizer.step()

        self.episode_buffer.clear()

    async def shutdown(self):
        torch.save({"agent": self.agent.state_dict(),
                    "config_hash": CONFIG.CONFIG_HASH,
                    "cumulative_reward": self.cumulative_reward}, CONFIG.MODEL_PATH)
        logging.info("Shutdown: модель сохранена (%s) | PPO updates: %d | Total reward: %.2f",
                     CONFIG.MODEL_PATH, self.num_updates, self.cumulative_reward)


async def mock_context_stream() -> AsyncIterator[ContextData]:
    # Детерминированный вход: единый сидированный генератор numpy.
    # Никаких несидированных источников случайности внутри потока нет.
    rng = np.random.default_rng(CONFIG.SEED)
    for i in range(600):
        yield ContextData(
            features={
                "f1": float(rng.random()),
                "f2": float(rng.normal()),
                "f3": float(rng.uniform(0.0, 1.0)),
            },
            action_capacity=float(1000.0 + rng.uniform(0.0, 5000.0)),
            metadata={"step": i, "done": i == 599},
        )
        await asyncio.sleep(0.01)


async def main():
    # Демо-домен живёт ЗДЕСЬ, снаружи ядра агента. Все три функции детерминированы.
    demo_rng = np.random.default_rng(CONFIG.SEED + 1)

    def demo_transition(context, action_id, intensity):
        p_success = 0.5 - intensity * 2.0 + (action_id - 1) * 0.1
        return 1 if demo_rng.random() < p_success else -1

    def demo_reward(context, action_id, intensity, outcome):
        return outcome * intensity * context.action_capacity * 0.01

    # Щедрый порог для демо: прогон должен дойти до конца, HALT-механика
    # проверяется тестами, а не случайно срабатывает здесь.
    MAX_DEMO_DRAWDOWN = 0.9

    def demo_risk_fn(state):
        peak = state["peak_reward"]
        if peak == 0:
            return True
        dd = (peak - state["cumulative_reward"]) / peak
        if dd > MAX_DEMO_DRAWDOWN:
            logging.critical("Risk halt: drawdown %.2f%%", dd * 100.0)
            return False
        return True

    agent = UniversalAgent(transition_fn=demo_transition,
                           reward_fn=demo_reward,
                           risk_fn=demo_risk_fn)
    logging.info("Starting Universal Agent (Mode: Training, config %s)",
                 CONFIG.CONFIG_HASH[:12])

    try:
        async for context in mock_context_stream():
            result = await agent.step(context, G_GENERATOR)
            if result.status == "OK":
                logging.info(
                    "Step %s | Action: %d | Intensity: %.4f | Reward: %.4f | Total: %.4f",
                    context.metadata.get("step", -1), result.action_id,
                    result.action_intensity, result.net_reward, agent.cumulative_reward,
                )
            elif result.status == "HALT":
                logging.critical("System halted by Risk Engine.")
                break
    except Exception as exc:
        logging.error("Fatal error: %s", exc, exc_info=True)
    finally:
        await agent.shutdown()


if __name__ == "__main__":  # (#4) dunder восстановлен
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logging.info("Interrupted by user.")
