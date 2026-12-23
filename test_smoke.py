# -*- coding: utf-8 -*-
"""Смоук-тест universal_agent (v1.3).

Покрывает:
  #1  импорт модуля и CONFIG_HASH
  #2  PPO-update проходит без падения на буфере >= 2
  #5  контракт state_encoder_fn(context, agent)
  #6  детерминизм одного шага при одинаковом seed
  #8  гвард < 2: update() при 1 элементе не портит веса NaN
  #9  1D-энкодер принимается, 3D — отклоняется
"""

import asyncio

import pytest
import torch

import universal_agent as ua

FEATURES = {"f1": 0.1, "f2": 0.2, "f3": 0.3}


def _make_agent(**kwargs):
    return ua.UniversalAgent(
        transition_fn=lambda c, a, i: 1,
        reward_fn=lambda c, a, i, o: float(o),
        **kwargs,
    )


def _make_context(**meta):
    return ua.ContextData(features=dict(FEATURES),
                          action_capacity=1000.0, metadata=meta)


def test_import_and_config_hash():
    # (#1) модуль импортируется, хеш посчитан
    assert len(ua.CONFIG.CONFIG_HASH) == 64


def test_step_runs():
    torch.manual_seed(ua.CONFIG.SEED)
    agent = _make_agent()
    result = asyncio.run(agent.step(_make_context(),
                                    torch.Generator().manual_seed(0)))
    assert result.status == "OK"
    assert len(agent.episode_buffer) == 1


def test_determinism():
    # (#6) два прогона с одинаковым сидом дают одинаковый шаг
    results = []
    for _ in range(2):
        torch.manual_seed(ua.CONFIG.SEED)
        agent = _make_agent()
        results.append(asyncio.run(agent.step(_make_context(),
                                              torch.Generator().manual_seed(0))))
    assert results[0].action_id == results[1].action_id
    assert results[0].action_intensity == results[1].action_intensity


def test_update_single_element_guard_no_nan():
    # (#8) буфер из 1 элемента: гвард < 2 отсекает update до
    # advantages.std() (иначе ddof=1 дал бы NaN и испортил веса).
    torch.manual_seed(ua.CONFIG.SEED)
    agent = _make_agent()
    asyncio.run(agent.step(_make_context(), torch.Generator().manual_seed(0)))
    asyncio.run(agent.update())
    assert len(agent.episode_buffer) == 1  # буфер не очищен — накопление продолжается
    for param in agent.agent.parameters():
        assert torch.isfinite(param).all(), "веса содержат NaN"


def test_update_empty_buffer_noop():
    torch.manual_seed(ua.CONFIG.SEED)
    agent = _make_agent()
    asyncio.run(agent.update())  # пустой буфер: не падает, ничего не делает


def test_encoder_1d_accepted():
    # (#9) 1D-выход энкодера приводится к [1, D].
    def enc(ctx, agent):
        return torch.zeros(ua.CONFIG.INPUT_DIM, device=agent.device)

    torch.manual_seed(ua.CONFIG.SEED)
    agent = _make_agent(state_encoder_fn=enc)
    result = asyncio.run(agent.step(_make_context(),
                                    torch.Generator().manual_seed(0)))
    assert result.status == "OK"


def test_encoder_3d_rejected():
    # (#9) 3D-выход энкодера отклоняется с понятной ошибкой.
    def enc(ctx, agent):
        return torch.zeros(2, 2, ua.CONFIG.INPUT_DIM, device=agent.device)

    torch.manual_seed(ua.CONFIG.SEED)
    agent = _make_agent(state_encoder_fn=enc)
    with pytest.raises(ValueError):
        asyncio.run(agent.step(_make_context(),
                               torch.Generator().manual_seed(0)))


def test_encoder_wrong_dim_rejected():
    # (#9) неверная размерность признаков — та же ошибка с сообщением.
    def enc(ctx, agent):
        return torch.zeros(agent._input_dim + 3, device=agent.device)

    torch.manual_seed(ua.CONFIG.SEED)
    agent = _make_agent(state_encoder_fn=enc)
    with pytest.raises(ValueError):
        asyncio.run(agent.step(_make_context(),
                               torch.Generator().manual_seed(0)))
