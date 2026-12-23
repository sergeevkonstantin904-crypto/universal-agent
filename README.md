**Абстрактный PPO-агент на PyTorch.** Домен подключается снаружи через 4 функции
(transition / reward / risk / state_encoder) — внутри класса нет ни одной доменной
строки. Логистика, финтех, рекомендации, прочее.

## Идея

Классический RL-код — это спагетти из бизнес-логики и алгоритма: среда, награда
и модель переплетены, и на новую задачу всё переписывается заново. `universal-agent`
решает это разделением: ядро агента не знает ничего о предметной области. Всё,
что специфично для задачи, подключается как четыре функции обратного вызова:

| Интерфейс | Что делает |
|---|---|
| `state_encoder_fn` | превращает наблюдение среды в тензор-состояние (что агент «видит») |
| `transition_fn` | как шаг агента меняет среду (динамика домена) |
| `reward_fn` | функция вознаграждения (что считать хорошим) |
| `risk_fn` | оценка риска/ограничений (чего нельзя делать) |

Следствие этой архитектуры: чтобы подключить новый домен — логистика, финтех,
рекомендации, балансировка нагрузки — достаточно написать четыре функции, не трогая
ядро. MVP под новую задачу собирается за 1–2 дня.

## Что внутри ядра

- **PPO** (Proximal Policy Optimization) с клиппированным лоссом и **GAE**
  (Generalized Advantage Estimation) — on-policy обучение с оценкой преимущества
  через λ-разложение.
- **Гибридная политика Beta + Categorical**: непрерывная часть действий моделируется
  бета-распределением (через softplus — численно стабильно, α, β ≥ 1), дискретная —
  категориальным. Один агент и для непрерывных величин (объёмы, ставки, уровни),
  и для выбора из списка (маршрут, действие из меню).
- **Детерминизм и воспроизводимость**: фиксированный seed, детерминированные
  алгоритмы PyTorch, сидирование глобальных torch/np RNG — повторный прогон
  на тех же данных даёт тот же результат.
- **Asyncio**: асинхронный цикл взаимодействия со средой — агент не блокирует
  ввод-вывод при работе с внешними API и потоками событий.
- **Graceful shutdown**: корректное завершение с сохранением чекпоинтов —
  агент можно останавливать и перезапускать без потери прогресса.
- **Структурированное логирование и хранение через aiosqlite-ready контракт**
  и сохранение модели с хешем конфигурации (`CONFIG_HASH`).

## Архитектура

Домены не входят в ядро: агент обращается к ним только через четыре функции.

![Архитектура universal-agent](architecture.png)

*Ядро (PPO + GAE, Beta + Categorical, asyncio, graceful shutdown) связано с доменом
только через интерфейсы `state_encoder_fn`, `transition_fn`, `reward_fn`, `risk_fn`.
Подключить логистику, финтех или рекомендации — значит написать четыре функции;
ядро не меняется.*

## Быстрый старт

```bash
pip install -r requirements.txt
python universal_agent.py
```

Демо-прогон: 600 детерминированных шагов синтетического домена, 2 PPO-обновления
(буферы 256 и 512), сохранение `universal_agent_final.pt`, в логе — `PPO updates: 2`.

Тесты:

```bash
pip install pytest
python -m pytest tests/ -q
```

## Контракты интерфейсов

```python
def state_encoder_fn(context: ContextData, agent) -> Tensor
    # Возвращает [batch, CONFIG.INPUT_DIM]. 1D-выход автоматически
    # приводится к [1, D]; 3D и неверная размерность — ValueError.

def transition_fn(context: ContextData, action_id: int, intensity: float) -> int
    # Переход среды. Без этой функции шаг невыполним: ядро поднимает
    # NotImplementedError с инструкцией — это контракт, а не заглушка.

def reward_fn(context: ContextData, action_id: int,
              intensity: float, outcome: int) -> float
    # Если не задана, наградой считается outcome.

def risk_fn(state: dict) -> bool
    # На вход: {"cumulative_reward", "peak_reward", "steps_in_buffer"}.
    # False останавливает агента (HALT) до передачи следующего контекста.
```

## Гиперпараметры (Config)

| Параметр | Значение | Смысл |
|---|---|---|
| `SEED` | 42 | сид всех генераторов (включая глобальные RNG) |
| `GAMMA` / `LAMBDA` | 0.99 / 0.95 | дисконтирование и λ GAE |
| `CLIP_EPS` | 0.2 | клиппинг PPO |
| `LEARNING_RATE` | 3e-4 | Adam |
| `GRAD_CLIP` | 0.5 | норма градиента |
| `ENTROPY_COEF` | 0.01 | энтропийный бонус |
| `BATCH_SIZE` | 256 | буфер до PPO-обновления |
| `PPO_EPOCHS` | 4 | эпох на буфер |
| `BATCH_SIZE_PPO` | 64 | мини-батч внутри обновления |

## Расширение: свой домен

```python
import asyncio, torch
from universal_agent import UniversalAgent, ContextData

def my_transition(ctx, action_id, intensity):
    return 1  # своя динамика среды

def my_reward(ctx, action_id, intensity, outcome):
    return float(outcome) * intensity

def my_risk(state):
    return True  # свой риск-критерий (например, drawdown-лимит)

agent = UniversalAgent(transition_fn=my_transition,
                       reward_fn=my_reward,
                       risk_fn=my_risk)
```

Новый домен = четыре функции, ядро не меняется.

## Лицензия

MIT — см. [LICENSE](LICENSE).
EADME (1).md…]()
