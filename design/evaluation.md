# Оценка

Eval-harness + абляции + hardware-замеры. **Никаких утверждений без замера.** Все цифры в других документах, не помеченные `проверено`, - `цель`/`оценка`/`не проверено`. `задано`

## Что разделяем

- **Гарантировано конструкцией:** O(1)-память; линейность prefill; размер `S_t`; отсутствие KV-кэша; ранг-один правки; порядок decay→erase→write; chunkwise-эквивалентность; синтаксис Телеграфа через FSM; снапшот копируем.
- **Проверяется экспериментом:** всё остальное - качество, recall, стабильность `‖S_t‖`, тернарность+GDN-2, скорость, VRAM, fork-and-verify, сравнения с внешними моделями.

## Математическая верификация (гейтится фазой-1)

- тест-векторы GDN-2: один шаг `S_0=0`; `α=1,b=w=β·1` → **KDA-совпадение**; **chunkwise vs recurrent** на случайном входе; `‖k‖=1`. [architecture/gdn2.md](architecture/gdn2.md)
- эквивалентность `α S + β(v−αSk)kᵀ = αS(I−βkkᵀ)+βvkᵀ` (GDN-1).
- BitLinear: квантование/STE юнит-тесты; roundclip; per-token absmax.

## Бенчмарки качества

Единый harness; на **одной машине** для сравнений.

| Область | Что мерим |
| --- | --- |
| Компилируемость | доля патчей, собравшихся; `gcc`/`clang`/`go build`/`cargo`; hidden tests; **pass@1 / pass@k** |
| Код | C/C++/Go/Rust-патчи; SWE-style задачи; FIM; multi-key retrieval; применимость `@@`-якорей; `<|peek|>`-эффект |
| Длинный контекст | **RULER** (S-NIAH / MK-NIAH); retrieval на 32K/128K/200K; `‖S_t‖`; loss vs длина; **O(1)-скорость** vs длина; **repo 100K–200K токенов** |
| State-tracking | parity; вложенность скобок; переключения состояний (motiv. `allow_neg_eigval`); multi-key retrieval |
| Язык | perplexity; holdout; `kontur-tok`-версия; контаминация |
| Агент | траектории Телеграф; fork-and-verify; `.kstate`; sandbox-безопасность |

Конкретные target-числа фиксируются после baseline; **не выдумываются**. Сравнение с внешними моделями (вкл. семейство Qwen и др.) - **только на одном железе, без утверждения их цифр**; точные имена/версии внешних моделей не подтверждаются здесь.

## Hardware-замеры (цель→замер; см. inference/hardware.md)

```text
tok/s decode (RTX 3050 8GB);   prefill tok/s vs длина (chunked)
VRAM weights + state + workspace;   peak VRAM
fork/clone ms (STATE_FORK; copy-engine);   STATE_SAVE/RESTORE ms;   .kstate size
‖S_t‖ vs t;   loss-стабильность;   conv-буферы
trit-unpack throughput;   INT8-kernel throughput;   % zeros;   bf16 lm_head read/token
O(1): tok/s @ 1K vs 200K - ровно?
```

## Абляции

База vs вариант; один фактор за раз; зафиксированные seeds; holdout.

| Группа | Абляции |
| --- | --- |
| Архитектура | **GDN-1 vs GDN-2**; **`Stable Gated DeltaNet-2`**; **pure vs hybrid+SWA (1–3)**; `allow_neg_eigval` (`b→b·2`); conv on/off; `1/√d_k`; output-norm; `d_ff`; `n_heads`; `n_layers` |
| Тернарность | **ternary on/off** (`bf16`); `b1.58` vs 1.58; **`bf16-b/w`** (b_proj/w_proj bf16 vs ternary); **weight tying**; `lm_head`; `f/g_proj` rank; **INT8-act** on/off; `STE`; `AbsMax/AbsMean`; LR; **μP** on/off |
| Обучение | **distillation on/off**; sequence-level vs logit-KL(same-tok); `k`/`T`/`λ`; token budget; data mix; FIM; seq-len; `d_ff`; schedule; warmup; wd; `bf16 vs fp16`; activation checkpointing |
| Протокол | **FSM on/off**; `<|peek|>` on/off; patch-якоря; sandbox; **fork-and-verify** on/off; `G`; `.kstate` on/off; repo-warmup; **Telegraf vs JSON** |
| Инференс | `I2_S` vs 5-трит; fused vs не; chunked prefill C; fp32 vs bf16-state; snapshot pool; reuse vs own kernels |

## Критерии фальсификации (когда признаём, что идея не работает)

Явно отделяем от целей. Идея/подход отвергается, если:

- **GDN-2:** нестабильность `‖S_t‖`/loss на длинном контексте; recall не проходит порог; `Stable GDN-2` нужен для базы; hybrid+SWA даёт большой выигрыш → pure-O(1) не оправдано.
- **Ternary+GDN-2:** качество `Kontur-3B` на ~70B + distillation не дотягивает до порога при любом разумном LR; STE не сходится; `bf16`-вариант значимо лучше; `bf16-b/w` нужен.
- **Hardware-цели:** измеренный tok/s < цели; VRAM > бюджета; трит-unpack/INT8 не дают выигрыша; `lm_head`-чтение доминирует; fork не <… мс; `.kstate` не восстанавливается точно.
- **Телеграф:** FSM не ловит семантические ошибки достаточно (нужна отдельная проверка); патчи регулярно не применяются; `<|peek|>` не компенсирует recall; JSON-харнес не хуже.
- **RLVR:** reward-hacking не контролируется; pass@k не растёт; hidden tests обходятся; sandbox недостаточен.
- **Дистилляция:** не даёт выигрыша над CE; конфликт токенизаторов/хранение делает logit-KL непрактичным; `distillation on/off` равен.
- **konturd:** reuse-библиотеки не дают нужной скорости/функционала; свои kernels не окупают scope; «без зависимостей» критично.

## Анти-контаминация

- holdout; проверка пересечения с бенчмарками; hidden tests immutable; не утекать eval в обучение/distillation/sandbox; версионировать `kontur-tok`; seeds.

## Воспроизводимость

seed; детерминированный порядок данных; версия токенизатора; конфиг; μP; чекпоинты; sandbox-образ; команды замера; **`.kstate` byte-точный restore** (тест).

## Ограничения

- ничего не `проверено` до замера; `цель`/`оценка`/`не проверено` честно помечены;
- внешние модели - только same-machine сравнение; не утверждаем их цифры/версии.
