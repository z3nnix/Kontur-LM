# Оптимизация и обучаемость

AdamW, μP, bf16 + fp32 shadow, STE, chunkwise; checkpointing под Colab-отказоустойчивость. Конкретные числовые значения LR и т.п. помечены `требует эксперимента`, если не сверены с референсом; **не выдумываются**.

## Оптимизатор

**AdamW**, fp32 state, поверх **fp32 shadow master**; shadow обновляется оптимизатором, квантование только в forward. `проверено`

| Параметр | Значение | Статус |
| --- | --- | --- |
| `β1, β2` | стандартные AdamW (обычно 0.9 / 0.95–0.999); фиксируются | `требует эксперимента` |
| `ε` | 1e-8 | `оценка` |
| `weight_decay` | фиксируется; **no-wd** для `A_log`, `dt_bias`, norms, biases, embeddings(по рецепту) | `требует эксперимента` |
| `A_log`,`dt_bias` | no weight decay | `проверено` |
| grad clip | global-norm clip; значение фиксируется | `требует эксперимента` |

## Learning rate и schedule

- **μP (Maximal Update Parameterization).** Init + LR привязаны к ширине; макет `0.3B` → `3B` почти без переподбора. μP-множители (init scale, LR per-param-group, output multiplier) фиксируются. `задано`
- **BitLinear b1.58.** **Повышенный стартовый LR** + **cosine decay почти в ноль** в конце для стабилизации знаков тернарных весов. `задано`
- warmup (степень/длина); peak LR; end LR ~0; число шагов; токены на шаг. Конкретные значения - `требует эксперимента`, подбираются на макете 0.3B (смысл μP).
- фаза-1 bf16 smoke → затем STE; фаза-2 LR-политика отдельно. `задано`

## Батчинг и sequence length

- `seq_len` (train) фиксируется; рекурсия работает любой длины. `задано`
- batch size (sequences); **gradient accumulation** (нужно на малых картах/Colab; не снижает memory state); tokens-per-step. `требует эксперимента`
- chunked: **chunkwise WY C=64** для параллельной загрузки tensor cores; Triton `flash-linear-attention`. `проверено`

## Precision

- bf16 вычисления; **fp32 shadow master**; fp32 grads + AdamW; **fp32 `S_t`** + fp32 gate-вычисления; `A_log`/`dt_bias` fp32; `norm_eps=1e-5`. `задано` ([architecture/model.md](../architecture/model.md))
- фаза-1 локально на RTX 3050 8GB: **bf16/fp16, малые батчи + gradient accumulation + activation checkpointing**. `задано`
- **activation checkpointing** снижает память активаций (ценой пересчёта); не снижает state. `задано`

## Checkpointing (устойчивость Colab)

Фаза-2 идёт в **Google Colab, Google AI Pro, 200 CCU/мес, A100 40/80GB или L4; нет background; сессия ~12h при активной вкладке**. Пайплайн с рождения под частые чекпоинты и resume. `задано`

**Сохраняется:** `проверено`+`задано`

```text
fp32 shadow master weights
+ AdamW state (m, v) + step
+ LR-scheduler state
+ RNG state
+ позиция в shard'е (индекс shard + offset)        # точный resume данных
+ число пройденных токенов / шагов
+ версия kontur-tok + конфиг + μP
```

**Куда:** **Google Drive** (фаза-2). **Частота:** каждые **10–15 мин / N шагов**. **Ротация:** последние N снапшотов (по умолчанию 3; для Drive можно больше). **Auto-resume:** при старте/после обрыва берётся последний валидный чекпоинт. `задано`

Фаза-1 локально: те же поля, локальный диск; частота своя.

## Compute-оценка (фаза-2, честно `цель`, не факт)

```text
≈ N_params(~3.575B) · tokens(~70B) · ~6 FLOPs/param/token   ≈ ~1.5e18 FLOPs   (до учёта ternary/distillation)
```

- тернарность снижает **инференс**-cost и часть обучения, но shadow+AdamW+grads полные; distillation добавляет работу. `оценка`
- **GPU-часы/CCU не утверждаются** без замера на A100/L4; ~12h-сессии + resume + restart-overhead; **200 CCU/мес** лимит - планировать число сессий. `цель`
- оценка пересчитывается после фазы-1 (tokens/sec на макете).

## Память обучения (см. sizing.md)

`fp32 shadow ~14 ГБ + AdamW ~28 ГБ + grads ~14 ГБ ≈ 56 ГБ + активации`. **A100-80GB база**; A100-40 погранично; **L4 24GB недостаточно** без 8-bit optimizer / CPU-offload / sharding. **Фаза-1 0.3B** помещается в RTX 3050 8GB. `оценка` - [architecture/sizing.md](../architecture/sizing.md)

## Воспроизводимость

seed; детерминированный порядок шардов; версия `kontur-tok`; конфиг; μP; **resume byte-точный** по позиции в шарде. `задано`

## Ограничения

- тернарный 3.575B на ~70B + distillation - `не проверено`; STE «залипание»; `‖S_t‖`-стабильность GDN-2 ([architecture/gdn2.md](../architecture/gdn2.md)); абляции в [evaluation.md](../evaluation.md).
- нет background на Colab → строго auto-resume; риск потери не-checkpointed прогресса.
