# Sizing - параметры, состояние, VRAM

Точная раскладка Kontur-3B. Числа посчитаны по формулам из референсного `NVlabs/GatedDeltaNet-2/lit_gpt/gdn2.py` + SwiGLU + эмбеддинги; `оценка`, перепроверяется после реализации точным `sum(p.numel())`. Цифры VRAM - `оценка`, `цель→замер`; см. [inference/hardware.md](../inference/hardware.md).

Конфиг: `d_model=3072`, `n_layers=32`, `n_heads=24`, `d_head=128`, `key_dim=value_dim=3072`, `expand_v=1`, `num_v_heads=24`, `d_ff=5120`, `n_vocab=32768`, conv k=4 без bias, untied `lm_head`, GDN-2 reference-структура, ternary-набор из [bitlinear.md](bitlinear.md). RMSNorm `ε=1e-5` (параметр на каждый norm).

## Per-layer: GDN-2 block

| Проекция | Размер | Кол-во | Статус | Ternary |
| --- | --- | --- | --- | --- |
| `q_proj` | 3072→3072 | 9,437,184 | `проверено` | да |
| `k_proj` | 3072→3072 | 9,437,184 | `проверено` | да |
| `v_proj` | 3072→3072 | 9,437,184 | `проверено` | да |
| `o_proj` | 3072→3072 | 9,437,184 | `проверено` | да |
| `b_proj` | 3072→3072 | 9,437,184 | `проверено` | да (baseline; alt bf16) |
| `w_proj` | 3072→3072 | 9,437,184 | `проверено` | да (baseline; alt bf16) |
| `f_proj` low-rank | 3072→128 + 128→3072 | 786,432 | `проверено` | нет (bf16) |
| `g_proj` low-rank | 3072→128 + 128→3072 + bias 3072 | 789,504 | `проверено` | нет (bf16) |
| `q_conv1d` k=4 | depthwise 3072×4 | 12,288 | `проверено` | нет |
| `k_conv1d` k=4 | depthwise 3072×4 | 12,288 | `проверено` | нет |
| `v_conv1d` k=4 | depthwise 3072×4 | 12,288 | `проверено` | нет |
| `o_norm` (RMSNorm-SwishGate) | per-head 128 | 128 | `проверено` | нет |
| `A_log` | per-head 24 | 24 | `проверено` | нет (fp32, no-wd) |
| `dt_bias` | per-channel 3072 | 3,072 | `проверено` | нет (fp32, no-wd) |
| Pre-RMSNorm | 3072 | 3,072 | `оценка` | нет |
| **итого GDN-2/слой** | | **58,242,200** | `проверено`+ | |

(58,239,128 из кода референса + 3,072 Pre-RMSNorm, если считать её в слое. `оценка`)

## Per-layer: SwiGLU FFN

`d_ff=5120`, `3·d_model·d_ff = 47,185,920`. Pre-RMSNorm перед FFN - +3,072. Все три матрицы ternary.

| Матрица | Размер | Кол-во | Ternary |
| --- | --- | --- | --- |
| `gate` | 3072→5120 | 15,728,640 | да |
| `up` | 3072→5120 | 15,728,640 | да |
| `down` | 5120→3072 | 15,728,640 | да |
| **итого FFN** | | **47,185,920** | `оценка` |

## Точный итог

Посчитано по формулам (не запуском модели); `оценка`, сверить `sum(p.numel())`. RMSNorm-параметры (`2·d_model`/слой + финальный) учтены в bf16.

```text
d=3072; L=32; H=24; dh=128; kd=vd=3072; k=4; rank=128; dff=5120; vocab=32768

ternary per-layer =
    Wq + Wk + Wv + Wo            4 · 3072²            = 37,748,736
  + b_proj + w_proj              2 · 3072²            = 18,874,368
  + SwiGLU gate/up/down          3 · 3072 · 5120      = 47,185,920
  =                                                     103,809,024

bf16 per-layer =
    f_proj                       3072·128 + 128·3072  =    786,432
  + g_proj                       3072·128 + 128·3072  =    786,432
  + g_proj bias                  3072                 =      3,072
  + convs (q,k,v short-conv)     3·4·3072             =     36,864
  + o_norm                       128                  =        128
  + A_log                        24                   =         24
  + dt_bias                      3072                 =      3,072
  + RMSNorm ×2                   2 · 3072             =      6,144
  =                                                     1,622,168

emb          vocab·d             = 100,663,296   (bf16)
lm_head      vocab·d             = 100,663,296   (bf16, untied)
final RMSNorm                    =       3,072   (bf16)

ternary total = 32 · 103,809,024              = 3,321,888,768   ≈ 3.322B
bf16 total    = 32 · 1,622,168 + 201,326,592 + 3,072
                                              =   253,239,040   ≈ 0.253B
TOTAL                                          = 3,575,127,808   ≈ 3.575B
```

Итог ~**3.575B всего**; имя `Kontur-3B`. `sum(p.numel())` checked-in; conv buffer details verify in implementation. (Точность конв-буферов зависит от реализации cache; reference хранит q,k,v conv_state k-1.)

## Сводная таблица

| Группа | Параметры | Доля | Ternary/BF16 | VRAM packed (~) |
| --- | --- | --- | --- | --- |
| `q/k/v/o`,`b`,`w` GDN-2 | ~1.810B | ~48% | ternary | ~0.36 ГБ |
| SwiGLU FFN | ~1.510B | ~40% | ternary | ~0.30 ГБ |
| embeddings + `lm_head` | 201.3M | ~5.5% | bf16 | ~0.40 ГБ |
| `f_proj`+`g_proj`+conv+norm+`A`/`dt` | ~52.3M | ~1.5% | bf16/fp32 | ~0.10 ГБ |
| **Всего** | **~3.575B** | 100% | **~3.322B ternary + ~0.253B bf16** | **~1.17 ГБ весов** |

`оценка`.

## Ternary vs bf16 сплит (baseline)

```text
ternary ~3.322B → VRAM ≈ 3.322e9 · 1.6/8 ≈ 0.66 ГБ   (+ γ-scales, metadata)
bf16    ~0.253B → VRAM ≈ 0.253e9 · 2   ≈ 0.51 ГБ
weights total   ≈ 1.17 ГБ
```

Вариант `bf16-b/w` переносит `b_proj`/`w_proj` (~0.30B) в bf16 → веса ~1.7 ГБ; компенсировать `d_ff↓` или принять размер. `не проверено`

## Выбор `d_ff`

Типичный SwiGLU `d_ff = 8/3·d_model = 8192`. С референсным GDN-2 (полноранговые `b_proj/w_proj`) `d_ff=8192` → **~4.4B**. Чтобы попасть в ~3.575B при `n_layers=32` → **`d_ff=5120`**. Цена: меньше FFN-ёмкость; качество - абляция `d_ff`. `задано` + `требует эксперимента`

Альтернативы (не база): `d_ff=8192` + `weight tying`; `d_ff=8192` + low-rank `b/w`; tied + `d_ff=5632`. `не проверено`

## Состояние `S_t` (рекуррентная память)

Per head `S ∈ R^{d_v×d_k} = 128×128`. Per layer `n_heads·128·128 = 196,608`. Per model `n_layers·n_heads·128·128 = 768·16,384 = 12,582,912` элементов.

```text
S_t fp32:  12,582,912 · 4 B = 50,331,648 B ≈ 50.3 MB
conv k=4:  per layer q,k,v short-conv buffers (k-1)   ~ +5 MB
total ≈ ~55 MB fp32    |    ~28 MB bf16-state + conv
```

**не растёт** с длиной контекста (ни на 10K, ни на 200K). `оценка`. Per-head 64 КБ fp32 помещается в SRAM sm_86 - [inference/kernels.md](../inference/kernels.md).

Снапшот `.kstate` = `S_t` + conv всех слоёв + метаданные ≈ ~55 МБ fp32. `оценка` - [inference/state.md](../inference/state.md).

## VRAM-бюджет (инференс, RTX 3050 8GB)

```text
weights         ~1.17 ГБ        (packed + scales + bf16-исключения)
+ S_t + conv    ~0.06 ГБ        (~55 МБ; ×N снапшотов в пуле - опция)
+ workspace     активации / INT8 / scratch / kernel workspace   (замерить)
≈ ~1.3 ГБ база + workspace   →   цель ~оставить ~6.5 ГБ свободно
```

`цель→замер`. `lm_head` bf16 ~201 МБ весит в `weights`, но **читается каждый токен** при декоде - [inference/hardware.md](../inference/hardware.md). `оценка`

## Обучение: память (НЕ равна инференсу)

Тернарность удешевляет **инференс**, не обязательно **обучение**.

```text
fp32 shadow master   ~3.575B · 4 ≈ 14 ГБ
AdamW m + v          2 · 14      ≈ 28 ГБ
grads                ~3.575B · 4 ≈ 14 ГБ   (или bf16-grads ~7 ГБ)
                              ~56 ГБ под параметры/состояние + активации
```

- **A100-80GB - база**; A100-40GB погранично; **L4 24GB недостаточно** без 8-bit optimizer / CPU-offload / sharding. `оценка`
- activation checkpointing снижает активации; gradient accumulation не снижает state. См. [training/optimization.md](../training/optimization.md).
- **Фаза-1 0.3B локально на RTX 3050 8GB** - помещается с малыми батчами + accumulation. `задано`

## μP-масштабирование

`0.3B` макет (`d_model=1024`, `n_layers=24`; μP привязывает init+LR к ширине) → `3B`. Локальный 0.3B smoke → основная 3B на Colab почти без переподбора. `задано` ([bitlinear.md](bitlinear.md))

## Ограничения

- Числа `оценка`, не `проверено`; точный `sum(p.numel())` после реализации.
- Точный размер conv-буферов зависит от реализации cache. `оценка`
- VRAM `цель→замер`; сравнение потребления - на реальном железе.
