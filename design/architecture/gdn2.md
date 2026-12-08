# Gated DeltaNet-2 - полная математика памяти

Последовательностный миксер Kontur-Core. Состояние - константная матрица на голову; обновление - один шаг онлайн-оптимизации по ассоциации `S k ≈ v` с затуханием и разведёнными вентилями стирания/записи. Формулы сверены с официальным референсом `NVlabs/GatedDeltaNet-2` (`lit_gpt/gdn2.py`, Triton `gdn2_ops/chunk_gdn2`, `gdn2_ops/fused_recurrent_gdn2`), статья arXiv:2605.22791; база Gated DeltaNet arXiv:2412.06464. `проверено`

## Обозначения

- `T` - длина; `t` - шаг. `d_k=d_v=128`, `n_heads=24`, `n_layers=32`. Всё **per head**; слои независимы.
- `k_t ∈ R^{d_k}`, `v_t ∈ R^{d_v}`, `q_t ∈ R^{d_k}`. `k_t` и `q_t` **L2-нормированы** (`‖k_t‖₂=1`, `‖q_t‖₂=1`).
- `S_t ∈ R^{d_v×d_k}`. `S_0 = 0` (или восстановленный снапшот).
- `α_t ∈ (0,1]^{d_k}` per-key-channel затухание; `D_t = Diag(α_t) ∈ R^{d_k×d_k}`. В референсе `α_t = exp(g_t)`, `g_t = −A·softplus(f_proj(x_t)+dt_bias)`, `A = exp(A_log) ∈ R^{n_heads}` per-head, `dt_bias ∈ R^{d_k}` per-channel, всё **fp32**.
- `b_t ∈ (0,1)^{d_k}` erase gate; `w_t ∈ (0,1)^{d_v}` write gate; sigmoid; `b_proj`, `w_proj` полноранговые.
- `I` - единичная `d_k×d_k`. `⊙` - поэлементно.

## Входной путь (перед рекурсией)

На вход `x_t` (после Pre-RMSNorm слоя):

```text
q'_t = q_proj(x_t); k'_t = k_proj(x_t); v'_t = v_proj(x_t)        # → kd / kd / vd
q_t  = L2( SiLU( causal_conv4(q'_t) ) )                          # k=4, depthwise, без bias
k_t  = L2( SiLU( causal_conv4(k'_t) ) )
v_t  =      SiLU( causal_conv4(v'_t) )
g_t  = -A · softplus( f_proj(x_t) + dt_bias )                    # fp32; f_proj low-rank d→128→kd
b_t  = sigmoid( b_proj(x_t) )
w_t  = sigmoid( w_proj(x_t) )
```

`f_proj` low-rank: `nn.Linear(d,128,bias=False) → nn.Linear(128,kd,bias=False)`. `projections без bias`. `проверено`

## Gated Delta Rule-2 (ядро)

$$S_t = \big(I - k_t (b_t \odot k_t)^\top\big)\, D_t\, S_{t-1} + k_t (w_t \odot v_t)^\top$$

```text
S_t = (I - k_t (b_t ⊙ k_t)^T) · D_t · S_{t-1}  +  k_t · (w_t ⊙ v_t)^T
```

**Порядок операций:** сначала **затухание** `D_t` к `S_{t-1}`, затем **стирание**, затем **запись**. `проверено` (референс: «decay first, then correct»; `S = S*g; kv_mem=...; S += k ⊗ ((v-kv_mem)⊙w)`).

- **Стирание:** `k_t (b_t⊙k_t)^T`. Чтение старого контента идёт по направлению `b_t⊙k_t` (retrieval), а **модификация применяется вдоль `k_t`** (modification); `b_t` делает стирание канально-селективным на key-оси. `проверено`
- **Запись:** `k_t (w_t⊙v_t)^T`, `w_t` масштабирует value-координаты на value-оси. `проверено`
- **Ранг один.** Правка `−(…) + k (w⊙v)^T` не трогает направления, ортогональные `k_t`, на value-стороне, кроме затухания `D_t`. `проверено`

### Связь с delta rule

Один шаг онлайн-градиентного спуска по `½‖S k_t − v_t‖²`. Сначала читаем предсказание из **затухшего** состояния `\bar S = D_t S_{t-1}`, ошибка `v_t − \bar S k_t`, записываем остаток. Полная эквивалентность (для базового GDN-1, `b=w=β·1`, скаляр `α=D=αI`):

```text
S_t = α S_{t-1} + β (v_t − α S_{t-1} k_t) k_t^T
    = α S_{t-1}(I − β k_t k_t^T) + β v_t k_t^T      (GDN-1, ‖k_t‖=1)
```

### Базовый Gated DeltaNet (GDN-1) для сравнения

```text
S_t = α_t S_{t-1} (I − β_t k_t k_t^T) + β_t v_t k_t^T,    α_t ∈ (0,1),  β_t ∈ (0,1) (sigmoid)
```

`S ∈ R^{d_v×d_k}`; `α_t` scalar per-head; ориентация совпадает. `проверено`

**Различия GDN-1 → GDN-2:** (1) `α_t` scalar → **channel-wise `D_t=Diag(α_t)`** (KDA); (2) один `β_t` на стирание и запись → **разведённые `b_t` и `w_t`**; (3) `b_t` делает чтение-для-стирания канальным (`b⊙k`), модификация всё ещё `k_t`; (4) порядок `α(I−βkkᵀ)S + …` → `(I−k bᵀkᵀ) D S + …`. `проверено`

## Выход

```text
o_t (per head) = S_t q_t / √d_k                                   # L2(q), масштаб 1/√d_k
o = o_norm(o, gate)        # RMSNorm per head (ε=1e-5) × SiLU(gate) ; gate = g_proj(x_t)
o = o_proj(o)              # value_dim → d_model
```

`o_norm` = `FusedRMSNormSwishGate(head_dim)`; `g_proj` low-rank `d→128→vd`, **bias на 2-й**; `o_proj` без bias. `проверено`

## Параметры вентилей и численная стабильность

- `A_log` init `log U(1,16)`, fp32, **no weight decay**; `A=exp(A_log)`. `проверено`
- `dt_bias` init inverse-softplus `U(1e-3,1e-1)`, fp32, **no weight decay**. `проверено`
- `g` вычисляется **fp32**; `softplus` стабильный; `α=exp(g)≤1`. `проверено`
- `‖k_t‖=1`, `‖q_t‖=1`. `проверено`
- рекуррентное состояние `S_t` **fp32**; на границах чанков fp32; snapshot fp32. `задано`

## Параллелизация: chunkwise WY (C=64)

Рекуррентность последовательная, но приводится к chunk-матричной форме. Чанк `C=64`; **WY-представление** произведений Householder-подобных `(I − …)`; канальное затухание поглощается в erase-факторы; gate-aware backward. `проверено`

- `chunk_gdn2` - train + длинные; `fused_recurrent_gdn2` - token-by-token decode (авто-выбор `q_len ≤ 64` в eval). `проверено`
- Triton; совместимо с `flash-linear-attention`. `проверено`
- В `konturd` - chunked prefill + token decode; состояние на голову 64 КБ fp32 помещается в SRAM (sm_86, opt-in shared). См. [inference/kernels.md](../inference/kernels.md).

## Полное состояние модели (инференс / снапшот)

```text
S_t:      n_layers × n_heads × d_k × d_v × 4B(fp32) = 32×24×128×128×4 = 50,331,648 B ≈ 50.3 MB
conv:     per layer q,k,v short-conv buffers (k=4-1)   ~ +5 MB
total ≈ ~55 MB fp32   (или ~28 MB bf16-state + conv)
```

**не растёт** с длиной контекста. `оценка` → сверить с реализацией conv-буферов. Размер `.kstate`, STATE_* - [inference/state.md](../inference/state.md). `задано`

## `allow_neg_eigval` (отрицательные eigenvalue)

Родной переключатель референса GDN-2: `allow_neg_eigval=True` → `b_t := b_t·2`, т.е. `b_t ∈ (0,2)^{d_k}`. Отрицательные eigenvalue в `(I − k (b⊙k)^T)` дают дополнительную **state-tracking**-способность (см. arXiv:2411.12537). `w_t` остаётся `(0,1)`. `проверено` (код референса)

**Библиотечный `KonturCore` default выключен** (`b_t ∈ (0,1)`); конкретный запуск смотреть в config. Kontur-0.3B `allow_neg_eigval=true`; Kontur-3B reference `allow_neg_eigval=false`. Изменение Kontur-3B - ablation. `требует эксперимента`

## `β∈(0,2)` - НЕ используем

Ранний черновик предполагал для базового GDN `β_t ∈ (0,2)` (отрицательный eigenvalue `1−β`, parity/скобки). Референсный Gated DeltaNet использует `β∈(0,1)`, референсный GDN-2 - `b,w∈(0,1)`. **Решение:** оставаться на референсных диапазонах; отрицательные eigenvalue берём через **`allow_neg_eigval`** (GDN-2) либо отдельную абляцию; вывод про parity/вложенность - **гипотеза под замер**, не утверждение. `задано`

## Стабильность GDN-2 (важное ограничение)

Ванильный GDN-2 даёт канальное стирание `(I − k (b⊙k)^T)`. Эти erase-операторы **не non-expansive** (несимметричны): directional gains накапливаются по токенам → **экспоненциальный рост `‖S_t‖` даже без новых записей** и провалы обучения на длинном контексте. См. *Stable Gated DeltaNet-2*, arXiv:2611.34051. `проверено`

Следствия для Kontur:
- **O(1)-память ≠ O(1)-качество и ≠ гарантия устойчивости.** Константный размер не значит конечную норму.
- **База - ванильный GDN-2**; **`Stable Gated DeltaNet-2`** (symmetric erasure + decay-regulated residual writing, `O(√T)`-граница роста) - **отдельный эксперимент**. `требует эксперимента`
- Обязательный замер `‖S_t‖` (и loss-стабильность) на длинном контексте; см. [evaluation.md](../evaluation.md).
- `α_t≤1`-затухание и `‖k‖=1` смягчают, но не гарантируют.

## Что гарантировано vs что проверяется

**Гарантировано конструкцией:** `O(1)`-память; линейность; ранг-один правки; `‖k‖=α`-дисциплина; порядок decay→erase→write; chunkwise-эквивалентность; совместимость со снапшотами.

**Проверяется экспериментом:** качество recall/дословное воспроизведение; `‖S_t‖`-стабильность; выигрыш GDN-2 над GDN-1; `allow_neg_eigval`; `Stable GDN-2`; hybrid+SWA; тернарный `b/w`. См. [evaluation.md](../evaluation.md).

## Чек-лист сверки с референсом (`NVlabs/GatedDeltaNet-2`)

- [ ] `S_t = (I − k_t (b_t⊙k_t)ᵀ) D_t S_{t-1} + k_t (w_t⊙v_t)ᵀ`, `D_t=Diag(exp(g_t))`
- [ ] `g = −A·softplus(f_proj(x)+dt_bias)`, `A=exp(A_log)`, `A_log~logU(1,16)`, `dt_bias` inv-softplus `U(1e-3,1e-1)`, fp32, no-wd
- [ ] `b=sigmoid(b_proj)`, `w=sigmoid(w_proj)`, полноранговые `b_proj`/`w_proj`
- [ ] `f_proj` low-rank d→`head_v_dim`→kd; `g_proj` low-rank d→`head_v_dim`→vd + bias; `o_norm` RMSNorm-SwishGate ε=1e-5
- [ ] `q_proj/k_proj/v_proj/o_proj` без bias; short conv k=4 depthwise без bias + SiLU; `use_qk_l2norm=True`
- [ ] `o = S q / √d_k`; `o_norm` + `o_proj`
- [ ] `chunk_gdn2`/`fused_recurrent_gdn2`, C=64, `use_gate_in_kernel=False`, fp32 g, fp32 state
- [ ] `allow_neg_eigval` → `b·2`
- [ ] **тест-векторы:** один шаг `S_0=0`, `S_1=k(v)^T…`; эквивалентность chunkwise vs recurrent на случайном входе; `α=1,b=w=…` → KDA-совпадение (`b=w=β·1` recovers KDA); `S_0=I`, идемпотентность.
