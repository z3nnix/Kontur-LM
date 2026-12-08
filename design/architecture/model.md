# Kontur-Core

Kontur-Core - рекуррентно-ассоциативный трансформер без softmax-attention. 32 одинаковых слоя, `d_model=3072`, каждый слой: Pre-RMSNorm → Gated DeltaNet-2 → residual, затем Pre-RMSNorm → SwiGLU-FFN → residual. Все крупные линейные матрицы - тернарные [BitLinear b1.58](bitlinear.md). Состояние модели - константная матрица на голову на слой; длина контекста не влияет на память. Модель: **Kontur-3B**. `задано`

## Гиперпараметры модели

| Параметр | Значение | Статус |
| --- | --- | --- |
| `d_model` | 3072 | `задано` |
| `n_layers` | 32 | `задано` |
| `n_heads` | 24 | `задано` |
| `d_head` (`d_k`=`d_v`) | 128 | `задано` (референс GDN-2 `head_dim=128`) |
| `key_dim`=`value_dim` | 3072 | `задано` |
| `expand_v` | 1.0 | `задано` |
| `num_v_heads` | 24 (= `n_heads`, GVA выключен) | `задано` |
| `d_ff` SwiGLU | 5120 | `задано` (см. [sizing.md](sizing.md)) |
| conv `k` | 4, causal, depthwise, без bias, SiLU | `задано` (референс `conv_size=4`, `conv_bias=False`) |
| `RMSNorm ε` | 1e-5 | `задано` (референс `norm_eps=1e-5`) |
| позиционка | нет (ни RoPE, ни ALiBi) | `задано` |
| масштаб запроса | `1/√d_k` | `проверено` (референс `scale=1/√head_dim`) |
| embedding tying | untied `lm_head` | `задано` |
| `n_vocab` | 32768 (+ 64 спецтокенов внутри) | `задано` ([kontur-tok](../training/tokenizer.md)) |
| dropout | 0 (pretrain) | `задано` |
| sequence length (train) | фиксируется в [optimization.md](../training/optimization.md); рекурсия работает любой длины | `задано` |

## Структура слоя

Обозначения: `x` - вход слоя; `h = RMSNorm(x)`.

```text
x ──┬──────────────────────────────────────────── residual ──┐
    │                                                         │
    RMSNorm → GatedDeltaNet2(h) ──────────────────────────────(+)
                                                              │
    ├──────────────────────────────────────────── residual ──┐│
    │                                                        ││
    RMSNorm → SwiGLU-BitLinear FFN ──────────────────────────(+)→ out
```

**Gated DeltaNet-2 (sequence mixer), `h` → `kd=3072`:**

```text
q = L2(RMSconv(q_proj(h)))            # q_proj → kd, short conv k=4, silu, L2-norm
k = L2(RMSconv(k_proj(h)))            # k_proj → kd, short conv k=4, silu, L2-norm
v =      conv(v_proj(h))              # v_proj → vd=3072, short conv k=4, silu
g = -A·softplus(f_proj(h)+dt_bias)    # channel-wise log-decay; f_proj low-rank 3072→128→3072; fp32; α=exp(g)∈(0,1]
b = sigmoid(b_proj(h))                # erase gate ∈(0,1)^{3072}; b_proj полноранговая
w = sigmoid(w_proj(h))                # write gate ∈(0,1)^{3072}; w_proj полноранговая
# per head (24 × 128); state S ∈ R^{128×128} fp32:
S ← (I - k (b⊙k)^T) Diag(exp(g)) S + k (w⊙v)^T
o = S q / √128                        # per head
o = o_norm(o, gate=g_proj(h))         # RMSNorm + SiLU-gate (g_proj low-rank 3072→128→3072+bias); per head 128
o = o_proj(o)                         # → d_model
```

Полный вывод и ориентация - [gdn2.md](gdn2.md). Размеры проекций референса `NVlabs/GatedDeltaNet-2/lit_gpt/gdn2.py` сверены; см. [sizing.md](sizing.md).

**SwiGLU FFN (channel mixer):** `out = down( silu(gate(x)) ⊙ up(x) )`, `gate/up: d_model→d_ff`, `down: d_ff→d_model`, все BitLinear b1.58, `d_ff=5120`. Pre-RMSNorm перед блоком.

## Что отсутствует намеренно

- **Никакого softmax-attention.** Ни один слой не использует KV-кэш; контекст живёт в `S_t`. `задано`
  - hybrid +SWA 1–3 слоя - **эксперимент**, не в базе; см. [evaluation.md](../evaluation.md). `требует эксперимента`
- **Никакой позиционки.** Порядок кодируется рекурренцией + short conv. `задано`
- **Никакой кросс-токенизаторной дистилляции** на логитах; см. [training/distillation.md](../training/distillation.md). `задано`

## Precision policy

Подробно - [sizing.md](sizing.md); здесь суть.

**Обучение:**
- вычисления bf16; **fp32 shadow master**; fp32 grads + AdamW; **fp32 `S_t`** и fp32 gate-вычисления (`g`, sigmoid, softplus, cumulative sums); conv bf16; `A_log`/`dt_bias` fp32; `norm_eps=1e-5`. `задано`
- фаза-1 smoke локально на RTX 3050 8GB: bf16/fp16, малые батчи + gradient accumulation + activation checkpointing. `задано`

**Инференс (`konturd`):**
- тернарные веса + INT8 per-token активации; **bf16-исключения** ([bitlinear.md](bitlinear.md)); **fp32 `S_t`** + conv-буферы; snapshot fp32 (или bf16-вариант); output bf16. `задано`

## Что гарантировано конструкцией vs что проверяется

**Гарантировано:** память `O(1)`; линейный prefill `O(T·…)` vs квадратичный; размер `S_t`; отсутствие KV-кэша; синтаксис Телеграфа через FSM (отдельно); снапшот копируем.

**Не гарантировано:** качество recall/дословное воспроизведение; семантическая корректность патчей; стабильность `‖S_t‖` на очень длинном контексте; качество тернарного 3.575B на ~70B. Меряется в [evaluation.md](../evaluation.md); стабильность - [gdn2.md](gdn2.md).

## Ограничения

- Чисто рекуррентная модель слабее на **точном воспроизведении далёкого текста**; внешний индекс + `<|peek|>` обязателен.
- См. проблему стабильности GDN-2 в [gdn2.md](gdn2.md).
