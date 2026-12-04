# Железо и скорость

Целевое: **RTX 3050 8GB desktop**, GA107, **sm_86**, **224 ГБ/с**, INT8 tensor cores, CUDA. `konturd` фоном. **Все цифры - `цель→замер`, не факт.** `задано`

## RTX 3050 (конкретика)

- **desktop 8GB**: GA107, 224 ГБ/с. `задано`
- **laptop-варианты** RTX 3050 - отдельно (часто 4 ГБ, ниже полоса); цифры только после замера. `не проверено`
- **sm_86.** shared mem per SM ~100 КБ; **дефолт 48 КБ/block**, макс **~99–100 КБ/block** opt-in; **INT8 tensor cores.** 64 КБ per-head помещается с opt-in. [kernels.md](kernels.md). `проверено`
- `konturd` таргетирует эту карту; **не только 3050** - нативный CUDA. `задано`

## VRAM-бюджет (8 ГБ)

```text
weights ~1.17–1.5 ГБ packed (+scales)
+ S_t + conv ~55 МБ (+ пул снапшотов; .kstate на SSD опция)
+ workspace (INT8/scratch/kernel/activations)
≈ ~1.3 ГБ база + workspace  →  цель ~6.5 ГБ свободно под редактор/Sway/сборки/браузер/3D
```

`цель→замер`. Сравнение с универсальной ~9B 4–8-битной моделью на 8 ГБ - **только same-machine**, без утверждения её цифр. [evaluation.md](../evaluation.md).

## Модель скорости декода (честно; `цель→замер`)

Декод одного токена ограничен **полосой памяти**: читаются веса + состояние. Грубый потолок:

```text
per token reads:
  ternary weights ~0.66 ГБ (packed)  
  + bf16 lm_head  ~0.201 ГБ          ← НЕ квантован! читается каждый токен
  + bf16 exclusions ~0.05 ГБ
  + S_t/conv ~0.05 ГБ
≈ ~0.9–1.1 ГБ/токен
```

```text
потолок 224 ГБ/с ÷ ~1.0 ГБ/токен ≈ ~200 tok/s   (идеально, 100% полосы)
```

**Заявленная `~150–220 tok/s` - `цель`, не измерено.** Реальная полоса kernel'а < 100%; INT8/trit-unpack; `lm_head`-чтение; conv; FSM; `o_norm`; `lm_head`-GEMV. Ожидаемо ниже потолка; **бенчмарк на железе**. `цель`

- **bf16 `lm_head` ~201 МБ/токен** - существенная часть потока; **weight tying** / ternary `lm_head` - эксперимент ([architecture/bitlinear.md](../architecture/bitlinear.md)). `не проверено`
- **O(1):** tok/s **не падает** с длиной контекста; prefill linear (chunked C=64); **O(1)-память ≠ O(1)-качество**. Мерить tok/s @1K vs 200K. `цель`

## Prefill

chunked параллельный проход; C=64; линейно; `.kstate` repo-warmup снимает prefill для репо. `задано`. Скорость prefill tok/s vs длина - замер.

## Fork / snapshot latency

`STATE_FORK`/`STATE_RESTORE`: `~55 МБ cudaMemcpy D2D`. Теоретически ~0.25 мс; **realistic ~мс copy-engine**; не `<1 мс` без замера. `STATE_SAVE/LOAD` SSD ~50 МБ. `.kstate`. `цель`. [state.md](state.md).

## Что измерять (чек-лист)

```text
tok/s decode; tok/s prefill vs len; peak VRAM; weights+state+workspace
fork ms; restore ms; save/load ms; kstate size
trit-unpack tok/s; INT8 kernel tok/s; % zeros; lm_head read/token
‖S_t‖; (quality separate; evaluation.md)
reuse vs own kernels A/B
```

## Ограничения

- **ничего не `проверено` до замера на RTX 3050.**
- 224 ГБ/с desktop; laptop/8GB-варианты не гарантированы.
- внешние сравнения - same-machine; цифры не утверждаются.
- `lm_head`-чтение + тернарные+INT8 + FSM + reuse-kernels влияют на реальный tok/s.
