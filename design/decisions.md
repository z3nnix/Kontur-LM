# Решения

Журнал архитектурных решений с ценой компромисса. Статусы как в [README.md](README.md). Формат блока: **Решение / Почему / Цена / Статус**. Конец: `Done / Started / Next`.

## Naming и sizing

- **Проект `Kontur`, модель `Kontur-3B`, архитектура `Kontur-Core`.** Почему: единое имя, убрать разнобой. Цена: нет. `задано`
- **`konturd` / `kontur-cli` / `kontur-tok`; `/run/kontur.sock`; `.kstate`; `.bin`.** `задано`
- **Одно число параметров ~3.575B всего.** ~3.322B ternary + ~0.253B bf16. Цена: ниже. `оценка`, `sum(p.numel())` checked-in; см. [architecture/sizing.md](architecture/sizing.md).
- **d_model=3072, 32 слоя, n_heads=24, d_head=128, d_v=d_k=128.** Как в исходном замысле; сверено с референсом GDN-2 (num_heads/head_dim). `задано`
- **`d_ff` SwiGLU = 5120.** Почему: с референсным GDN-2 (полноранговые `b_proj`/`w_proj`, низкоранговые `f_proj`/`g_proj`) и нетронутыми эмбеддингами `d_ff=8192` даёт ~4.4B; `d_ff=5120` попадает в ~3.575B. Типичный `8/3·d_model=8192` отклонён ради целевого размера. Цена: чуть меньше FFN-ёмкости; качество проверяется абляцией. `задано` + `требует эксперимента`
- **Untied embeddings.** Отдельный `lm_head`, не связанный с таблицей эмбеддингов; оба в bf16. Цена: +100.7M параметров и +~201 МБ VRAM. Альтернатива `weight tying` - эксперимент. `задано`

## Архитектура Kontur-Core

- **Чисто рекуррентно-ассоциативное ядро, без единого слоя softmax-attention.** Цель O(1)-состояние. Цена: слабее дословное recall; компенсируется внешним индексом + `<|peek|>`. `задано`
  - **hybrid + SWA (1–3 слоя sliding-window attention)** - описан как **отдельный эксперимент** в [evaluation.md](evaluation.md), не база; фиксированный кэш, смягчает recall, слегка ослабляет строгое O(1). `требует эксперимента`
- **Блок:** Pre-RMSNorm → GDN-2 (sequence-mixer) → residual; Pre-RMSNorm → SwiGLU-FFN (BitLinear) → residual. `задано`
- **GDN-2 output:** RMSNorm + SiLU output-gate + `o_proj`. `проверено` (референс `o_norm` + `g_proj` + `o_proj`)
- **Без позиционных эмбеддингов / RoPE.** Рекурренция + short-conv дают порядок. `проверено`
- **Short causal conv k=4** на Q, K, V (depthwise, без bias, SiLU), fp32-параметры в bf16. `проверено`
- **q,k L2-нормировка** (`use_qk_l2norm_in_kernel=True`); **`o = S_t q_t / √d_k`** (масштаб `1/√d_k`, в референсе; в исходном черновике было пропущено). `проверено`
- **Precision policy.** Обучение: bf16 вычисления + **fp32 shadow master** + fp32 grads + fp32 AdamW; **рекуррентное состояние и все gate-вычисления (`g`, softmax sigmoid) в fp32**; conv в bf16. Инференс: тернарные веса + INT8-активации; bf16-исключения; **fp32 `S_t`** (+ conv-буферы); snapshot fp32 (или bf16-вариант). `задано`

## Gated DeltaNet-2

- **Ванильный Gated DeltaNet-2** (arXiv:2605.22791, NVlabs, NeurIPS 2026), не модифицированный. `задано`
  - Формула `S_t = (I − k_t (b_t ⊙ k_t)ᵀ) D_t S_{t−1} + k_t (w_t ⊙ v_t)ᵀ`, `D_t = Diag(α_t)`. `проверено`
  - `α_t = exp(g_t) ∈ (0,1]`, per-key-channel (KDA); `g = −A·softplus(f_proj(x)+dt_bias)`, `A=exp(A_log)`, `A_log` init `U(1,16)` log, `dt_bias` init inverse-softplus `U(1e-3,1e-1)`, fp32, no weight decay. `проверено`
  - `b_t ∈ (0,1)^{d_k}` sigmoid `b_proj`; `w_t ∈ (0,1)^{d_v}` sigmoid `w_proj`; `b_proj`/`w_proj` **полноранговые**. `проверено`
  - `f_proj` low-rank (d→128→kd); `g_proj` low-rank (d→128→vd, bias на 2-й); `o_norm` RMSNorm-SwishGate ε=1e-5. `проверено`
  - затухание **перед** правкой; чтение `b⊙k`, модификация `k`; `A_log`/`dt_bias` no weight decay. `проверено`
- **`allow_neg_eigval` → `b→b·2`, `b∈(0,2)`.** Родной переключатель референса GDN-2 для отрицательных eigenvalue/state-tracking. **По умолчанию выключен** (`b∈(0,1)`); включать как абляцию. `требует эксперимента`
  - Это отдельно от базового Gated DeltaNet: там `β∈(0,1)` (sigmoid); **`β∈(0,2)`-расширение не используем** (решение пользователя + референс). `задано`
- **Chunkwise WY, chunk C=64**, `flash-linear-attention`-совместимые Triton-ядра `chunk_gdn2` (train/длинные) + `fused_recurrent_gdn2` (decode); inference fp32-state. `проверено`
- **Стабильность GDN-2.** Известная проблема не-non-expansive erase → рост `‖S_t‖` (см. *Stable Gated DeltaNet-2*, arXiv:2611.34051). База ванильная; **`Stable GDN-2` (symmetric erasure + decay-regulated writing) - отдельный эксперимент**; замер `‖S_t‖` в evaluation. `задано` + `не проверено`

## Тернарность (BitLinear b1.58)

- **BitLinear b1.58 `{-1,0,+1}`** для всех крупных линейных матриц. `задано`
- **Ternary-набор (baseline):** `W_Q, W_K, W_V, W_O`, **`b_proj`, `w_proj`**, SwiGLU (`gate/up/down`). `задано` + `не проверено` (BitNet+GDN-2 не публиковано)
  - **bf16-исключения:** таблица эмбеддингов, `lm_head`, short conv, **низкоранговые `f_proj`/`g_proj`**, `o_norm`, `A_log`, `dt_bias`, output-bias. `задано`
  - Референсный GDN-2 имеет полноранговые `b_proj`/`w_proj`; помещать их в bf16 дороже по VRAM; тернарный `b/w` - гипотеза под абляцию `bf16-b/w`. `не проверено`
- **Квантование весов AbsMean** per-tensor; **γ + ε**. `проверено`
- **Квантование активаций per-token AbsMax INT8** после RMSNorm, clip [-128,127], scale `127/(max|x|+ε)`. `проверено`
- **STE** на квантовании весов; **fp32 shadow master weights**; квантование применяется в forward, градиент течёт на shadow. `проверено`
- **`allow_neg_eigval`.** `KonturCore` default `false`. `kontur-0.3b.yaml`, `kontur-0.3b-sft.yaml`, `kontur_launch` Kontur-0.3B - `true`. `kontur-3b.yaml` - `false`. Proxy-замер, 300 шагов, `allow_neg_eigval=true`: с `false` `‖S_t‖` bf16 растёт до 8.4e3 на 4K и 7.0e11 на 16K; с `true` - 1.05e3 / 0.97e3 / 1.04e3 на 4K/16K/32K. Kontur-3B `true` требует ablation. `проверено` proxy; Kontur-3B `требует эксперимента`.
- **μP (Maximal Update Parameterization)** инициализация + LR привязаны к ширине; макет 0.3B → 3B почти без переподбора. `задано`
- **Higher LR + cosine→~0** для стабилизации знаков тернарных весов; фаза-1 bf16 smoke → STE. `задано`

## Токенизатор

- **kontur-tok: byte-level BPE, 32768 токенов.** `задано`
- Корпус обучения токенизатора: `85% code + 10% tech_docs_reasoning + 5% russian`, то же production mix `data_streaming`. Tokenizer-only mix отдельно не задаётся. `checked-in`
- **64 зарезервированных спецтокена** под FIM + агентный протокол Телеграф. `задано`
- FIM; версионирование токенизатора (влияет на дистилляцию и воспроизводимость). `задано`

## Данные

- **mmap uint16 `.bin`-шарды**, претокенизация локально. `задано`
- Плотный отфильтрованный код + синтетические разборы алгоритмов/архитектуры + траектории агента; holdout/контаминация. `задано`
- Конкретный смесь/корпус и фильтры фиксируются в [training/data.md](training/data.md). `требует эксперимента`

## Обучение

- **4 фазы:** (1) 0.3B: локальный proxy-gate (часы) + pretrain 2B токенов на Colab (STE с нуля); (2) фаза-2 на 3B Colab (pretrain + distillation), **~70B качественных токенов**, μP; (3) SFT Телеграф 50–100K по успешной компиляции; (4) RLVR/GRPO. `задано`
- **Token budget ~70B** (около Chinchilla 20×N для ~3.575B; distillation-подвыборка внутри); стартовать с фазы-1, число проверяется по loss/оценке. `цель`
- **Оптимизатор AdamW**, fp32; LR/schedule/warmup/grad-clip/seq-len/batch - в [training/optimization.md](training/optimization.md); μP-множители. `задано`
- **Checkpointing:** fp32-shadow + AdamW + позиция в шарде; **Colab: на Google Drive каждые 10–15 мин / N шагов, auto-resume**, ротация N; ~12h-сессии, нет background. `задано`
- **Distillation = sequence-level + CE.** Учитель генерирует/фильтрует текст + разборы + патчи. **Logit-KL только если учитель на том же `kontur-tok`.** forward-KL top-k хранение/streaming. `задано`
- **SFT:** траектории Телеграф, фильтр по успешной сборке/тестам. `задано`
- **RLVR/GRPO:** `G=8`, бинарная награда собралось+тесты, sandbox, hidden tests, anti-reward-hacking, KL/clip; детали в [training/rlvr.md](training/rlvr.md). `задано`

## MVP Kontur-0.3B (младшая модель)

- **Цель MVP:** полная младшая модель `0.3B` (код + Телеграф) на Colab, без `konturd`/FSM/RLVR. `задано`
- **Размерности:** `d_model=768`, `n_layers=32`, `n_heads=6`, `d_head=128`, `d_ff=1664`, ~299.2M; `configs/kontur-0.3b.yaml` - источник истины, та же схема конфига, что у 3B. `задано`
- **Железо:** pretrain 0.3B на Colab (A100/L4); локально RTX 3050 - только proxy-gate (реальные данные 50–100 МБ). 2B токенов локально нереально (~13 дней). `задано`
- **Тернарность:** STE с нуля, один проход; bf16-warmup не нужен - на proxy-gate STE не хуже bf16 (loss -0.62 на 300 шагах). `задано` + `проверено`
- **Бюджет:** старт 2B токенов, шарды строятся на 10B для расширения без пересборки. `задано`
- **SFT-данные:** реформат публичных code/agent-траекторий + 100 сид-примеров + процедурная синтетика; учитель не обязателен. `задано`
- **Агент MVP:** Python-раннер (`grep`/`peek`/`patch`/`build`, sandbox, валидатор + повтор); `konturd`/FSM/Go и RLVR - после первой модели. `задано`
- **Eval MVP:** holdout CE, FIM, compile rate, pass@1 на подмножестве, format validity, patch apply, build ok. `задано`

## Инференс konturd

- **C11 + CUDA, без Python.** Нативный демон, UNIX-сокет. `задано`
- **v1 reuse + свой C11/CUDA:** kernels из **cuDNN Linear Attention** (есть GDN-2) / **flash-linear-attention** / **bitnet.cpp**; свой код для склейки, trit-unpack, FSM, snapshots. «Без Python» ≠ «без C-библиотек». `задано`
  - Полностью свои kernels «без зависимостей» - позже, точечно. `Next`
- **State snapshotting:** `STATE_FORK / STATE_RESTORE / STATE_SAVE`, `.kstate`; fp32 ~50 МБ + conv; clone `цель` мс → измерить copy-engine. `задано` + `цель`
- **`.kstate` repo-warmup** ~50 МБ skeleton → instant restore. `задано`
- **Trit packing:** baseline `I2_S` 2-бит; компактнее **5 тритов/байт** (`3^5=243≤256`, 1.6 бит); таблица распаковки. `задано` + `не проверено`
- **Fused kernels** BitLinear + trit-unpack + INT8; chunked prefill + token decode; **64 КБ/голова fp32 в SRAM** (sm_86 opt-in shared, дефолт 48КБ/макс ~99–100КБ); рекуррентное состояние fp32. `задано`
- **Цели скорости `цель→замер`, не факт:** ~150–220 tok/s; VRAM ~1.2 ГБ + workspace; **учитываем bf16 `lm_head` ~201 МБ/токен**; prefill chunked; нули пропускаются. См. [inference/hardware.md](inference/hardware.md). `цель`

## Агентная среда + Телеграф

- **kontur-cli на Go или C.** `задано`
- **Протокол Телеграф вместо JSON.** Плоская строковая грамматика + спецтокены; **constrained decoding FSM** в `konturd`. `задано`
- **Гарантия синтаксиса, не семантики.** `<|peek|>` перед `<|patch|>`; patch по якорям; **sandbox `<|build|>`**; tool-results канал; escaping. `задано`
- **fork-and-verify.** `STATE_FORK`, 4–6 гипотез, каждая → компилятор/тесты, выбор скомпилировавшейся, **откат упавших веток из состояния**, чистая история успеха / сжатая сводка ошибки. `задано` + `цель`
- **Патчи по якорям**, не переписывание файлов целиком. `задано`
- **`.kstate` repo-warmup**; ctags/LSP-индекс символов. `задано`
- grammar + FSM + test-векторы в [agent/telegraf.md](agent/telegraf.md). `задано`

## Оценка

- **Eval-harness + абляции**; свои target-числа; бенчмарки; hardware-замеры; **критерии фальсификации**; `Stable-GDN-2`, `hybrid+SWA`, `β/allow_neg_eigval`, `ternary on/off`, `bf16-b/w`, `d_ff`, `tying`, `distillation`, `μP`, `FSM`, `.kstate`, `fork-and-verify`. См. [evaluation.md](evaluation.md). `задано`
- Сравнения с внешними моделями только на одной машине; без утверждения цифр. `задано`

## Done / Started / Next

- **Done:** решения закрыты; структура `design/`; математика GDN-2 сверена с референсом; точная sizing-раскладка; naming; precision; план обучения; выбор железа.
- **Started:** наполнение всех `design/**/*.md`.
- **Next:** проверка чек-листа скилла `docs`; фаза-1 smoke; реализация `kontur-tok`; reference-сверка kernels; eval-harness; hardware-замеры.
