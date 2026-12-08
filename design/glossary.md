# Глоссарий

| Термин | Определение |
| --- | --- |
| Kontur | Проект. |
| Kontur-3B | Модель ~3.575B параметров на Kontur-Core. |
| Kontur-Core | Рекуррентно-ассоциативная архитектура: 32 слоя, Gated DeltaNet-2 + SwiGLU BitLinear, O(1)-состояние. |
| Gated DeltaNet (GDN-1) | Линейное attention с gated delta rule; `S_t = α_t S_{t-1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`; `α∈(0,1)`, `β∈(0,1)`. |
| Gated DeltaNet-2 (GDN-2) | `S_t = (I − k_t (b_t ⊙ k_t)ᵀ) D_t S_{t-1} + k_t (w_t ⊙ v_t)ᵀ`; channel-wise `D_t=Diag(α_t)`; `b_t∈(0,1)^{d_k}`, `w_t∈(0,1)^{d_v}`; arXiv:2605.22791. |
| KDA | Kimi Delta Attention: channel-wise decay `D_t`, scalar `β_t`; GDN-2 наследует `D_t`, делит `β` на `b/w`. |
| `S_t` | Рекуррентное состояние головы `∈ R^{d_v×d_k}` (128×128); ассоциативная память `k→v`; fp32. |
| `α_t` / decay gate | `α=exp(g)∈(0,1]`, per-key-channel затухание старого состояния. |
| `b_t` / erase gate | Канальный вентиль стирания на key-оси; sigmoid `b_proj`. |
| `w_t` / write gate | Канальный вентиль записи на value-оси; sigmoid `w_proj`. |
| `β_t` | Базовый GDN-1 скалярный write-strength; `β∈(0,1)`. |
| delta rule | Онлайн-шаг градиентного спуска по `½‖S k_t − v_t‖²`; стереть старое по `k`, записать `v`. |
| short conv | Причинная depthwise свёртка k=4 на Q,K,V. |
| L2 norm | `‖k_t‖₂=1` (и `q`); устойчивость рекурсии. |
| `o_t` | Выход головы `S_t q_t / √d_k`; далее RMSNorm + SiLU-gate + `o_proj`. |
| chunkwise WY | Параллельная chunk-форма рекуррентности, WY-представление; C=64. |
| `chunk_gdn2` | Triton chunkwise-kernel GDN-2 (train/длинные). |
| `fused_recurrent_gdn2` | Triton token-by-token decode kernel GDN-2. |
| BitLinear b1.58 | Тернарный линейный слой `{-1,0,+1}`, ~1.585 бит/вес. |
| AbsMean | `γ=mean|W|`, `roundclip(W/γ)`. |
| AbsMax INT8 | Per-token 8-bit активации после RMSNorm. |
| STE | Straight-Through Estimator для квантования в forward. |
| shadow weights | fp32 master-копия весов; квантование только в forward; оптимизатор на shadow. |
| μP | Maximal Update Parameterization; init+LR от ширины; 0.3B→3B. |
| bf16-исключения | Эмбеддинги, `lm_head`, conv, `f_proj`, `g_proj`, `o_norm`, `A_log`, `dt_bias`, biases. |
| kontur-tok | Byte-level BPE 32768 + 64 спецтокенов; FIM; версионируется. |
| FIM | Fill-in-the-middle; зарезервированные спецтокены. |
| `.bin` | Плоские uint16 mmap-шарды, претокенизированы локально. |
| AdamW | Оптимизатор; fp32 state; `A_log`/`dt_bias` no weight decay. |
| pretrain | Фаза-2 ~70B качественных токенов + distillation. |
| distillation | Sequence-level + CE; logit-KL только same-tokenizer. |
| SFT | Supervised fine-tuning на траекториях Телеграф, фильтр по компиляции. |
| RLVR | Reinforcement Learning with Verifiable Rewards; компилятор/тесты как судья. |
| GRPO | Group Relative Policy Optimization; `G=8`, бинарная награда. |
| konturd | C11+CUDA инференс-демон; UNIX-сокет `/run/kontur.sock`. |
| Телеграф | Плоский протокол агента вместо JSON; спецтокены; FSM. |
| constrained decoding | Маскирование невалидных логитов до сэмплирования по FSM грамматики. |
| `<|think|>` | Канал рассуждения. |
| `<|grep|>`,`<|peek|>`,`<|patch|>`,`<|build|>` | Команды Телеграфа: поиск, чтение фрагмента, патч, сборка. |
| patch по якорям | Короткие контекстные вставки `@@`, не переписывание файлов целиком. |
| `<|peek|>` | Повторное чтение фрагмента/символа перед `<|patch|>`. |
| sandbox | Изоляция сборки/тестов; `<|build|>` не выходит за разрешённое. |
| STATE_FORK | Клонирование состояния (снапшота). |
| STATE_RESTORE | Откат к снапшоту. |
| STATE_SAVE | Дамп состояния в `.kstate`. |
| `.kstate` | Бинарный снапшот `S_t`+conv всех слоёв; fp32 ~50МБ + ~5МБ. |
| `repo.kstate` | Прогретый снапшот скелета репозитория. |
| fork-and-verify | Ветвление 4–6 гипотез, проверка компилятором/тестами, откат упавших. |
| I2_S | Упаковка тритов 4/байт, 2 бита/вес. |
| 5-трит/байт | `3^5=243≤256`, 1.6 бита/вес, таблица распаковки. |
| sm_86 | Архитектура RTX 3050 (GA107); shared mem 48КБ дефолт/~99–100КБ opt-in; INT8 TC. |
| O(1) | Состояние/декод не растут с длиной контекста; качество recall отдельно. |
| Stable Gated DeltaNet-2 | Стабилизация GDN-2: symmetric erasure + decay-regulated writing; arXiv:2611.34051; эксперимент. |
| allow_neg_eigval | Референс-флаг GDN-2 `b→b·2`, `b∈(0,2)`; по умолчанию выключен. |
| `цель`/`проверено`/`оценка`/`не проверено`/`требует эксперимента`/`задано` | Статусы в документах; см. [README.md](README.md). |
