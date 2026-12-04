# konturd - инференс-демон

**C11 + CUDA**, без Python, компактный нативный демон; общение с клиентом по **UNIX-сокету `/run/kontur.sock`**. Стандартный `llama.cpp` здесь лишний груз: он заточен под 4–8-битные веса и **растущий KV-кэш**. `задано`

## Что делает

- загружает Kontur-3B (packed триты + bf16-исключения);
- token decode + chunked prefill; **Gated DeltaNet-2** рекурсия; **BitLinear**; **RMSNorm+SiLU**; FSM constrained decoding Телеграфа;
- **state snapshotting**: `STATE_FORK`, `STATE_RESTORE`, `STATE_SAVE` (`.kstate`); пул снапшотов; [state.md](state.md);
- socket-протокол с клиентом (`kontur-cli`); отвечает на команды Телеграфа; [agent/telegraf.md](../agent/telegraf.md).

## Почему не llama.cpp / llama-server

| | Kontur `konturd` | llama.cpp-подобные |
| --- | --- | --- |
| Веса | **1.58-бит триты** + INT8; ~1.2 ГБ | 4–8-бит |
| Контекст | **O(1) `S_t`, нет KV-кэша** | растущий KV-кэш |
| Память | константа ~55 МБ состояния | растёт с длиной |
| Snapshots | `STATE_FORK/RESTORE/SAVE` | копия KV-кэша (дорого/хрупко) |
| Протокол | Телеграф + FSM | JSON/произвольный |
| Сборка | C11+CUDA, **без Python** | см. проект |

`задано`. Архитектура `llama.cpp` не подходит без переделки; `konturd` пишется под рекуррентное состояние + триты.

## «Без зависимостей» = без Python, не «всё с нуля»

- **C11 + CUDA, никакого Python.** `задано`
- **v1 reuse + свой C11/CUDA.** kernels из **cuDNN Linear Attention** (поставляет **GDN-2**-kernels), **flash-linear-attention** (Triton-логика; но в runtime konturd Triton не нужен - это для обучения/референса), **bitnet.cpp** (trit-unpack/INT8-паттерны); свой код для **склейки, trit-unpack, FSM, snapshots, socket**. `задано`
- **Полностью свои fused-kernels «без единой зависимости»** - позже, точечно. `Next`
- Исходный замысел «konturd C11+CUDA без единой зависимости от Python» сохраняется; смысл «no deps» = **не зависеть от Python-рантайма**, не запрет на libcudnn. `задано`

Scope честно: свой fused **BitLinear+trit-unpack+INT8**, **GDN-2 chunk+recurrent**, **FSM**, **snapshots**, **prefill+decode**, **socket** - это объёмный движок; v1 переиспользует готовые kernels, чтобы снизить риск. См. [kernels.md](kernels.md).

## Precision

тернарные веса + **INT8 per-token** активации; **bf16-исключения**; **fp32 `S_t`** + conv-буферы; fp32 gate-вычисления; snapshot fp32 (+ba16-вариант); output bf16. [architecture/bitlinear.md](../architecture/bitlinear.md), [architecture/model.md](../architecture/model.md). `задано`

## Socket API (команды)

Сводка; полная семантика - [state.md](state.md) + [agent/telegraf.md](../agent/telegraf.md) + [agent/kontur-cli.md](../agent/kontur-cli.md).

```text
# генерация/протокол
SUBMIT <telegraf>          # подать ввод; получить поток/ответ + tool-запросы
STREAM …                   # стриминг токенов
# состояние
STATE_FORK [name]          # клонировать текущее состояние → id
STATE_RESTORE <id>         # откатить к снапшоту
STATE_SAVE <path.kstate>   # дамп на SSD
STATE_LOAD <path.kstate>   # загрузить снапшот
# прочее
RESET                      # обнулить состояние
```

Точные имена/поля/форматы фиксируются в реализации; `задано` минимальный набор `STATE_*`. `требует реализации`

## Фоновый режим

Малый footprint (~1.3 ГБ база + workspace; состояние + пул снапшотов), чтобы не мешать редактору/Wayland/сборкам/3D. **Цель, не факт**; [hardware.md](hardware.md). `цель`

## Ограничения

- scope `konturd` большой; v1 reuse снижает риск; свои kernels - позже.
- `.kstate` byte-точный restore - тест; версия модели/токенизатора в метаданных.
- FSM гарантирует синтаксис, не семантику; sandbox для `<|build|>` в `kontur-cli`.
