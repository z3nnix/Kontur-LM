# Kernels

Fused CUDA-kernels `konturd`. Цель - не упираться в полосу памяти и CPU. **v1 reuse** готовых kernels + свой склеивающий код; свои kernels - точечно. `задано`. Цифры скорости - [hardware.md](hardware.md) `цель→замер`.

## BitLinear (decode + prefill)

- **decode (один токен):** читать **packed триты**, распаковывать на лету, **add/sub INT8-активации**; `γ`-rescale → bf16 out. **Нули пропускаются** (разреженность ~35–40% `не проверено`, замер). `задано`
- **INT8 per-token absmax** после RMSNorm. **INT8 tensor cores sm_86.** `задано`
- **bf16-исключения** читаются как есть. **`lm_head` bf16 ~201 МБ/токен** при декоде - главный не-тернарный поток; см. [hardware.md](hardware.md); weight-tying - эксперимент.
- **chunked prefill:** быстрый проход по репозиторию; chunk **C=64**; `chunk_gdn2`. `проверено`
- **packing** [packing.md](packing.md).

## Gated DeltaNet-2

- **`chunk_gdn2`** (chunkwise WY, C=64, training + длинные) и **`fused_recurrent_gdn2`** (token-by-token decode). `проверено` (референс)
- per-head state `S ∈ R^{128×128}` fp32 = **64 КБ**.
- **64 КБ в SRAM/shared memory.** sm_86: shared mem per SM ~100 КБ, **дефолт 48 КБ/block**, максимум **~99–100 КБ/block** только через `cudaFuncAttributeMaxDynamicSharedMemorySize`. 64 КБ **помещается**, но нужен **opt-in** и место под остальное. `проверено`+`оценка` - честно, не «всё влезает без оговорок».
- обновление `Gated Delta Rule-2` на скорости кэша без лишних проходов в глобальную VRAM - `цель`.
- gate-вычисления (`g`, sigmoid, softplus, cumsum) **fp32**; state fp32. `проверено`
- conv k=4 short buffers per q/k/v per layer. `задано`

## FSM constrained decoding

- конечный автомат грамматики Телеграфа **маскирует невалидные логиты до сэмплирования** на границах команд. `задано`
- гарантия **синтаксиса**, не семантики. [agent/telegraf.md](../agent/telegraf.md). `задано`

## RMSNorm / output

- Pre-RMSNorm; output `o_norm` (RMSNorm-SwishGate) + `o_proj`; `norm_eps=1e-5`. `проверено`

## Reuse vs свои kernels

```text
v1:      cuDNN Linear Attention (GDN-2) / flash-linear-attention-логика / bitnet.cpp-patterns  +  свой склейка/FSM/snapshots/packing
later:   свои fused BitLinear+GDN-2 CUDA «без зависимостей»
```

`задано`. `flash-linear-attention` (Triton) - для **обучения**/референса; в `konturd`-runtime Triton не требуется.

## Ограничения

- 64 КБ shared + opt-in; не всё гарантированно одним block.
- INT8/trit-unpack throughput замеряется; не утверждаем 150–220 tok/s без бенчмарка.
- свои kernels - большой scope.
