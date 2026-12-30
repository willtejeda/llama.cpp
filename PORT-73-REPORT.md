# Patch 73: opt-in sm_60 h256 prefill attention

## Scope and attribution

Ported only `fa_pf_kernel` from `73-p60-fattn-prefill-h256.patch`, checked against the applied `ggml/src/ggml-cuda/p60-fa.cu` in `/home/will/Inference/llama-cpp-sbendhiba`.

- `ggml/src/ggml-cuda/p60-fa-prefill.cu`: fused prefill kernel, a reduced parameter struct, and eligibility/launch helper. The patch repository's full MIT notice (`Copyright (c) 2026 shinbunbun`) and patch attribution are retained here.
- `ggml/src/ggml-cuda/p60-fa-prefill.cuh`: one try-launch entry point.
- `ggml/src/ggml-cuda/fattn.cu`: include and early return in the internal FA dispatcher, before GEMM/Q4P/tile/vector selection.
- `tests/test-backend-ops.cpp`: CPU-reference comparison cases for GQA=8, h256, F16 KV, T=6/7/8/75/128/2048, partial KV tiles, and both ordinary and permuted cache views. These cases were added for later GPU execution, not run here.

The existing CMake glob includes the new `.cu`/`.cuh`; no build-system edits or new dependencies were needed. All edited files are inside this worktree. No commit, push, stash, checkout, or branch change was made.

## What serves this case today

With the existing defaults, a masked h256, GQA=8, F16-KV attention operation with 2048 query columns and 2048 KV positions on P100 takes `ggml_cuda_flash_attn_ext_tile`, specifically `flash_attn_tile<256,256,4,8,false>` (default F16 template types).

Evidence from this tree:

- `fattn.cu`: Pascal selects the tile backend for this prefill case; vector is not the many-query path, and MMA requires newer hardware.
- `fattn-tile.cuh`: with a mask, no ALiBi, GQA=8, and KV length divisible by `FATTN_KQ_STRIDE`, it groups 8 query heads and uses 32 columns per block, hence 4 query tokens per block. At h256 this uses 256 threads and 64-key tiles.
- `fattn-gemm.cu`: the default-on GEMM path requires at least 128 query columns AND at least 4096 KV positions. Thus 2048 prompt tokens on an otherwise empty cache do not select it. Longer cached contexts, environment overrides, or a different GQA ratio can select a different baseline.
- For short/non-divisible KV lengths, the existing tile selector can use a non-GQA tile instead; the specific template above describes the stated 2048/2048 case.

Compact causal masks are enabled by default from 32 tokens in `llama-kv-cache.cpp`. At 2048 KV positions, `fattn.cu` already expands that I32 mask to F16 before calling the internal dispatcher. The new hook runs after this conversion, so the normal compact-mask short-context prefill can use it. The expansion itself is unchanged.

## Why the source path is faster

The 62 ms versus 172 ms numbers are the user's measurements of the two original trees, not measurements of this port. The following mechanisms explain the expected direction, not a verified timing attribution:

| Aspect | Existing h256 tile path | Patch 73 prefill |
| --- | --- | --- |
| QK arithmetic | FP16 products widened and accumulated in FP32 through `ggml_cuda_mad` | Four independent HFMA2 chains per row; half reductions folded into FP32 after each 32 head dimensions |
| Work tile | 4 queries x 8 GQA heads, 64 keys | 4 queries x 8 GQA heads, 32 keys |
| Memory organization | Generic shared-memory Q/K/V machinery | Transposed Q/probability tiles, vectorized 128-bit loads, K/V sharing one buffer, V prefetch during QK and next-K prefetch during PV |
| PV accumulation | Half2 partials folded into FP32 after each 64-key tile | Half2 partials folded into FP32 after each 32-key tile |
| Launches/scratch | Can scan the mask, split KV across blocks, then launch a combine kernel | One fused attention launch; no split/combine or global score/probability scratch |
| GEMM | Not selected at the default 2048-KV threshold; at >=4096 KV the alternative uses separate cuBLAS QK/PV calls, softmax and accumulation launches per KV head/chunk | No cuBLAS calls; both matrix products are tiled inside the kernel |

The new kernel uses 256 threads and 34 KiB of shared memory per block. It skips a 32-key tile only when every participating row has `-INFINITY` mask entries there. It is not a tensor-core, DP4A, bf16, or persistent kernel.

## Dispatch conditions

The helper returns false without launching unless ALL these conditions hold:

1. `GGML_CUDA_P60_FA_PREFILL` is exactly `1`. Unset, `0`, or any other value disables it. The value is cached per process; restart between A/B runs.
2. NVIDIA CUDA compute capability is exactly 6.0. HIP, MUSA, and builds with flash attention disabled decline it.
3. Q, K, and V head dimensions are all 256. Q and output are F32; K and V are F16.
4. GQA ratio is exactly 8, with matching K/V head counts and KV lengths. Other ratios retain the existing path.
5. Query columns T > 6, matching the source prefill branch. There is no source-imposed upper prefill threshold; this port also requires T <= INT_MAX-4 and 0 < KV length <= INT_MAX-32 for safe integer indexing. KV heads must be in 1..65535 for CUDA grid Y.
6. A dense additive F16 mask is present, contiguous across keys, large enough for KV length x T, broadcast across heads and sequences. Finite additive biases and `-INFINITY` entries are handled by the kernel. An I32 compact mask is never read by this kernel directly.
7. One sequence/batch only: Q/K/V/output `ne[3] == 1`, mask `ne[2] == ne[3] == 1`.
8. No attention sinks (`src[4]`), no indexed KV rows (`src[5]`), zero ALiBi/max_bias, and zero logit softcap.
9. Head elements are contiguous. Q base/query/head strides are 8-byte aligned; K/V base/token/head strides are 16-byte aligned; output base/head/token strides are 16-byte aligned. Mask base/row stride are half-aligned. Output shape is `[256, query_heads, T, 1]`.

Token/head strides need not be packed: aligned permuted and cache-view layouts are supported, as in the source. The port adds explicit integer/grid bounds, output batch validation, mask alignment checks, and rejection of this tree's indexed-KV feature.

The hook precedes the normal GEMM selection for F16 masks. There is one intentionally unchanged earlier shortcut: if an original compact I32 mask already qualifies for the existing compact-mask GEMM path (normally T >= 128 and KV >= 4096), that path runs before the internal dispatcher. To exercise the port at such long contexts, use full masks (`LLAMA_KQ_MASK_COMPACT_MIN=2147483647`) or disable GEMM. At 2048 KV positions the default shortcut does not qualify.

On rejection, the original dispatch and all existing `GGML_CUDA_FA_GEMM`, `GGML_CUDA_FA_Q4P`, `GGML_CUDA_FA_TILE_Q4_0`, and `GGML_CUDA_FA_VEC_*` settings retain their behavior. No existing kernel, allocator policy, or environment default was changed. Already-planned backend workspace may remain allocated; the new kernel itself needs no pool scratch.

## Not ported

No decode, T<=6/MTP-verify, split-decode reduction, persistent, mega-attention, mega-layer, norm/RoPE, quantized-KV, model-specific graph fusion, or external SASS kernels. No `p60-mega.cuh`, `p60-mt.cuh`, or other source-fork infrastructure was copied. No compact-mask decoder was added.

## Numerical caveats

- This is deliberately NOT numerically identical to this tree's tile path or the CPU F32 reference. Source arithmetic/reduction order, FP16 query conversion, HFMA2 chains, F16 probabilities, and FP32 online-softmax/output state were retained; changes around the kernel are interface/style/eligibility changes.
- Unlike the existing tile path, the source rounds unscaled Q to F16, then applies the attention scale to the FP32 QK result. It does not pre-scale Q for overflow headroom, and does not add `FATTN_KQ_MAX_OFFSET` to keep probabilities below approximately 1/8. Large Q/K/V values can therefore overflow or produce NaN where the existing path remains finite. Tiny probabilities can also underflow differently.
- Shorter half-accumulation chains limit, but do not remove, rounding error. QK folds occur after 32 dimensions and PV folds after 32 keys. Existing tile PV already folds per tile into FP32; it is not an unbounded FP16 accumulation in this checkout.
- `GGML_PREC_F32` does not make this opt-in kernel's inner products FP32. `GGML_CUDA_FA_GEMM_PREC=32` controls the existing GEMM path, not this kernel. Disable `GGML_CUDA_P60_FA_PREFILL` when that existing path's precision choice is required.
- Fully masked rows produce zero in the source kernel. Equivalence for these rows, non-finite inputs, long-context error, and end-to-end model quality remains unverified.
- Compilation cannot establish numerical equivalence, speedup, dispatch at a specific runtime graph, or CUDA-graph correctness. The 62 ms source timing is not promised for this integration.

## Build-only verification

Configured successfully with CUDA 12.9.86 and GNU 13.3.0 using:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=60 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DGGML_NATIVE=ON -DLLAMA_BUILD_EXAMPLES=OFF
nice -n 10 cmake --build build --target llama-server test-backend-ops llama-bench -j 6
```

Configure warnings: ccache, NCCL, and OpenSSL were not found; HTTPS support is disabled. No dependencies were installed to change these existing optional features.

Build result: SUCCESS. The final requested build completed in 753.27 seconds, compiled `p60-fa-prefill.cu.o`, linked `libggml-cuda.so`, and reported `Built target llama-server`, `Built target test-backend-ops`, and `Built target llama-bench`. No compile errors required fixing. An earlier build invocation was cancelled before moving the hook behind the existing compact-mask expansion; the final command was restarted after that edit.

Build warnings included nvcc's pre-sm_75 deprecation notice and warnings in unmodified `gdn-chunked.cu`, `ggml-cuda.cu`, `mmvq*.cu`, and `llama-kv-cache.cpp`. These unrelated files were not changed.

No server, benchmark, backend test, or other GPU workload was executed. No `nvidia-smi` command or GPU-setting write was used.

## GPU commands for the owner (NOT run here)

Run only after the production workload releases the GPUs. From this worktree, first compare the new boundary/layout cases against the test tool's CPU reference, then run the entire FLASH_ATTN_EXT suite for fallbacks. `CUDA_VISIBLE_DEVICES=1` below makes the physical second GPU appear as `CUDA0` to the test tool.

```sh
cd /home/will/Inference/.worktrees/p100k-sb
for enabled in 0 1; do
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    GGML_CUDA_P60_FA_PREFILL="$enabled" GGML_TEST_PRINT_ERR=1 GGML_TEST_FA_CAUSAL=1 \
    build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT \
        -p 'hsk=256,hsv=256,nh=2,nr23=\[8,1\],.*type_K=f16,type_V=f16' -j 1
done

for enabled in 0 1; do
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    GGML_CUDA_P60_FA_PREFILL="$enabled" GGML_TEST_PRINT_ERR=1 \
    build/bin/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -j 1
done
```

The focused cases include T=6 (fallback), T=7 (first eligible width and a partial query tile), KV=113 (partial key tile), contiguous/permuted KV views, and the 2048/2048 prompt. The full suite also exercises unsupported head dimensions, ratios, masks, sinks, ALiBi/softcap, KV types and indexed rows. Passing fallback cases checks results, not proof of which kernel launched. No tolerances were loosened; these tests retain the existing 5e-4 NMSE limit.

Set `MODEL` to the existing local Qwen3.x 35B-A3B GGUF used for the profile. The following is the two-P100, F16-KV, 2048-token prompt A/B; each iteration starts a fresh process. Full masks explicitly avoid the earlier compact-GEMM shortcut, even if allocator padding or a pre-existing environment override changes GEMM eligibility. Keep the same environment in both runs.

```sh
: "${MODEL:?Set MODEL to the existing local Qwen3.x 35B-A3B GGUF}"
for enabled in 0 1; do
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
    GGML_CUDA_P60_FA_PREFILL="$enabled" LLAMA_KQ_MASK_COMPACT_MIN=2147483647 \
    build/bin/llama-bench -m "$MODEL" -ngl 99 -sm tensor -ts 1/1 \
        -fa on -ctk f16 -ctv f16 -p 2048 -n 0 -b 2048 -ub 2048 -t 8 -r 5
done
```

Also repeat that benchmark without `LLAMA_KQ_MASK_COMPACT_MIN=2147483647` to exercise the normal compact-mask expansion. Compare prompt throughput; it is not the isolated attention time. A profiler should show `p60_fa_prefill_kernel` in the enabled run and the existing tile path in the disabled 2048-KV run. Validate model quality separately before opting a production server into the new mixed-precision arithmetic.
