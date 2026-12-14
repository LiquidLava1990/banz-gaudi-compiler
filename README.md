# Banz Gaudi Compiler

[![CI](https://github.com/LiquidLava1990/banz-gaudi-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/LiquidLava1990/banz-gaudi-compiler/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LiquidLava1990/banz-gaudi-compiler?display_name=tag)](https://github.com/LiquidLava1990/banz-gaudi-compiler/releases/tag/v1.1.0)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![Hardware: Intel Gaudi 2](https://img.shields.io/badge/Hardware-Intel%20Gaudi%202-0071C5.svg)](#verified-silicon-highlights)

**Bare-metal graph compiler, native 182-dword MME descriptor codegen, 113 LUT-free TPC-C kernels, `PreparedChain v2` (`24-SOB SM1`) + custom MME Engine ARC ABI v5 (`fw_v1.7` "ARC Turbo"), automatic eFuse slow-TPC binning, and direct RoCEv2 collective runtime for Intel Gaudi 2.**

`banz-gaudi-compiler` compiles and dispatches neural-network execution graphs directly onto Intel Gaudi 2 hardware engines (4 MME cores, 24 TPC cores, 5 compute EDMA engines, and 21 internal 100 Gbps RoCEv2 NICs) over user-space `libscal.so` queues with **zero PyTorch and zero SynapseAI `synLaunch`**.

> Looking for the complete end-to-end LLM serving stack (C++20 model runners, Rust OpenAI & Anthropic HTTP/SSE server, prefix caching, `banz_forge.py` onboarding, and `banz_fidelity_eval.py` verification suite)? See **[banz-f1-engine](https://github.com/LiquidLava1990/banz-f1-engine)**.

### Why Banz Gaudi Compiler

| Capability | Standard SynapseAI Path | **Banz Gaudi Compiler (Direct-SCAL)** |
| :--- | :--- | :--- |
| **Step Dispatch** | `5-15 ms/step` host `synLaunch` | **Single-CCB `PreparedChain v2` + `24-SOB SM1`** (`256 B` CCB, outer bars `683 -> 21`, `< 0.06 ms/step`) |
| **MME Descriptors** | Proprietary `libSynapse.so` graph compiler | **Clean-room 182-dword codegen** (`16/16` embedded golden shapes across all 7 geometries, zero `[SKIP]`) |
| **Dynamic Sparse MoE** | Host sync or slow TPC fallback | **Zero-firmware Wave MME (`2,248.7 GB/s` = `91.8%` HBM roof)** + volatile `4,092 B` custom MME ARC `fw_v1.7` ABI v5 ("ARC Turbo" WaveLoop + Even/Odd 2-MME) |
| **TPC Kernels** | Hidden SFU LUT traps under direct dispatch | **113/113 LUT-free ELFs** (`106` in `kernels/src/` + `7` in `tpc_kernels/`, `meta4=0x00`, `rodata=0`, `0` spills, `.text < 64 KiB`) |
| **Scale-Up Collectives** | HCCL black-box runtime | **Direct RoCEv2 (`900 Gbps/card`, `>= 64 KiB`)**, deterministic FP32 reduce, `compute1` ARC LBW doorbell |

---

## Verified Silicon Highlights

| Compiler Subsystem | Verified Intel Gaudi 2 Silicon Result |
| :--- | :--- |
| **Single-CCB `PreparedChain` + `kWaveMmeOp9`** | **`256 B` CCB**, `outer_bar=1`, `fences=0`, **`13/13` CTest suites**, **`447/447` Wave MME unit tests** (`0` warnings under `-Wall -Wextra -Wpedantic -Werror`) |
| **Zero-Firmware Single-Chain Wave MME** | **`2,248.7 GB/s` (`91.8%` Gaudi 2 HBM2E roof)** on 42-layer GLM MoE shapes |
| **Volatile Custom MME Engine ARC ABI v5 (`fw_v1.7` "ARC Turbo")** | `4,092 B` (`MAX_STACK=96 B`) user-space ARC image: cached CQ4 CI + O(1) pow2 stride + register CQ4 prod + single-`op9` WaveLoop + Even/Odd 2-MME (`51/51` SIM, `209/209` verifier, `100%` bit-exact, **`0/8` ECC**; drives **`1,342.8 tok/s`** Qwen4 `B=32` 1-card & **`796.1 tok/s`** GLM-5.3 `B=32` TP4) |
| **Native 182-Dword MME Descriptor Compiler** | **`16/16` embedded hardware golden shapes** `100%` bit-exact across all 7 Gaudi 2 MME geometries (zero `[SKIP]`, zero `libSynapse.so`) |
| **LUT-Free Gaudi 2 TPC-C Kernels** | **`113/113` ELFs** (`106` in `kernels/src/` + `7` in `tpc_kernels/`): `meta4=0x00`, `.rodata=0`, `0` VRF spills, `0` SFU LUT ops, `.text < 64 KiB` (incl. Zero-Sync DSA Prep, 4-Token Quartet SplitKV-INT4, 24-TPC DSA Union, Half-Wave SwiGLU) |
| **On-Card CoW Penalty Masking (`banz_apply_penalties_bf16`)** | **`372,389/372,389` unit checks** (`tests/test_banz_device_penalty.cpp`), **`2.85x` wall speedup** (`98.6-99.1%` recovery) on penalized batched decode |
| **MXFP4->SRAM Weight Unpack** | **`100%` 0-ULP** (`0/8.4M` weights, `0/32K` scales) |
| **`compute1` ARC LBW RoCEv2 Doorbell** | `12.0-17.8 us` 1-link / `32.3 us` 4-card 3-link mesh, deterministic fixed-order FP32 reduce |

---

## Key Capabilities

### 1. Single-CCB Direct-SCAL `PreparedChain` Compiler (`engine/`)
- Compiles multi-layer forward steps into a single device-resident hardware Command Submission (`PreparedChain`: `256 B` CCB, `outer_bar=1`, `fences=0`) across MME, 24 TPC cores, and 5 compute EDMA engines.
- Supports `ChainOpKind::kWaveMmeOp9` for seamless on-card dynamic MoE dispatch inside single-barrier prepared chains.
- Dynamically loads `libscal.so` via `dlopen`/`dlsym` (24-symbol clean ABI) with zero compile-time coupling to proprietary Synapse headers.
- Enforces clean environment-driven module isolation via `BANZ_ALLOWED_MODULES` and `BANZ_DENIED_MODULES` (`DirectScalCard::is_module_allowed` in `engine/src/hw_direct_scal.cpp`).

### 2. Clean-Room Native Gaudi 2 MME Descriptor Compiler (`native_mme_desc`)
- Synthesizes full **182-dword (728-byte)** Intel Gaudi 2 MME hardware descriptors across all 7 Gaudi 2 geometries (`Sym2x2_W`, `Sym2x2_H`, `Wide4x1`, `Tall1x4`, `Small2x1_Bgemm4x`, `Sym2x2_Bgemm2x`, `Tall1x2`) directly from `(M, K, N, batch, dtype, trans_a, trans_b, memory_space)`.
- Verified **`16/16` embedded hardware golden shapes `100%` bit-exact** in `tests/test_banz_native_mme_desc.cpp` with zero external `.bzf1` file dependency and zero `[SKIP]` tests.
- Supports FP8 (`E4M3` / `E5M2` with configurable exponent bias), BF16, FP32, SB reuse, rate limiting, `NULL_DESC`, and hardware `RMW BF16 ADD` accumulation.

### 3. Single-Chain Wave MME & Custom MME Engine ARC ABI v5 (`arc_fw/fw_v14..fw_v17`)
- **Zero-Firmware Single-Chain Wave MME:** Uses `tpc_kernels/banz_patch_mme_ecb.c` to rewrite `BASE_ADDR_B` pointers and toggle `NULL_DESC` in device memory, achieving **`2,248.7 GB/s` (`91.8%` Gaudi 2 HBM2E roof)** on 42-layer GLM shapes with zero host round-trips.
- **Custom MME Engine ARC ABI v5 (`fw_v1.7` "ARC Turbo", opt-in `ChainOpKind::kWaveMmeOp9`):** Volatile user-space `4,092 B` custom MME Engine ARC firmware implementing cached `CQ_CTL_CI_4`, O(1) power-of-2 stride math, register-resident CQ4 producer, single-`op9` WaveLoop, Even/Odd 2-MME split, and optional mid-wave SyncObject signaling (`51/51` SIM, `209/209` verifier, `0/8` uncorrected volatile ECC), paired with fused LUT-free TPC MoE kernels (`banz_moe_dedup_pack_f8_bf16.c`, `banz_moe_gu_scale_swiglu_f8_bf16.c`, `banz_moe_dn_scale_scatter_bf16.c`).

### 4. 113 LUT-Free Gaudi 2 TPC-C Kernels (`kernels/src/` + `tpc_kernels/`)
- **106 kernels in `kernels/src/`** plus **7 specialized kernels in `tpc_kernels/`** (including `banz_patch_mme_ecb.c`, `banz_topk64_bf16.c`, `banz_apply_penalties_bf16.c`, `banz_moe_dedup_pack_f8_bf16.c`, `banz_moe_gu_scale_swiglu_f8_bf16.c`, `banz_moe_dn_scale_scatter_bf16.c`, `dsa_decode_prep_bf16.c`, 4-token aligned-quartet direct-register `banz_splitkv_int4_attn_bf16.c`, and 24-TPC sharded `banz_glm53_dsa_union_gather_f8.c`).
- Strict silicon-safe gates across all `113/113` ELFs: `.tpc_metadata[4] == 0x00` (zero SFU LUT fetches), `.rodata == 0`, `.text < 64 KiB`, `0` VRF spills.

### 5. Direct RoCEv2 Collectives, 48 MiB SRAM Arena & 5-EDMA Prefetch
- **Direct RoCEv2 (`engine/src/direct_roce_nic.cpp`, `tools/banz_qman_roce_doorbell.hpp`):** Drives Gaudi 2's 21 internal 100 Gbps NICs (`900 Gbps/card`) over shared `core_fd` PMMU virtual addresses with deterministic fixed-order FP32 reductions and `compute1` ARC LBW doorbells, plus automatic `FastArShmArena` fallback.
- **Memory Hierarchy:** 48 MiB deterministic SRAM arena (`engine/src/sram_arena.cpp`), 5-EDMA double-buffered HBM-to-SRAM prefetch ring (`engine/include/banz/edma_sram_prefetch.hpp`), and 2 MiB hugepage pinned DMA pool (`engine/include/banz/pinned_hugepage_cache.hpp`).

---

## Requirements

- **OS:** Ubuntu 22.04 LTS or Ubuntu 24.04 LTS (`x86_64`)
- **Hardware (for silicon execution):** Intel Gaudi 2 (`habanalabs` kernel driver, `/dev/accel/accel*`, `libscal.so`; CPU-only build and all 13 CTest suites run on any `x86_64` Linux host without Gaudi hardware)
- **Toolchain:** `g++ >= 11` (C++20), `cmake >= 3.22`, `ninja-build`, `python3 >= 3.10`, and `tpc-clang` (from Intel Gaudi Software Suite, required only when rebuilding `.o` TPC ELFs)

---

## Build & CTest Quickstart

### 1. Build the C++20 Compiler Library & Run All 13 CPU CTest Suites

```bash
cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-x86_64 -j 8
ctest --test-dir build/linux-x86_64 --output-on-failure -V
```

All **13 CTest suites** run offline on CPU with zero hardware dependencies and zero `[SKIP]` tests:
- `banz_phase0_contracts`, `banz_async_mtp`, `banz_step_executor`, `banz_chained_step_ecb`, `banz_polar_qjl_kv`, `banz_speed_levers`, `banz_sync_recipe_base`, `banz_pchain_barriers`, `banz_flash_resident_template`, `banz_shared_m64_dispatch`, `banz_qman_roce_doorbell_probes`, `banz_native_mme_desc` (16/16 embedded golden shapes), and `banz_edma_sram_prefetch`.

### 2. Compile All 85 LUT-Free TPC-C Kernels (Requires `tpc-clang`)

```bash
mkdir -p build/tpc_elfs
for src in kernels/src/*.c tpc_kernels/*.c; do
  base="$(basename "$src" .c)"
  extra_flags=""
  if [[ "$base" == "banz_mxfp4_weight_unpack_sram" ]]; then
    extra_flags="-mllvm --pre-RA-sched=vliw-td"
  elif [[ "$base" == "banz_splitkv_int4_attn_bf16" ]]; then
    extra_flags="-DSKV_NO_L0CS"
  fi
  /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 $extra_flags \
    -Wall -Wextra -Werror -Ikernels/src -Ikernels/common -Itpc_kernels \
    -c "$src" -o "build/tpc_elfs/${base}.o"
done
```

### 3. Run Standalone Wave MME (447 Checks) & Device Penalty (372,389 Checks) Suites

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Iengine/include -Itools \
  tests/test_banz_wave_mme_moe.cpp -Lbuild/linux-x86_64 -Wl,-rpath,'$ORIGIN' -lbanz_f1 -ldl -lpthread -lrt \
  -o build/linux-x86_64/test_banz_wave_mme_moe
./build/linux-x86_64/test_banz_wave_mme_moe build/tpc_elfs/banz_patch_mme_ecb.o

g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -Iengine/include -Itools \
  tests/test_banz_device_penalty.cpp -Lbuild/linux-x86_64 -Wl,-rpath,'$ORIGIN' -lbanz_f1 -ldl -lpthread -lrt \
  -o build/linux-x86_64/test_banz_device_penalty
./build/linux-x86_64/test_banz_device_penalty build/tpc_elfs/banz_apply_penalties_bf16.o
```

### 4. Module Isolation Environment Variables

Control which Gaudi 2 modules `DirectScalCard` is permitted to open on shared multi-card hosts:

```bash
export BANZ_ALLOWED_MODULES="0,1,2,3"   # explicit allowlist (comma-separated module IDs)
export BANZ_DENIED_MODULES="6"          # optional deny-list (takes precedence over allowlist)
```

---

## Documentation & Security

- [ARCHITECTURE.md](./ARCHITECTURE.md) - Direct-SCAL QMAN/ARC ECB pipeline, 182-dword MME layout, Wave MME + ARC ABI v4, LUT-free TPC rules, and RoCEv2 internals
- [CHANGELOG.md](./CHANGELOG.md) - Versioned release history (`v1.1.0`, `v1.0.0`)
- [SECURITY.md](./SECURITY.md) - Vulnerability reporting policy
- [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md) - Dual-licensing options (GNU AGPLv3 + Commercial License)

## Licensing

`banz-gaudi-compiler` is dual-licensed under the **GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later)** (see [LICENSE](./LICENSE)) and a **Commercial License** (see [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md)). Third-party permissive components retain their original Apache-2.0 / MIT terms (see [NOTICE](./NOTICE)).
