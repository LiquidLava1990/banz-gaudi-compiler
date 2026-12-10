# Banz Gaudi Compiler

[![CI](https://github.com/LiquidLava1990/banz-gaudi-compiler/actions/workflows/ci.yml/badge.svg)](https://github.com/LiquidLava1990/banz-gaudi-compiler/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/LiquidLava1990/banz-gaudi-compiler?display_name=tag)](https://github.com/LiquidLava1990/banz-gaudi-compiler/releases/tag/v1.0.0)
[![License: AGPL-3.0 + Commercial](https://img.shields.io/badge/License-AGPL--3.0%20%2B%20Commercial-blue.svg)](./COMMERCIAL_LICENSE.md)
[![Hardware: Intel Gaudi 2](https://img.shields.io/badge/Hardware-Intel%20Gaudi%202-0071C5.svg)](#verified-silicon-highlights)

**Bare-metal graph compiler, native MME descriptor codegen, 82 LUT-free TPC-C kernels, and direct RoCEv2 collective runtime for Intel Gaudi 2.**

`banz-gaudi-compiler` compiles and dispatches neural-network execution graphs directly onto Intel Gaudi 2 hardware engines (4 MME cores, 24 TPC cores, 5 compute EDMA engines, and 21 internal 100 Gbps RoCEv2 NICs) over user-space `libscal.so` queues with **zero PyTorch and zero SynapseAI `synLaunch`**.

> Looking for the complete end-to-end LLM serving stack (model runners, Rust OpenAI & Anthropic HTTP/SSE server, prefix caching, and `banz_forge.py` weight packer)? See **[banz-f1-engine](https://github.com/LiquidLava1990/banz-f1-engine)**.

### Why Banz Gaudi Compiler

| Capability | Standard SynapseAI Path | **Banz Gaudi Compiler (Direct-SCAL)** |
| :--- | :--- | :--- |
| **Step Dispatch** | `5-15 ms/step` host `synLaunch` | **`< 0.05 ms/step`** (`PreparedChain`, `736 -> 1` outer barrier) |
| **MME Descriptors** | Proprietary `libSynapse.so` graph compiler | **Clean-room 182-dword codegen** (`16/16` shapes `100%` bit-exact) |
| **TPC Kernels** | Hidden SFU LUT traps under direct dispatch | **82/82 LUT-free ELFs** (`meta4=0x00`, `rodata=0`, `0` spills) |
| **Scale-Up Collectives** | HCCL black-box runtime | **Direct RoCEv2 (`900 Gbps/card`)**, deterministic FP32 reduce, ARC LBW doorbell |

---

## Verified Silicon Highlights

| Compiler Subsystem | Verified Intel Gaudi 2 Silicon Result |
| :--- | :--- |
| **Native MME Descriptor Compiler** | **16/16 shapes `100%` bit-exact** vs `.bzf1` on real silicon (`0%` overhead, zero `libSynapse.so`) |
| **LUT-Free TPC-C Kernels** | **82/82 ELFs** (`0` spills, `0` LUT ops, `rodata=0`, `meta4=0x00`, `.text < 64 KiB`) |
| **On-Card Wave MME FP8 Pointer-Swap** | **2.20 TB/s = 89.6%** peak HBM2E pure MME microbench (`1.89 TB/s` w/ patcher, `NULL_DESC 0x83FF` + `RMW BF16 ADD`, `0` custom ARC firmware; opt-in `off` in live runners) |
| **MXFP4->SRAM Weight Unpack** | **100% 0-ULP** (`0/8.4M` weights, `0/32K` scales) |
| **`compute1` ARC LBW RoCEv2 Doorbell** | **+3.15% at `C=12`** TP4 (`100%` bit-exact, `4,864/4,864` tok; `12-17.8 us` 1-link / `32.3 us` 4-card 3-link mesh) |
| **24-TPC Top-64 Batched Sampling** | **3.13x wall (`+213%`)** at `B=16, T=1.0` (`366.8 agg_wall / 558.8 agg_dec tok/s`) |
| **Spec-Driven Unified Runner Specs** | **8 shipped JSON specs + 10 synthetic presets** (`12/12` unified runner models validated) |

---

## Key Capabilities

### 1. Direct-SCAL QMAN/SOB/MON/FENCE `PreparedChain` Compiler
- Compiles an entire multi-layer forward step into a single hardware-chained Command Submission (`PreparedChain`) across MME, TPC, and EDMA ARC engines.
- **Barrier collapse:** Collapses **736 per-op host/device sync barriers down to 1 outer barrier** per decode step.
- **Host dispatch latency:** `< 0.05 ms/step` host dispatch overhead compared to `5-15 ms/step` in standard SynapseAI `synLaunch` pipelines.
- Dynamically loads `libscal.so` via `dlopen`/`dlsym` (24-symbol clean ABI) with zero compile-time coupling to proprietary Synapse headers.

### 2. Clean-Room Native Gaudi 2 MME Descriptor Compiler (`native_mme_desc`)
- Synthesizes full **182-dword (728-byte)** Intel Gaudi 2 MME hardware descriptors (`Sym2x2_W`, `Sym2x2_H`, `Wide4x1`, `Tall1x4`, `Small2x1_Bgemm4x`, `Sym2x2_Bgemm2x`, `Tall1x2`) directly from `(M, K, N, batch, dtype, trans_a, trans_b, memory_space)` math parameters.
- Verified **16/16 shapes `100%` bit-exact** against `.bzf1` golden hardware descriptors on real silicon with **0% runtime overhead** and **zero dependency on `libSynapse.so`**.
- Supports FP8 (`E4M3` / `E5M2` with configurable bias), BF16, FP32, SB reuse, rate limiting, and hardware `RMW BF16 ADD` accumulation.

### 3. 82 LUT-Free Gaudi 2 TPC-C Kernels
- 80 kernels in `kernels/src/` plus 2 specialized ECB/sampling kernels in `tpc_kernels/` (`banz_patch_mme_ecb.c` and `banz_topk64_bf16.c`).
- Enforces strict silicon-safe invariants across all `82/82` ELFs:
  - `.tpc_metadata[4] == 0x00` (zero hidden hardware SFU LUT fetches, preventing Direct-SCAL `va 0x1a480` PMMU faults)
  - `.rodata == 0` bytes and `.text < 64 KiB` (fits in TPC I-cache)
  - `0` VRF register spills and `0` SFU LUT instructions
- Covers complete frontier model math:
  - **`100%` 0-ULP `fp4_to_fp8_unpack_sram` / MXFP4->SRAM unpack (`0/8.4M` weights, `0/32K` scales)**, plus NVFP4/INT4/FP6 weight unpackers
  - **#80 `banz_lightning_attn_bf16`** (Lightning Attention), FlashAttention-style MME prefill (`banz_mme_prefill_flash_bf16`, `banz_mme_prefill_flash_sm1p_bf16`), bitmask-sparse DSA softmax (`banz_mme_dsa_softmax_bf16`)
  - Recurrent linear attention & state-space ops: **KDA**, **GDN** (`gdn_recurrent`, `banz_qwen4_gdn_mega_bf16`, WY parallel prefill), **MLA**, **mHC**, **Causal Conv1D**, **Engram** gating
  - Fused MoE & sampling: `banz_prmoe_f8mac_gu_swiglu_fp8`, `banz_prmoe_f8mac_reg2_t8`, `banz_topk64_bf16` (24-TPC Top-64), `banz_patch_mme_ecb`, `banz_roce_reduce_bf16`, `banz_splitkv_int4_attn_bf16`

### 4. On-Card Wave MME FP8 Pointer-Swap (`banz_wave_mme_moe` + `banz_patch_mme_ecb`)
- Executes dynamic sparse MoE GEMMs directly on Gaudi 2 MME hardware without returning to the host CPU or requiring custom ARC firmware (`0` custom ARC firmware).
- Uses on-card TPC kernel `banz_patch_mme_ecb` to patch MME ECB `BASE_ADDR_B` pointers, toggle `NULL_DESC 0x83FF` for inactive slots, and accumulate routed experts with hardware `RMW BF16 ADD`.
- Silicon-proven up to **2.20 TB/s** sustained HBM bandwidth in pure MME microbenchmarks (**89.6%** of Gaudi 2's 2.45 TB/s peak HBM2E; **1.89 TB/s** including the 24-TPC ECB patcher; kept opt-in `off` in live runners where 1-barrier `PCHAIN` `prmoe_f8mac` + `moe_mme_min_tokens=48` leads).

### 5. Direct RoCEv2 Scale-Up Collective Engine (`direct_roce_nic` + `banz_qman_roce_doorbell`)
- Drives Gaudi 2's 21 internal 100 Gbps scale-up RoCEv2 NICs (**900 Gbps/card** aggregate peer bandwidth across HLS-2 mesh) directly via `dlopen` of `libhbl.so.1` and `libibverbshl.so.1`, sharing the compute `core_fd` PMMU address space with zero MR/DMABUF registration overhead.
- **Deterministic fixed-order FP32 reduction** across ranks guarantees reproducible bit-exact AllReduce / ReduceScatter / AllGather / All-to-All numerics.
- **`compute1` ARC LBW QMAN RoCEv2 doorbell** silicon-proven at **12.0-17.8 us** (1-link ring/pair) and **32.3 us** (standalone 4-card 3-link full mesh, `12.2 us` CCB launch), delivering **+3.15% throughput at live `C=12`** on TP4 with **`100%` bit-exact (`4,864/4,864` tokens)** output.
- Automatic fail-closed fallback to NUMA-pinned `FastArShmArena` (hugepage-backed shared memory) for single-host debug or non-RDMA environments.

### 6. Memory & Prefetch Infrastructure
- **48 MiB SRAM Arena (`sram_arena`):** Deterministic static/scoped allocator for Gaudi 2's 48 MiB on-chip SRAM.
- **5-EDMA Double-Buffered Prefetch Ring (`edma_sram_prefetch`):** Overlaps HBM-to-SRAM weight/KV prefetching across Gaudi 2's 5 compute EDMA engines behind active MME/TPC compute.
- **2 MiB HugePage Pinned DMA Pool (`pinned_hugepage_cache`):** Zero-copy host-to-device pinned memory pool for fast KV offload/restore and host-table lookups.

---

## Requirements

- **OS:** Ubuntu 22.04 LTS or Ubuntu 24.04 LTS (`x86_64`)
- **Hardware (for silicon execution):** Intel Gaudi 2 (`habanalabs` kernel driver, `/dev/accel/accel*`, `libscal.so`; CPU-only build and unit tests run on any `x86_64` Linux host without Gaudi hardware)
- **Toolchain:**
  - `g++` >= 11 (C++20 required)
  - `cmake` >= 3.22 and `ninja-build`
  - `tpc-clang` (from Intel Gaudi Software Suite, e.g. `/opt/habanalabs/bin/tpc-clang`, required only when rebuilding TPC-C `.o` ELF kernels)
  - `python3` >= 3.10 (for codegen and verification scripts)

---

## Build & CTest Quickstart

### 1. Build the C++20 Compiler Library & Unit Tests (CPU-Only or Gaudi Host)

```bash
cmake -S . -B build/linux-x86_64 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-x86_64 -j 8
ctest --test-dir build/linux-x86_64 --output-on-failure -V
```

All 12 CTest suites run offline on CPU (verifying Direct-SCAL packet synthesis, Native MME 182-dword descriptor compilation, PreparedChain barrier collapse, RoCEv2 doorbell probes, SRAM arena, KV quantization, speed levers, and C ABI contracts).

### 2. Compile All 82 LUT-Free TPC-C Kernels (Requires `tpc-clang`)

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
    -Wall -Wextra -Werror -Ikernels/src -Ikernels/common \
    -c "$src" -o "build/tpc_elfs/${base}.o"
done
```

### 3. Run Self-Tests & Descriptor Tooling

```bash
# Verify libscal.so ABI loading, TPC ELF metadata/I-cache gates, and AVX-512 FastArShm
./build/linux-x86_64/banz_gate_bench --cpu-selftest --tpc-dir build/tpc_elfs

# Inspect native MME descriptor catalog
./build/linux-x86_64/banz_dump_mme --list
```

### 4. Build via Docker

```bash
docker build -t banz-gaudi-compiler:latest .
docker run --rm --cpus=8 banz-gaudi-compiler:latest
```

---

## Repository Layout

- `engine/include/banz/` - C++20 public headers and C ABI (`c_abi.h`)
- `engine/src/` - Direct-SCAL compiler, Native MME descriptor compiler, RoCEv2 NIC engine, SRAM arena, EDMA prefetch, and step executors
- `engine/tests/` - 11 C++20 unit and contract test suites
- `kernels/src/` - 80 LUT-free Gaudi 2 TPC-C kernels (`kernels/common/tpc_math_safe.h`, `kernels/MANIFEST.md`)
- `tpc_kernels/` - 2 specialized on-card control/sampling TPC-C kernels (`banz_patch_mme_ecb.c`, `banz_topk64_bf16.c`)
- `tests/` - Hardware-level compiler & kernel verification tests (`test_banz_native_mme_desc.cpp`, `test_banz_wave_mme_moe.cpp`, `test_banz_fp4_sram.cpp`, `test_banz_topk64.cpp`, `test_banz_silicon_tricks.cpp`)
- `tools/` - `banz_gate_bench.cpp`, `banz_dump_mme.cpp`, `banz_codegen_tpc.py`, and low-level dispatch headers
- `ARCHITECTURE.md` - Deep technical walkthrough of the QMAN/ECB pipeline, Native MME layout, TPC-C rules, and RoCEv2 collectives
- `CHANGELOG.md` - Versioned release history (`v1.0.0`)

---

## Related Repository

Looking for the complete end-to-end LLM inference engine (model runners, Rust OpenAI/Anthropic HTTP/SSE server, prefix caching, `banz_forge.py` one-command packer, sticky DP4 router, and verified silicon benchmarks)? See **`banz-f1-engine`**.

---

## License

`banz-gaudi-compiler` is **Dual-Licensed under GNU AGPL-3.0-or-later AND Commercial License**:
- **Open Source:** GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`). See [LICENSE](./LICENSE).
- **Commercial:** A separate commercial license is available for closed-source hosted API/SaaS deployments and proprietary product integration without AGPL-3.0 source-disclosure obligations. See [COMMERCIAL_LICENSE.md](./COMMERCIAL_LICENSE.md).
- Third-party permissive attributions are preserved in [NOTICE](./NOTICE).
