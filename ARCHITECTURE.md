# banz-gaudi-compiler Architecture

This document details the low-level hardware architecture and compiler pipeline of `banz-gaudi-compiler` on Intel Gaudi 2.

---

## 1. Execution Model: Single-CCB Direct-SCAL QMAN / ARC ECB Pipeline

Traditional Gaudi software stacks compile graphs through PyTorch -> SynapseAI -> `synLaunch`, incurring `5-15 ms/step` of host runtime overhead and opaque graph-cache stalls. `banz-gaudi-compiler` bypasses SynapseAI completely and programs Gaudi 2's ARC schedulers directly through `libscal.so`:

```
Host C++20 Compiler
  |
  +--> PreparedChain Builder (engine/src/chained_step_ecb.cpp, direct_scal.cpp, hw_direct_scal.cpp)
  |      - Synthesizes static & dynamic ARC Engine Command Buffers (ECBs)
  |      - Encodes QMAN WREG32 / WREG_BULK / FENCE / MSG_SHORT packets (scal_packets.cpp)
  |      - Allocates SOBs (Sync Objects) and MONs (Monitors) for inter-engine DAG edges
  |      - Emits a single 256 B CCB with outer_bar=1 and fences=0 (< 0.05 ms/step host dispatch)
  |      - Supports ChainOpKind::kWaveMmeOp9 for single-chain dynamic MoE dispatch
  |
  +--> libscal.so (dlopen / 24-symbol ABI via scal_loader.cpp)
         |
         +--> Compute ARC Streams (MME, 24x TPC, 5x Compute EDMA)
         +--> Network ARC Streams (Network EDMA + RoCEv2 Scale-Up Doorbells)
```

### Key Synchronization Primitives
- **SOB (Sync Object):** Hardware atomic counters incremented by MME, TPC, EDMA, or RoCE completions via `MSG_SHORT` / `SO_SET` packets.
- **MON (Monitor):** Hardware comparators armed on a SOB target value; when the SOB reaches its target, the monitor fires a `MSG_SHORT` write to unblock downstream engine `FENCE` registers.
- **Single-CCB `PreparedChain` (`engine/src/chained_step_ecb.cpp` + `tools/banz_pchain_adapter.hpp`):** Pre-bakes the entire decode or prefill step into device-resident command buffers launched from a single **`256 B` CCB** (`outer_bar=1`, `fences=0`). Dynamic per-step values (token position, KV slot index, active expert pointers, RoCE sequence counters) are patched in-place or via on-card TPC kernels, cutting host dispatch latency below **`0.05 ms/step`**.

---

## 2. Clean-Room Native Gaudi 2 MME 182-Dword Descriptor Layout

Implemented in `engine/include/banz/native_mme_desc.hpp` and `engine/src/native_mme_desc.cpp`, the Native MME Descriptor Compiler synthesizes hardware-ready **182-dword (728-byte)** Gaudi 2 MME descriptors directly from mathematical GEMM/BGEMM shapes without ever linking or calling `libSynapse.so`.

### Physical Hardware Topology
Gaudi 2 contains **4 physical MME cores** arranged as **2 Master/Slave pairs** (`engine_id = 0` for MME0+MME1, `engine_id = 1` for MME2+MME3). The compiler maps GEMM shapes onto all 7 Gaudi 2 hardware geometries:
- `Sym2x2_W` (`256M x 512N` per step, engines split N)
- `Sym2x2_H` (`512M x 256N` per step, engines split M)
- `Wide4x1` (`128M x 1024N` per step, ideal for small-batch decode GEMVs)
- `Tall1x4` (`1024M x 128N` per step, ideal for long-sequence prefill)
- `Small2x1_Bgemm4x` (`64M x 128N` per core, 4x batch concurrency for multi-head attention BGEMMs)
- `Sym2x2_Bgemm2x` (`256M x 256N` per pair, 2x batch concurrency)
- `Tall1x2` (`256M x 64N` per core, 4x batch concurrency)

### 182-Dword Hardware Descriptor Structure

| Dword Range | Field Group | Purpose |
| :--- | :--- | :--- |
| `dw[0..7]` | Base Addresses (`base_cout1`, `base_cout0`, `base_a`, `base_b`) | 64-bit HBM or SRAM base pointers (zeroed in relocatable templates, patched at dispatch or on-card) |
| `dw[8..9]` | Brains (`brains_lo`, `brains_hi`) | Loop-level enable masks for `AGU_A`, `AGU_B`, `AGU_OUT0`, `AGU_OUT1`, Execution Unit (`EU`), and Accumulation Pipeline (`AP`) |
| `dw[10..11]` | Header (`header_lo`, `header_hi`) | Data types (`FP8_143`, `FP8_152`, `BF16`, `FP32`), transpose flags (`trans_a_hw`, `trans_b_hw`), `sb_reuse`, `rmw_bf16_add`, `NULL_DESC` control |
| `dw[12..33]` | Tensor A Descriptor (22 dwords) | 5D `valid_elements`, `loop_stride`, 4D `roi_size`, `spatial_strides`, `start_offset` |
| `dw[34..55]` | Tensor B Descriptor (22 dwords) | 22-dword AGU descriptor for Matrix B (weight / KV tensor) |
| `dw[56..77]` | Tensor Cout Descriptor (22 dwords) | 22-dword AGU descriptor for Output accumulator / writeback |
| `dw[78..181]` | Sync Objects, Rate Limiter, FP8 Biases, Spatial/Conv Geometry, Padding & Tail Masks | `rate_limiter` (default `0x00040404`), per-tensor FP8 exponent bias (`7` for E4M3, `15` for E5M2), `SO` increment descriptors, `NULL_DESC` (`0x83FF`) masking |

Verified **`16/16` embedded hardware golden shapes `100%` bit-exact** across all 7 geometries in `tests/test_banz_native_mme_desc.cpp` with zero `[SKIP]` tests and zero `libSynapse.so` dependency.

---

## 3. Single-Chain Wave MME & Custom MME Engine ARC ABI v4 (`tools/banz_wave_mme_moe.hpp`)

Sparse Mixture-of-Experts (MoE) decode normally forces either host-side synchronization after Top-K routing or slow TPC-only GEMMs. `banz-gaudi-compiler` supports two complementary bare-metal hardware paths:

1. **Zero-Firmware Single-Chain Wave MME:**
   - Dedicated router TPC kernels select active Top-K expert IDs on-device.
   - `tpc_kernels/banz_patch_mme_ecb.c` patches pre-baked MME ECB `BASE_ADDR_B` pointers directly in device memory and toggles `NULL_DESC` (`0x83FF`) for inactive slots, accumulating active outputs with hardware `RMW BF16 ADD`.
   - Silicon-proven at **`2,248.7 GB/s` (`91.8%` of Gaudi 2's 2.45 TB/s HBM2E roof)** on 42-layer GLM MoE shapes.

2. **Volatile Custom MME Engine ARC ABI v4 (`fw_v1.2a`, opt-in `ChainOpKind::kWaveMmeOp9`):**
   - Loads a volatile user-space `~11 KB` custom MME Engine ARC program over standard Direct-SCAL streams (no persistent firmware modification).
   - Executes `CQ_CTL_CI_4`-gated burst-DMA and hardware stride math directly on the MME Engine ARC, eliminating host intervention across dynamic expert waves.
   - Verified **`10,485,760/10,485,760` bit-exact** at `TELEM=0`, **`1,576 GB/s`** on DFlash2 `T=8 U=64`, and **`0/8` ECC**.
   - Paired with 2 fused LUT-free TPC MoE kernels (`tpc_kernels/banz_moe_gu_scale_swiglu_f8_bf16.c` and `tpc_kernels/banz_moe_dn_scale_scatter_bf16.c`) to cut **84 ops/step** and reuse Gaudi 2's 48 MiB on-chip SRAM with `0` extra weight HBM.

---

## 4. 85 LUT-Free Gaudi 2 TPC-C Kernels & On-Card CoW Penalty Masking

Under Direct-SCAL (without Synapse's private SFU table loader), any TPC kernel that emits hardware Special Function Unit (SFU) LUT instructions triggers a fatal PMMU page fault at virtual address `0x1a480`. Every kernel across `kernels/src/` (80 kernels) and `tpc_kernels/` (5 kernels) enforces four compile-time and ELF-verified gates:

1. **Zero SFU LUT metadata:** `.tpc_metadata[4]` MUST equal `0x00` (verified via `readelf -x .tpc_metadata`).
2. **Zero `.rodata`:** All polynomial constants and bitmasks are materialized in vector registers via `kernels/common/tpc_math_safe.h` (pure IEEE/BF16 minimax polynomials for `exp`, `log`, `rsqrt`, `silu`, `gelu`, `tanh`, `sigmoid`, `sin`, `cos`).
3. **I-Cache Budget:** `.text` size strictly `< 65536` bytes (fits inside Gaudi 2's 64 KiB TPC instruction cache).
4. **Zero VRF Spills & Zero Compiler Bugs:** Zero vector register spills to local memory; selective `-mllvm --pre-RA-sched=vliw-td` where silicon-proven (`banz_mxfp4_weight_unpack_sram`), and `-tpc-fma-opt` strictly forbidden.

### On-Card CoW Penalty Masking (`tpc_kernels/banz_apply_penalties_bf16.c` + `tools/banz_device_penalty.hpp`)
- Applies repetition, frequency, and presence penalties across the full vocabulary directly on Gaudi 2's 24 TPC cores before `banz_topk64_bf16`, eliminating host logit readback stalls.
- Verified with **`372,389/372,389` unit checks** (`tests/test_banz_device_penalty.cpp`), delivering **`2.85x` wall speedup (`98.6-99.1%` recovery)** on penalized batched decode and exact bit-exact host fallback when active token histories exceed 8,192 unique IDs.

---

## 5. Direct RoCEv2 Scale-Up Collective Engine

Gaudi 2 nodes interconnect 8 accelerators in an all-to-all mesh using **21 internal 100 Gbps RoCEv2 NICs per card** (3 links x 100 Gbps = 300 Gbps per peer, 900 Gbps/card aggregate across 4-card TP4 groups).

- **Zero-Copy Direct RDMA (`engine/src/direct_roce_nic.cpp`):** Dynamically opens `libhbl.so.1` and `libibverbshl.so.1` via `dlopen`, sharing the compute `core_fd` PMMU virtual address space with zero MR/DMABUF registration overhead and 128-byte HBM2E/NIC striping (`kG2RdmaStripeAlignBytes = 128`).
- **Deterministic Fixed-Order FP32 Reduction:** Gathers peer shards into rank-indexed slots and reduces in strict fixed rank order in FP32 (`kernels/src/banz_roce_reduce_bf16.c`) before rounding back to BF16 for reproducible TP4 numerics.
- **ARC LBW QMAN RoCE Doorbell (`tools/banz_qman_roce_doorbell.hpp`):** Rings RoCEv2 send queue doorbells directly from the `compute1` ARC/QMAN LBW bus (`12.0-17.8 us` 1-link / `32.3 us` 4-card 3-link mesh).

---

## 6. SRAM Arena, 5-EDMA Prefetch Ring, and Environment-Driven Module Isolation

- **48 MiB SRAM Arena (`engine/src/sram_arena.cpp`):** Deterministic static/scoped bump allocator managing Gaudi 2's 48 MiB on-chip SRAM with 256-byte alignment for unpacked FP4->FP8 weight tiles (`100%` 0-ULP exact), FlashAttention tiles, and fused MoE intermediates.
- **5-EDMA Double-Buffered Prefetch Ring (`engine/include/banz/edma_sram_prefetch.hpp` + `engine/tests/test_edma_sram_prefetch.cpp`):** Coordinates Gaudi 2's 5 compute EDMA engines in a non-aliasing ping-pong ring overlapping HBM-to-SRAM transfers with active compute.
- **2 MiB HugePage Pinned DMA Pool (`engine/include/banz/pinned_hugepage_cache.hpp`):** Pre-allocates 2 MiB host pages mapped into Gaudi 2's DMA space for fast prefix/KV checkpoint transfer.
- **Environment-Driven Module Guard (`engine/src/hw_direct_scal.cpp`):** `DirectScalCard::is_module_allowed` enforces `BANZ_ALLOWED_MODULES` and optional `BANZ_DENIED_MODULES` so multi-tenant 8-card hosts isolate workloads cleanly without hardcoded card IDs.

---

## 7. Verification Suite

1. **Offline CPU CTest Suite (`13/13` targets):** Runs in seconds on any Linux `x86_64` host via `ctest` (`-Wall -Wextra -Wpedantic -Werror` on strict targets), including all 16 embedded golden MME shapes (`banz_native_mme_desc`), `banz_pchain_barriers`, and `banz_edma_sram_prefetch`.
2. **Standalone Compiler & ELF Gate Suites (`tests/`):** `test_banz_wave_mme_moe.cpp` (`447/447` checks covering `ChainOpKind::kWaveMmeOp9`, ABI v2/v3/v4, single-CCB sched fence, and ELF hygiene) and `test_banz_device_penalty.cpp` (`372,389/372,389` checks covering BF16 penalty parity, truncation fallback, and ELF hygiene).
