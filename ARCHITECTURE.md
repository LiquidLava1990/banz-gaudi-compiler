# banz-gaudi-compiler Architecture

This document details the low-level hardware architecture and compiler pipeline of `banz-gaudi-compiler` on Intel Gaudi 2.

---

## 1. Execution Model: Direct-SCAL QMAN / ARC ECB Pipeline

Traditional Gaudi software stacks compile graphs through PyTorch -> SynapseAI -> `synLaunch`, incurring `5-15 ms/step` of host runtime overhead and opaque graph-cache stalls. `banz-gaudi-compiler` bypasses SynapseAI completely and programs Gaudi 2's ARC schedulers directly through `libscal.so`:

```
Host C++20 Compiler
  |
  +--> PreparedChain Builder (engine/src/chained_step_ecb.cpp, direct_scal.cpp, hw_direct_scal.cpp)
  |      - Synthesizes static & dynamic ARC Engine Command Buffers (ECBs)
  |      - Encodes QMAN WREG32 / WREG_BULK / FENCE / MSG_SHORT packets (scal_packets.cpp)
  |      - Allocates SOBs (Sync Objects) and MONs (Monitors) for inter-engine DAG edges
  |      - Collapses 736 per-op barriers into 1 outer completion barrier per step
  |
  +--> libscal.so (dlopen / 24-symbol ABI via scal_loader.cpp)
         |
         +--> Compute ARC Streams (MME, 24x TPC, 5x Compute EDMA)
         +--> Network ARC Streams (Network EDMA + RoCEv2 Scale-Up Doorbells)
```

### Key Synchronization Primitives
- **SOB (Sync Object):** Hardware atomic counters incremented by MME, TPC, EDMA, or RoCE completions via `MSG_SHORT` / `SO_SET` packets.
- **MON (Monitor):** Hardware comparators armed on a SOB target value; when the SOB reaches its target, the monitor fires a `MSG_SHORT` write to unblock downstream engine `FENCE` registers.
- **PreparedChain (`chained_step_ecb.cpp` + `banz_pchain_adapter.hpp`):** Pre-bakes the entire decode or prefill step's ECB stream into device-resident command buffers. Per-step dynamic values (token position, KV slot index, active expert pointers, RoCE sequence counters) are patched in-place or via on-card TPC kernels, cutting host dispatch latency below **0.05 ms/step** and collapsing **736 individual op barriers to 1 outer completion fence**.

---

## 2. Clean-Room Native Gaudi 2 MME 182-Dword Descriptor Layout

Implemented in `engine/include/banz/native_mme_desc.hpp` and `engine/src/native_mme_desc.cpp`, the Native MME Descriptor Compiler synthesizes hardware-ready **182-dword (728-byte)** Gaudi 2 MME descriptors directly from mathematical GEMM/BGEMM shapes without ever linking or calling `libSynapse.so`.

### Physical Hardware Topology
Gaudi 2 contains **4 physical MME cores** arranged as **2 Master/Slave pairs** (`engine_id = 0` for MME0+MME1, `engine_id = 1` for MME2+MME3). The compiler maps GEMM shapes onto 7 hardware geometries:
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

Verified **16/16 bit-exact** against `.bzf1` golden hardware descriptors in `tests/test_banz_native_mme_desc.cpp` with **0% dispatch overhead**.

---

## 3. On-Card Wave MME FP8 Pointer-Swap (`banz_wave_mme_moe`)

Sparse Mixture-of-Experts (MoE) decode normally forces either host-side synchronization after Top-K routing or slow TPC-only scalar/vector GEMMs. `banz-gaudi-compiler` eliminates both bottlenecks without custom ARC firmware:

1. **Routing on TPC:** Dedicated MoE router TPC kernels compute Top-K expert indices and routing weights entirely on Gaudi 2 TPC cores (separately, `tpc_kernels/banz_topk64_bf16.c` accelerates 24-TPC Top-64 vocabulary sampling for batched `T>0` decode).
2. **On-Card ECB Patching (`tpc_kernels/banz_patch_mme_ecb.c`):** A dedicated lightweight TPC kernel reads the routed expert IDs in HBM/SRAM and patches the pre-baked MME ECB command buffer directly in device memory:
   - Rewrites `BASE_ADDR_B` (lo/hi dwords) to point directly at each selected expert's FP8 weight slice.
   - Writes `NULL_DESC (0x83FF)` into inactive or zero-weight slots so the MME skips them cleanly in hardware with zero branch divergence.
   - Enables hardware **`RMW BF16 ADD`** on down-projection accumulation passes so routed expert outputs accumulate directly in-place without an extra reduction kernel.
3. **MME Execution:** Immediately after the patching TPC signals its SOB, the MME ARC engine executes the patched ECBs at full hardware speed, achieving **2.20 TB/s** sustained HBM bandwidth in pure MME microbenchmarks (**89.6%** of Gaudi 2's 2.45 TB/s peak; **1.89 TB/s** including the 24-TPC ECB patcher; kept opt-in `off` in live runners where 1-barrier `PCHAIN` `prmoe_f8mac` + `moe_mme_min_tokens=48` leads).

---

## 4. LUT-Free Gaudi 2 TPC-C Kernel Rules

Under Direct-SCAL (without Synapse's private SFU table loader), any TPC kernel that emits hardware Special Function Unit (SFU) LUT instructions triggers a fatal PMMU page fault at virtual address `0x1a480`. Every kernel across `kernels/src/` (80 kernels) and `tpc_kernels/` (2 kernels) enforces four compile-time and ELF-verified gates:

1. **Zero SFU LUT metadata:** `.tpc_metadata[4]` MUST equal `0x00` (verified via `readelf -x .tpc_metadata`).
2. **Zero `.rodata`:** All polynomial constants and bitmasks are materialized in vector registers via `kernels/common/tpc_math_safe.h` (pure IEEE/BF16 minimax polynomials for `exp`, `log`, `rsqrt`, `silu`, `gelu`, `tanh`, `sigmoid`, `sin`, `cos`).
3. **I-Cache Budget:** `.text` size strictly `< 65536` bytes (fits completely inside Gaudi 2's 64 KiB TPC instruction cache).
4. **Zero VRF Spills & Zero Compiler Bugs:** Zero vector register spills to local memory; selective `-mllvm --pre-RA-sched=vliw-td` where silicon-proven (`banz_mxfp4_weight_unpack_sram`), and `-tpc-fma-opt` strictly forbidden (known `tpc-clang` crash).

---

## 5. Direct RoCEv2 Scale-Up Collective Engine

Gaudi 2 nodes interconnect 8 accelerators in an all-to-all mesh using **21 internal 100 Gbps RoCEv2 NICs per card** (3 links x 100 Gbps = 300 Gbps per peer, 900 Gbps/card aggregate across 4-card TP4 groups).

### Zero-Copy Direct RDMA (`engine/src/direct_roce_nic.cpp`)
- Dynamically opens `libhbl.so.1` and `libibverbshl.so.1` (`hbldv_*` / `hlibv_*`) via `dlopen`.
- Calls `hbldv_open_device` sharing the compute `core_fd`, inheriting the exact compute PMMU virtual address space with **zero Memory Region (MR) or DMABUF registration overhead**.
- Stripes transfers across all 3 physical 100 Gbps links per peer at 128-byte HBM2E/NIC alignment (`kG2RdmaStripeAlignBytes = 128`).
- Enforces hardware CI-lag safety (`kG2DbFifoExtraGuard = 1`) and module allowlist isolation so unrelated cards on a shared chassis are strictly masked out.

### Deterministic Fixed-Order FP32 Reduction
- Floating-point addition is non-associative; variable arrival order across RDMA links causes non-deterministic token drift.
- Our collective kernels (`banz_roce_reduce_bf16.c` + `direct_roce_nic.cpp`) gather peer shards into rank-indexed slots and reduce in **strict deterministic fixed rank order in FP32** before rounding back to BF16.

### ARC LBW QMAN RoCE Doorbell (`tools/banz_qman_roce_doorbell.hpp`)
- Rings RoCEv2 send queue doorbells directly from the Gaudi 2 `compute1` ARC/QMAN Low-Bandwidth (LBW) bus rather than bouncing back to host CPU threads.
- Silicon-verified at **12.0-17.8 us** (1-link ring/pair) and **32.3 us** (standalone 4-card 3-link full mesh, `12.2 us` CCB launch), delivering **+3.15% throughput at live TP4 `C=12`** (`4,864/4,864` bit-exact tokens).

---

## 6. SRAM Arena, 5-EDMA Prefetch Ring, and HugePage DMA Pool

- **48 MiB SRAM Arena (`engine/src/sram_arena.cpp`):** Partitioned bump/scoped allocator managing Gaudi 2's 48 MiB on-chip SRAM with 256-byte TPC/MME alignment. Used for hot activations, unpacked FP4->FP8 weight tiles (`fp4_to_fp8_unpack_sram.c`, 0-ULP exact), and online FlashAttention tiles.
- **5-EDMA Double-Buffered Prefetch Ring (`engine/include/banz/edma_sram_prefetch.hpp`):** Coordinates Gaudi 2's 5 compute EDMA engines in a ping-pong ring so layer `L+1` weights and KV blocks stream from HBM to SRAM concurrently with layer `L` MME execution.
- **2 MiB HugePage Pinned DMA Pool (`engine/include/banz/pinned_hugepage_cache.hpp`):** Pre-allocates 2 MiB THP/HugeTLB host pages mapped into Gaudi 2's DMA address space for high-bandwidth host KV cache offload/restore and Engram embedding tables.

---

## 7. Verification Suite

Every commit is gated by two tiers of verification:
1. **CPU-Only CTest Suite (12 targets):** Runs in seconds on any Linux `x86_64` machine via `ctest`, validating ABI contracts, packet synthesis, Native MME 182-dword bit-exactness, PreparedChain barrier collapse, RoCE doorbell encoding, polar/INT4 KV math, and speed levers.
2. **Silicon Gate Suite (`tests/` + `banz_gate_bench`):** Executes directly on Intel Gaudi 2 hardware to verify real HBM bandwidth, 0-ULP FP4->FP8 SRAM unpacking, Wave MME MoE pointer-swap, 24-TPC Top-64 vocabulary sampling, and multi-card RoCEv2 collectives.
