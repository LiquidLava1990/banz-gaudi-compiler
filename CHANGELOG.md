# Changelog

All notable changes to `banz-gaudi-compiler` are documented in this file.

## [v1.1.0] - Single-CCB Wave MME + ARC ABI v4, 85 LUT-Free TPC Kernels & Zero-Skip Golden MME Tests

### Added
- **Single-CCB `PreparedChain` + `ChainOpKind::kWaveMmeOp9` (`engine/` + `tools/banz_wave_mme_moe.hpp`):**
  - Single-CCB command dispatch (`256 B` CCB, `outer_bar=1`, `fences=0`) with full `ChainOpKind::kWaveMmeOp9` support for dynamic MoE waves.
  - Zero-firmware single-chain Wave MME silicon-verified at **`2,248.7 GB/s` (`91.8%` Gaudi 2 HBM2E roof)** on 42-layer GLM shapes.
  - Volatile user-space `~11 KB` custom MME Engine ARC ABI v4 (`fw_v1.2a`, `CQ_CTL_CI_4`-gated burst-DMA + stride math) silicon-verified **`10,485,760/10,485,760` bit-exact** at `TELEM=0`, **`1,576 GB/s`** on DFlash2 `T=8 U=64`, and **`0/8` ECC**.
- **3 New LUT-Free Gaudi 2 TPC-C Kernels (`82 -> 85/85` ELFs, `meta4=0x00`, `.rodata=0`, `0` spills):**
  - `tpc_kernels/banz_apply_penalties_bf16.c` + `tools/banz_device_penalty.hpp` + `tests/test_banz_device_penalty.cpp` (`372,389/372,389` checks): 24-TPC on-card CoW repetition/frequency/presence penalty masking.
  - `tpc_kernels/banz_moe_gu_scale_swiglu_f8_bf16.c`: fused MoE gate+up dequant scale + SwiGLU + FP8 requant.
  - `tpc_kernels/banz_moe_dn_scale_scatter_bf16.c`: fused MoE down-projection dequant scale + weighted scatter-add (together cutting 84 ops/step).
- **13th CPU CTest Suite & Embedded Zero-Skip Golden MME Suite:**
  - Added `engine/tests/test_edma_sram_prefetch.cpp` (`banz_edma_sram_prefetch`, 13/13 CTest suites total).
  - Embedded all **16/16 hardware golden MME descriptor shapes** directly inside `tests/test_banz_native_mme_desc.cpp` across all 7 Gaudi 2 geometries (zero external file dependency, zero `[SKIP]` tests).
  - Expanded `tests/test_banz_wave_mme_moe.cpp` to **447/447 unit checks** covering ABI v2/v3/v4, single-CCB sched fences, and `kWaveMmeOp9` barrier regressions.
- **Security & Governance:** Added `SECURITY.md` and `.github/CODEOWNERS`.

### Changed
- **Environment-Driven Module Isolation (`engine/src/hw_direct_scal.cpp`):** Replaced hardcoded module ID guards with clean environment-driven `BANZ_ALLOWED_MODULES` and `BANZ_DENIED_MODULES` parsing for external multi-tenant Gaudi 2 hosts.
- **Test Hygiene & Renames:** Renamed barrier regression test to `engine/tests/test_pchain_barriers.cpp` (`banz_pchain_barriers`), scrubbed internal dev comments, and updated Ubuntu 24.04 CI (`.github/workflows/ci.yml`) to build and verify all 13 CTest suites, standalone test binaries, and `banz_codegen_tpc.py --self-test`.

---

## [v1.0.0] - Initial Public Release

### Added
- **Direct-SCAL QMAN/ECB `PreparedChain` Compiler (`engine/`):** Compiles multi-layer execution graphs into hardware-chained Command Submissions across MME, 24 TPC cores, and 5 EDMA engines over `dlopen`-loaded `libscal.so`.
- **Clean-Room Native 182-Dword MME Descriptor Compiler (`native_mme_desc`):** Synthesizes Intel Gaudi 2 MME hardware descriptors directly from GEMM math parameters with zero `libSynapse.so` dependency.
- **82 LUT-Free Gaudi 2 TPC-C Kernels (`kernels/src/` + `tpc_kernels/`):** Full frontier operator coverage (`meta4=0x00`, `.rodata=0`, `0` VRF spills, `.text < 64 KiB`), including `100%` 0-ULP MXFP4->SRAM unpack, Lightning Attention, FlashAttention MME prefill, DSA sparse softmax, KDA, GDN, MLA, mHC, Causal Conv1D, Engram gating, `banz_patch_mme_ecb`, and 24-TPC Top-64 sampling (`banz_topk64_bf16`).
- **Direct RoCEv2 Scale-Up Collective Engine (`direct_roce_nic` + `banz_qman_roce_doorbell`):** Drives Gaudi 2's 21 internal 100 Gbps RoCEv2 NICs (`900 Gbps/card`) with deterministic fixed-order FP32 reductions and `compute1` ARC LBW doorbell, plus automatic `FastArShmArena` fallback.
- **Memory & Prefetch Subsystems:** 48 MiB static/scoped SRAM arena (`sram_arena`), 5-EDMA double-buffered prefetch ring (`edma_sram_prefetch`), and 2 MiB hugepage pinned DMA pool (`pinned_hugepage_cache`).
- **Dual Licensing:** GNU AGPL-3.0-or-later (`LICENSE`) plus Commercial License (`COMMERCIAL_LICENSE.md`) and third-party attributions (`NOTICE`).
