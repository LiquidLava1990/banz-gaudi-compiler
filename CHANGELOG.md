# Changelog

All notable changes to `banz-gaudi-compiler` are documented in this file.

## [v1.0.0] - Initial Public Release

### Added
- **Direct-SCAL QMAN/ECB `PreparedChain` Compiler (`engine/`):** Compiles multi-layer execution graphs into hardware-chained Command Submissions across MME, 24 TPC cores, and 5 EDMA engines over `dlopen`-loaded `libscal.so` (collapsing 736 per-op barriers down to 1 outer barrier with `< 0.05 ms/step` host dispatch overhead).
- **Clean-Room Native 182-Dword MME Descriptor Compiler (`native_mme_desc`):** Synthesizes Intel Gaudi 2 MME hardware descriptors directly from GEMM math parameters with zero `libSynapse.so` dependency (`16/16` shapes `100%` bit-exact vs `.bzf1` on real silicon, `0%` overhead).
- **82 LUT-Free Gaudi 2 TPC-C Kernels (`kernels/src/` + `tpc_kernels/`):** Full frontier operator coverage (`meta4=0x00`, `.rodata=0`, `0` VRF spills, `0` SFU LUT ops, `.text < 64 KiB`), including `100%` 0-ULP MXFP4->SRAM unpack (`0/8.4M` weights, `0/32K` scales), Lightning Attention (`#80`), FlashAttention MME prefill, DSA sparse softmax, KDA, GDN, MLA, mHC, Causal Conv1D, Engram gating, `banz_patch_mme_ecb`, and 24-TPC Top-64 sampling (`banz_topk64_bf16`).
- **On-Card Wave MME FP8 Pointer-Swap (`banz_wave_mme_moe`):** Dynamic sparse MoE MME dispatch via `BASE_ADDR_B` patching, `NULL_DESC 0x83FF`, and hardware `RMW BF16 ADD` with `0` custom ARC firmware (`2.20 TB/s = 89.6%` peak HBM2E pure MME microbench; `1.89 TB/s` with 24-TPC patcher; opt-in `off` in live runners).
- **Direct RoCEv2 Scale-Up Collective Engine (`direct_roce_nic` + `banz_qman_roce_doorbell`):** Drives Gaudi 2's 21 internal 100 Gbps RoCEv2 NICs (`900 Gbps/card`) with deterministic fixed-order FP32 reductions and `compute1` ARC LBW doorbell (`12.0-17.8 us` 1-link / `32.3 us` 4-card 3-link mesh; `+3.15%` at live `C=12` TP4 with `100%` bit-exact `4,864/4,864` tokens), plus automatic `FastArShmArena` fallback.
- **Memory & Prefetch Subsystems:** 48 MiB static/scoped SRAM arena (`sram_arena`), 5-EDMA double-buffered prefetch ring (`edma_sram_prefetch`), and 2 MiB hugepage pinned DMA pool (`pinned_hugepage_cache`).
- **Offline CPU Test Suite & GitHub Actions CI:** 12 offline C++20 CTest suites, `banz_dump_mme` offline catalog tool, `Dockerfile`, and Ubuntu 24.04 CPU CI workflow (`.github/workflows/ci.yml`).
- **Dual Licensing:** GNU AGPL-3.0-or-later (`LICENSE`) plus Commercial License (`COMMERCIAL_LICENSE.md`) and third-party attributions (`NOTICE`).
