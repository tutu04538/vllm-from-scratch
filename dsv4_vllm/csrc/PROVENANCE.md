# SM120 native operators

The CUDA sources and their headers in this directory are adapted from the Apache-2.0 vLLM 0.28.0 source distribution. Its SHA-256 is `ac96dd0ec5be9c13f2aa4bfb50498c4727110406f6e4980b58a4097e4d18634a`. The source layout under `libtorch_stable/` follows that release. The license is included in `LICENSE`; existing copyright notices on individual files apply.

The local bindings register ten operations under `torch.ops.minivllm_dsv4`. The grouped Marlin selector and BF16/E2M1/E8M0 kernel instantiations were generated with the upstream MoE Marlin generator for architecture 12.0, restricting its configurations to BF16 input, E2M1 weights and group-32 UE8M0 scales. The architecture flag used to compile these sources is `sm_120`. The `sm80_` prefix on the generated file identifies the upstream template family. The extension builds with PyTorch, CUDA and the sources in this checkout. It has its own registrations and shared library.

The Triton kernels for Q/KV normalization, inverse RoPE, indexer quantization and state insertion are adapted from the same Apache-2.0 source distribution. Their upstream modules were under `models/common/ops` and `models/deepseek_v4/{common,nvidia}/ops`. The slim checkout uses Triton for mHC and main attention compression. FlashInfer supplies the SM120 sparse MLA runner. The local Python files implement weight layout conversion, routing and collective orchestration.

The standalone DeepGEMM dependency used for acceptance was built from the DeepSeek-AI/DeepGEMM source at `8b1392b978f5a03c828dd1711090d7fb50958b8a`, with its pinned CUTLASS and fmt submodules. The built wheel, license and build log are kept with the machine's 002 artifacts.
