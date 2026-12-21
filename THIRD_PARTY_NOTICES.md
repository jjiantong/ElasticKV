# Third-party notices

This checkout contains modified [vLLM 0.15.0](https://github.com/vllm-project/vllm/tree/v0.15.0)
source under the [Apache License 2.0](LICENSE).
It includes the Static FP8 Triton attention backend, benchmark metrics and
A100 validation tools.

Bundled third-party components, including the NVIDIA NVML wrapper and
Swagger UI distribution, retain their upstream notices. See the separate
[sparse Marlin license](csrc/quantization/marlin/sparse/LICENSE).
Native builds can fetch additional dependencies specified in CMake.
Model weights and external datasets are subject to their own terms.
