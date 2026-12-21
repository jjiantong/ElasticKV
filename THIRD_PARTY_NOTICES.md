# Third-party notices

ElasticKV contains modified vLLM 0.15.0 source. The upstream Apache License
2.0 and per-file notices are preserved. ElasticKV modifies scheduling,
KV-cache state/transport, Triton attention, and evaluation tooling.
The sparse Marlin code has its own retained license file.

- vLLM v0.15.0 and its bundled third-party files, including the NVIDIA
  NVML wrapper and Swagger UI distribution, retain their upstream file
  notices. Full native builds also fetch components pinned in CMake.
  Refer to each dependency's upstream license.
  [vLLM source and license](https://github.com/vllm-project/vllm/tree/v0.15.0)

## LongBench v1

The prompt templates, generation limits and adapted scoring functions are
from [THUDM/LongBench](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench).
Obtain dataset records and model weights separately under their own terms.

```text
MIT License

Copyright (c) 2023 THU-KEG & Zhipu AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
