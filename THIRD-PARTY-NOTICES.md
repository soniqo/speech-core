# Third-party notices

Binary distributions of the `speech` package (the `.deb`, `.tar.gz`, and
Windows `.zip` packages published on GitHub Releases) bundle the following
third-party runtime libraries. The speech-core source tree also vendors the
source-only components noted below.

## ONNX Runtime

- **Files:** `lib/speech/libonnxruntime.so*` on Linux;
  `bin/onnxruntime.dll` and `bin/onnxruntime_providers_shared.dll` on Windows
- **Source:** https://github.com/microsoft/onnxruntime (prebuilt release binaries)
- **License:** MIT — https://github.com/microsoft/onnxruntime/blob/main/LICENSE
- Copyright (c) Microsoft Corporation

The Windows ZIP also includes the Microsoft Visual C++ runtime DLLs needed by
the official ONNX Runtime binary. They are redistributed under the Visual
Studio license terms that accompany the Microsoft build tools.

## LiteRT (`libLiteRt.so`)

- **Files:** `lib/speech/libLiteRt.so`
- **Source:** extracted from Google's [`ai-edge-litert`](https://pypi.org/project/ai-edge-litert/)
  PyPI package (see `scripts/fetch_litert.sh`); upstream repository
  https://github.com/google-ai-edge/LiteRT
- **License:** Apache License 2.0 —
  https://github.com/google-ai-edge/LiteRT/blob/main/LICENSE
- Copyright Google LLC. This product includes software developed at Google
  as part of the LiteRT / TensorFlow Lite projects. Use of this library does
  not imply endorsement by Google.

The LiteRT shared library statically incorporates the following components,
each under its own permissive license:

| Component | License |
|---|---|
| TensorFlow / TensorFlow Lite | Apache-2.0 |
| XNNPACK | BSD-3-Clause |
| Eigen | MPL-2.0 |
| FlatBuffers | Apache-2.0 |
| ruy | Apache-2.0 |
| farmhash | MIT |
| FP16 / pthreadpool / cpuinfo | BSD-2/3-Clause |
| Abseil | Apache-2.0 |

Refer to the upstream LiteRT repository's `LICENSE` and third-party notices
for the complete texts.

## Vendored headers (source tree)

- **Files:** `third_party/litert/` (LiteRT 2.4.1 C API headers)
- **Source:** [LiteRT 2.4.1 C++ SDK](https://github.com/google-ai-edge/LiteRT/releases/tag/v2.4.1)
- **License:** Apache License 2.0 (same as LiteRT above)

## Vendored source (source tree)

### sherpa-onnx SentencePiece tokenizer algorithm

- **Files:** `src/models/pocket/pocket_tts_tokenizer.cpp`
- **Source:** adapted from `sherpa-onnx/csrc/sentence-piece-tokenizer.cc`
  in https://github.com/k2-fsa/sherpa-onnx
- **License:** Apache License 2.0
- Copyright 2026 Xiaomi Corporation.
- **Used by:** the Pocket TTS ONNX backend. No sherpa-onnx runtime code or
  library is linked into speech-core.

### Ooura FFT

- **Files:** `third_party/fftooura/`
- **Source:** local C++ port of Takuya Ooura's `fft4g`, plus a small C++ wrapper.
- **License:** Ooura FFT license — permits use, copy, modification, and distribution
  for any purpose, including commercial use, without fee; modified code should
  refer to the package.
- Copyright Takuya OOURA, 1996-2001.
- **Used by:** `speech_core::audio::fft_real` / `speech_core::audio::ifft_real`

### KISS FFT

- **Files:** `third_party/kissfft/`
- **Source:** https://github.com/mborgerding/kissfft
- **License:** BSD 3-Clause (see `third_party/kissfft/COPYING`)
- Copyright (c) 2003-2010 Mark Borgerding.
- **Used by:** the native 960-point DeepFilterNet3 STFT/iSTFT and the
  arbitrary-size Indic-Mio host ISTFT.

## Models

No machine-learning model weights are included in any speech-core package. Models
are downloaded separately by the user at runtime (see
`scripts/download_models.sh`, `scripts/download_models_litert.sh`, and
`docs/models.md`) and are governed by their own licenses as published on
their respective HuggingFace repositories.

The optional ONNX backend includes weight-free streaming graph templates derived
from DeepFilterNet3 v0.5.6 (`src/models/deepfilter/deepfilter_streaming_graph.inc`
and `src/models/deepfilter/deepfilter_rust_graphs.inc`). Their weights are loaded
from the separately downloaded source models. DeepFilterNet
is Copyright (c) 2021 Hendrik Schröter, distributed here under its MIT license
option (see `third_party/deepfilter/LICENSE-MIT`). Source:
https://github.com/Rikorose/DeepFilterNet.

The full license is reproduced here so binary packages retain its notice:

```text
The MIT License (MIT)
Copyright (c) 2021 Hendrik Schröter

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
the Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```

The optional Pocket TTS bundle is published separately at
https://huggingface.co/soniqo/Pocket-TTS-100M-ONNX-INT8 under CC BY 4.0. Its
fixed voice was performed by Alba MacKenna; retain that attribution when the
bundle is redistributed or used in product notices.

The optional Smart Turn v3.2 bundle is published separately at
https://huggingface.co/soniqo/Smart-Turn-v3.2-ONNX under the BSD-2-Clause
license, Copyright (c) 2024-2025 Daily (Pipecat). Binary redistributions of
the model files must reproduce that copyright notice, the license conditions,
and the disclaimer in the documentation or other materials provided with the
distribution.
