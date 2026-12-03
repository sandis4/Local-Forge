# llama.cpp fork for Local Forge

Pinned to llama.cpp PR #32767 (GigaChat 4 support), commit `b7d68b6e`.
Private fork; not submitted upstream.

## Patch

`expert-evict.patch` adds:

- `llama_model_evict_expert_pages()` in `include/llama.h` / `src/llama-model.cpp`;
- `POST /evict-experts` in `llama-server`;
- eviction only for host tensors whose name contains `_exps`;
- Windows: `OfferVirtualMemory(VmOfferPriorityVeryLow)`;
- Linux/macOS: `madvise(MADV_DONTNEED)`;
- attention, KV cache, embeddings and other tensors are not touched.

## Build (Windows, MinGW/Ninja)

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DGGML_CUDA=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=OFF `
  -DCMAKE_CXX_FLAGS="-D_WIN32_WINNT=0x0A00 -DWINVER=0x0A00"
cmake --build build --target llama-server --parallel 12
```

The result is `build/bin/llama-server.exe` (mostly static). Copy it to
`llama_bin/llama-server.exe`.

## API

`POST http://127.0.0.1:<port>/evict-experts` returns `{"status":"ok"}`.
`chat_engine.py` calls it after a response when
`LOCAL_FORGE_MOE_TRIM=auto|always`; if the endpoint is absent (old binary)
it falls back to the old whole-process page drop.
