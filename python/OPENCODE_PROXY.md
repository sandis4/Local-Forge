# Local Forge bridge for OpenCode

This is the minimal integration: OpenCode sends OpenAI-compatible requests to a
small local proxy, and the proxy opens Local Forge, waits for the model to load,
then forwards the request to Local Forge's `/v1` API.

```text
OpenCode -> http://127.0.0.1:8765/v1 -> opencode_proxy.py -> http://127.0.0.1:8000/v1
```

## Quick start

1. Make sure Local Forge has an API key (fixed value `1`) available to OpenCode.
   On Windows:

   ```powershell
   setx LOCAL_FORGE_API_KEY 1
   ```

   Restart the terminal/OpenCode after `setx`.

2. Start the proxy:

   ```powershell
   python "Learning on CPU\python\opencode_proxy.py"
   ```

   Or use `Learning on CPU\python\start_opencode_proxy.bat`.

   The proxy prints its URL. Keep the console open.

3. Add the provider to the global OpenCode config
   (`%USERPROFILE%\.config\opencode\opencode.jsonc` on Windows):

   ```jsonc
   {
     "$schema": "https://opencode.ai/config.json",
     "providers": {
       "local-forge": {
         "name": "Local Forge",
         "package": "@opencode/ai/providers/openai-compatible",
         "env": ["LOCAL_FORGE_API_KEY"],
         "settings": {
           "baseURL": "http://127.0.0.1:8765/v1",
           "headerTimeout": 900000
         },
         "models": {
           "current-activated": {
             "name": "Local Forge — текущая модель",
             "limit": { "context": 32768, "output": 4096 }
           }
         }
       }
     },
     "model": "local-forge/current-activated"
   }
   ```

   `opencode_local_forge.example.jsonc` in this folder is the same snippet.
   Adjust `limit.context` to the context you actually load in Local Forge.

4. In Local Forge open **Настройки → API** once and enable the API on port
   `8000`. The proxy also tries to set `chat_api: true` in
   `%APPDATA%\LocalForge\settings.json` before launching the app, but a
   running instance must be changed in the UI.

5. Send a message in OpenCode. The first request opens Local Forge if it is not
   running. Select the model and CPU/GPU, press **Загрузить**, and the proxy
   forwards the request when `/v1/models` becomes healthy.

## Options

```text
python opencode_proxy.py --help
python opencode_proxy.py --print-config
```

Useful arguments:

- `--port 8765` — proxy port;
- `--api http://127.0.0.1:8000` — Local Forge API;
- `--exe "C:\...\local-forge.exe"` — explicit app path;
- `--wait 600` — how long to wait for model loading;
- `--no-launch` — do not open Local Forge automatically;
- `--no-enable-api` — do not edit `settings.json`.

## Limitations

- This is a proxy, not an OpenCode plugin. The app window opens in the normal
  Chat tab; the model picker and CPU/GPU selector are the existing Local Forge
  controls.
- Tool-call support depends on the loaded model. OpenCode's agent mode needs a
  model that can call tools.
- The API is local-only by default. Do not expose the proxy or Local Forge API
  to the internet.
- For GGUF on GPU, Local Forge needs a CUDA build of `llama-server`; the
  stock `llama_bin` is CPU-only.
