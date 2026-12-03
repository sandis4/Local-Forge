# Local Forge 0.2.0-beta.3 — третья публичная бета

Третья бета Local Forge: локальный чат с GGUF, хаб Hugging Face, дообучение и
OpenAI-совместимый API — всё в одном окне, без облака. Главное в этой версии —
GPU: выбор устройства, QLoRA 4-bit и поддержка GigaChat 4.

## Что нового

- **Выбор устройства Авто / CPU / GPU** в настройках: применяется к чату и
  обучению. Для CUDA нужна CUDA-сборка PyTorch и драйвер NVIDIA.
- **QLoRA 4-bit на GPU** — рабочий путь для 8 ГБ VRAM: Gemma 4 E2B (10.2 ГБ)
  грузится в NF4 (~6.7 ГБ VRAM) и обучается. AMP для QLoRA отключается.
- **GigaChat 4**:
  - HF-модели с `trust_remote_code` (`GigaChat4ForCausalLM`);
  - GGUF: Windows `llama-server` собран из draft PR llama.cpp #32767
    (commit b7d68b6), архитектура `gigachat4`; для gigachat-файлов
    автоматически `--jinja`, `--reasoning-format deepseek`, `-np 1`,
    а также `--cpu-moe` — эксперты в RAM/на диске, не в VRAM.
  - Linux CI пока использует официальный llama.cpp, который GigaChat 4
    не знает; для Linux нужна ручная сборка из PR.
- **Эксперимент CPU+GPU (`--cpuandgpu`)**: `accelerate.device_map` кладёт
  часть слоёв на GPU, часть на CPU. Медленнее чистой GPU, но быстрее CPU;
  имеет смысл только при нехватке VRAM.
- **Окно «Обязательные ресурсы»** при старте: проверяет Python, модули
  (`torch`, `transformers`, `peft`, `safetensors`, `psutil`), CUDA
  (`torch.cuda.is_available`, версия, имя GPU) и llama-server. Кнопки
  «Скачать Python», «Установить зависимости», «Как включить GPU»,
  «Проверить снова».
- **Диагностика чата**: `chat_engine` пишет stderr в
  `%TEMP%\local_forge_chat.log`; GUI больше не висит вечно — при молчании
  движка показывает ошибку и хвост журнала. Кнопка «Копировать» копирует
  весь журнал обучения.
- Отключены hub-ядра transformers (`USE_HUB_KERNELS=NO`) — больше нет спама
  `WARNING:kernels._internals` и зависаний на Windows без triton.
- `stop`/`pause` работают во время загрузки модели (слушатель команд стартует
  до загрузки).
- Смена LoRA-адаптера выгружает текущий движок; при `device=cpu` модель
  больше не квантизуется на CUDA.

## Установка (Windows)

1. Скачай `local-forge-0.2.0-beta.3-win64.zip`.
2. Нужен Python 3.10+ (python.org, «Add to PATH»).
3. Запусти `setup.bat` — создаст `.venv` и поставит зависимости
   (включая `bitsandbytes` для QLoRA).
4. Запусти `local-forge.exe`.
5. Модели качаются во вкладке «Хаб» (в архив не входят).

Для GPU: поставь CUDA-сборку PyTorch (на Windows `pip install torch` обычно
даёт CUDA) и драйвер NVIDIA. Для Heretic: [uv](https://docs.astral.sh/uv/) +
`setup_heretic.bat`.

## Linux

Скачай `local-forge-0.2.0-beta.3-linux-x64.tar.gz`, распакуй, запусти
`./setup.sh`, затем `./local-forge`. `setup.sh` ставит CPU-сборку PyTorch;
для GPU переустанови torch на CUDA вручную.

## Важно

- Это бета: возможны ошибки, подписи кода нет — SmartScreen может предупредить.
- Публичный API: ключ `1`, без HTTPS, только Radmin VPN / закрытая сеть.
- GigaChat 4 GGUF в Linux-сборке не загрузится (официальный llama.cpp ещё
  не знает `gigachat4`).
- QLoRA на 8 ГБ работает впритык; при OOM уменьши контекст/батч.

## EN

Local Forge 0.2.0-beta.3 — third public beta. Highlights: Auto/CPU/GPU device
selection, QLoRA 4-bit training for 8 GB GPUs (Gemma 4 E2B ~6.7 GB VRAM),
GigaChat 4 support (HF `trust_remote_code` + Windows GGUF build from llama.cpp
PR #32767), experimental `--cpuandgpu` layer split, startup resource check with
CUDA detection, persistent chat engine logs and a watchdog, disabled
transformers hub kernels, and working stop/pause during model loading.

Requires Python 3.10+; run `setup.bat`, then `local-forge.exe`. The public API
uses key `1` without HTTPS — Radmin VPN only. CPU-only Linux build by default;
install CUDA PyTorch manually for GPU.

**Full Changelog**: https://github.com/sandis4/Local-Forge/compare/v0.2.0-beta.2...v0.2.0-beta.3
