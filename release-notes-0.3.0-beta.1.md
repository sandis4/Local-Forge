# Local Forge 0.3.0-beta.1 — Material You, Dory 2.0, DFlash 2

Первая бета ветки 0.3: новый интерфейс Material You, поддержка
looped-модели NVIDIA Dory 2.0 с выбором числа циклов, спекулятивное
декодирование DFlash 2 и оценка памяти под доступную RAM/VRAM.

## Что нового

- **Dory 2.0** (NVIDIA-Nemotron-Labs-Dory2.0-4B): общий блок из 24 слоёв
  повторяется 1–4 раза. В «Параметрах запуска» — выбор числа циклов
  («из модели» или 1–4) и режима KV-кэша (`per_loop` / `last_loop`).
  Приложение читает архитектуру из GGUF и само выбирает сборку
  `llama_bin-dory2/` (llama.cpp из ветки `shan18/nemotron-academia`,
  commit c7a2009); обычные модели и GigaChat 4 продолжают работать на
  прежней `llama_bin/`. Циклы передаются как
  `--override-kv "dory2.num_loops=int:N,dory2.recurrent_kv_cache_mode=str:…"`.
  Проверено на Dory2.0-4B-Q4_K-small: загрузка, ответ чата, разное число
  циклов и `last_loop`.
- **DFlash 2** (спекулятивное декодирование): переключатель в «Параметрах
  запуска», draft-GGUF ищется рядом с моделью (`dflash`/`draft` в имени)
  или выбирается вручную; движок передаёт `--spec-type draft-dflash2`.
- **Оценка памяти** до загрузки: веса + KV-кэш + буфер compute против
  свободной RAM/VRAM; для Dory учитываются циклы и `last_loop` (KV только
  у attention-слоёв). Видна в шапке чата, в «Параметрах запуска» и строкой
  в проверке перед обучением (веса + активации + логиты).
- **Material You**: динамическая палитра M3 из seed-цвета (primary/
  secondary/tertiary, surface-роли, inverse), пилюльные кнопки и
  segmented-кнопки, переключатель 52×32, чипы радиуса 8, карточки 20–24,
  тор-бар 56 px, навигация-пилюля, расширенный FAB, круглые свотчи темы,
  предподсказки в пустом чате.
- **Qwen4 GGUF** (`qwen4exp`) в сборке; **GigaChat 4 GGUF** — отдельной
  сборкой; **вкладка «Инструкции»** с проверкой NVIDIA-драйвера; **OpenCode**
  прокси; ускорение GPU-чата (CUDA для transformers при `auto`); запуск
  чата с чистого движка; исправлен простой GUI (была бесконечная
  перерисовка — теперь 0% CPU в простое).
- Оценка памяти кэшируется, VRAM опрашивается в фоне (GUI не тормозит).

## Установка (Windows)

1. Скачай `local-forge-0.3.0-beta.1-win64.zip`.
2. Нужен Python 3.10+ (python.org, «Add to PATH»).
3. Запусти `setup.bat` — создаст `.venv` и поставит зависимости.
4. Запусти `local-forge.exe`.
5. Модели качаются во вкладке «Хаб» (в архив не входят).

Для GPU: поставь CUDA-сборку PyTorch и драйвер NVIDIA (GGUF-сборки в
архиве — CPU; для Dory/GigaChat/Qwen4 используются разные сборки
`llama_bin`). Для Heretic: [uv](https://docs.astral.sh/uv/) +
`setup_heretic.bat`.

## Linux

Скачай `local-forge-0.3.0-beta.1-linux-x64.tar.gz`, распакуй, запусти
`./setup.sh`, затем `./local-forge`. Linux CI собирает Dory-сборку
автоматически; `llama_bin-dory2` может отсутствовать, если сборка не
удалась — остальные модели работают.

## Важно

- Это бета: возможны ошибки, подписи кода нет — SmartScreen может предупредить.
- Публичный API: ключ `1`, без HTTPS, только Radmin VPN / закрытая сеть.
- Dory 2.0 в llama.cpp пока draft-PR #32766: официальные сборки её не знают.
- DFlash 2 требует подходящий draft GGUF и сборку llama.cpp со `--spec-type`.
- Dory/GigaChat/Qwen4 GGUF в Linux-сборке — только если она собралась с
  соответствующей ветки llama.cpp.

## Исправлено после первого выпуска

- **Лог llama-server больше не ломает загрузку.** При повторной загрузке или
  ретрае старый llama-server мог держать `%TEMP%\local_forge_llama.log`;
  теперь движок сначала останавливает прошлый сервер, закрывает родительский
  хэндл сразу после запуска, а при занятом файле пишет в уникальный
  `local_forge_llama_<random>.log` (или работает без лога), а не падает с
  `PermissionError`. На Windows llama-server привязан к Job Object
  (KILL_ON_JOB_CLOSE) и умирает вместе с движком, даже если GUI убил Python
  по таймауту.
- **Устаревшая ошибка в GUI.** При событии `ready` сбрасывается старая
  ошибка, поэтому сообщение от сорвавшейся попытки больше не висит рядом с
  успешно загруженной моделью (Dory 2.0 при этом загружалась нормально —
  это подтверждают оба журнала).

## EN

Local Forge 0.3.0-beta.1 — first beta of 0.3. Highlights: Material You
redesign, NVIDIA Dory 2.0 looped model support (1–4 loops, per_loop /
last_loop KV, separate llama.cpp build selected by architecture), DFlash 2
speculative decoding, memory estimates vs free RAM/VRAM (including loop
count and last_loop), Qwen4/GigaChat 4 GGUF builds, Instructions tab with
NVIDIA driver check, OpenCode proxy, GPU chat fix, and an idle-repaint fix.

Requires Python 3.10+; run `setup.bat`, then `local-forge.exe`. Public API
uses key `1` without HTTPS — Radmin VPN only.

**Full Changelog**: https://github.com/sandis4/Local-Forge/compare/v0.2.0-beta.3...v0.3.0-beta.1
