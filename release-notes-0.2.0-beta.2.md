# Local Forge 0.2.0-beta.2 — вторая публичная бета

Вторая бета Local Forge: локальный чат с GGUF, хаб Hugging Face, дообучение и
OpenAI-совместимый API — всё в одном окне, без облака.

## Что нового

- **Выбор модели больше не запускает загрузку сразу.** Модель только
  выбирается; контекст, потоки, KV-кэш и адаптер можно поменять заранее,
  затем нажать «Загрузить модель» (в чате или в «Параметрах»).
- **Экспериментальный режим MoE (Gemma 4 MoE, Qwen2/3-MoE, Mixtral).**
  - В чате: веса экспертов читаются с SSD по требованию (top-k роутера) и
    кэшируются с ограничением по RAM (`LOCAL_FORGE_MOE_CACHE_MB`).
  - В GGUF: загрузка без прогрева + сброс страниц после ответа.
  - В обучении: потоковые эксперты для LoRA (autograd перечитывает веса в
    backward, кэш не растёт). Только LoRA, очень медленно — это эксперимент.
- **Исправлен поиск корня проекта.** Exe из `target/release` теперь находит
  `models/` и `database/`, а не считает рабочей папкой `target/release`.
- **Починен вывод GUI/движка** после чистки: восстановлены `println!` вокруг
  `tf!`, протокольные строки парсятся независимо от языка интерфейса.
- Прочая чистка: serde-события хаба/чата, единые таблицы флагов, меньше
  дублирования в GUI и Python-движке.

## Установка (Windows)

1. Скачай `local-forge-0.2.0-beta.2-win64.zip`.
2. Нужен Python 3.10+ (python.org, «Add to PATH»).
3. Запусти `setup.bat` — создаст `.venv` и поставит зависимости.
4. Запусти `local-forge.exe`.
5. Модели качаются во вкладке «Хаб» (в архив не входят).

Для Heretic: установи [uv](https://docs.astral.sh/uv/) и запусти
`setup_heretic.bat`.

## Linux

Скачай `local-forge-0.2.0-beta.2-linux-x64.tar.gz`, распакуй и запусти
`./setup.sh`, затем `./local-forge`.

## Важно

- Это бета: возможны ошибки, подписи кода нет — SmartScreen может предупредить.
- Публичный API: фиксированный ключ `1`, без HTTPS. Только Radmin VPN /
  закрытая сеть, не открывай порт в интернет.
- Инференс и обучение на CPU; CUDA-сборка не входит.
- MoE-режим экспериментальный: возможны падения и очень медленная работа,
  особенно при обучении.

## EN

Local Forge 0.2.0-beta.2 — second public beta: local GGUF chat, HF hub,
SFT/ORPO/KD/Heretic training, OpenAI-compatible API and RU/EN UI.

Highlights: models no longer auto-load on selection (configure first, then
press Load); experimental MoE expert streaming from SSD for transformers chat,
GGUF (no warmup + page drop) and LoRA training; fixed project-root detection
when the exe is run from `target/release`.

Requires Python 3.10+; run `setup.bat`, then `local-forge.exe`. The public API
uses key `1` without HTTPS — Radmin VPN only. CPU-only build; models are
downloaded separately.

**Full Changelog**: https://github.com/sandis4/Local-Forge/compare/beta...v0.2.0-beta.2
