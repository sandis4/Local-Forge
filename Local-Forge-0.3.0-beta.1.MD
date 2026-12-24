# Local Forge 0.3.0-beta.1 — журнал добавлений

Здесь фиксируем всё, что добавляется в проект после публичной беты 0.2.0-beta.1.
Формат: что добавлено, зачем, как включить и чем это ограничено.
Журнал ведётся для текущей ветки разработки 0.3.0-beta.1; изменения
0.2.0-beta.3 остаются ниже как история.

Дата начала: 2026-11-28.

---

## 1. Выбор модели без автозапуска

### Что было
Выбор модели в меню чата сразу отправлял `load` в движок. Поменять
контекст, потоки, KV-кэш или адаптер до загрузки было нельзя.

### Что стало
- Выбор модели только запоминает её и переводит чат в состояние `Unloaded`.
- Старый движок при смене модели гасится, чтобы статус `Ready` не относился
  к уже другой модели и чтобы освободить RAM.
- В строке композера появляется кнопка **«Загрузить модель»**.
- В диалоге **«Параметры»** по-прежнему есть кнопка «Загрузить модель» —
  можно сначала поменять настройки, потом загрузить.
- Хаб → «Использовать модель» идёт через тот же путь (`Chat::select_model`).
- Пока идёт загрузка/генерация/агент, смена модели игнорируется.

### Файлы
- `src/chat.rs` — `select_model()`, `unload()`, кнопка загрузки.
- `src/gui.rs` — хаб использует `select_model()`.
- `src/i18n.rs` — подсказка «Выбери модель сверху.»
- тест `selecting_model_waits_for_explicit_load`.

---

## 2. Экспериментальный ленивый режим MoE (Gemma 4 E2B и подобные)

### Идея
Как Edge0 (стриминговый MoE-инференс): не держать в RAM веса всех экспертов. На каждом слое роутер
выбирает top-k экспертов, и только их веса читаются из safetensors на диск-
запросах. Остальные эксперты остаются только на SSD. Прочитанные веса
попадают в ограниченный LRU-кэш; старые вытесняются.

**Это сознательно экспериментальный режим:** много мелких чтений с SSD,
page cache и CPU работают на пределе. Цель — проверить сам подход и получить
рабочую основу; предсказание следующих экспертов (как обученный роутер в
Edge0) пока не реализовано.

### Как включить
**Настройки → Чат → «MoE: грузить только используемые эксперты (эксперимент)»**
или в чате: **Параметры → тот же чекбокс**. Оба места меняют одно значение
и сохраняют его.

Настройка сохраняется в `%APPDATA%\LocalForge` (`chat_moe_lazy`).
Применяется при следующей загрузке модели и работает для обоих путей:
transformers (safetensors) и GGUF (llama.cpp).

Размер кэша экспертов — переменная окружения `LOCAL_FORGE_MOE_CACHE_MB`
(по умолчанию ~25% свободной RAM, не больше 2048 МБ и не меньше 256 МБ).

### Что происходит технически
1. GUI передаёт в `chat_engine.py` команду `load` с полем `"moe_lazy": true`.
2. `TransformersBackend` передаёт флаг в `model_loader.load_model_auto(..., moe_lazy=True)`.
3. Загрузчик проверяет конфиг (`num_experts`, `num_local_experts`,
   `n_routed_experts`, `moe_intermediate_size` и т.п.).
4. Модель строится на meta-устройстве, все **неэкспертные** веса
   подставляются через mmap.
5. Модули экспертов (`*Experts` с `gate_up_proj`/`down_proj` — Gemma 4 MoE,
   Qwen2/3-MoE, Mixtral и т.п.) **не заполняются вообще**. Вместо этого их
   `forward` подменяется на потоковый:
   - считается тот же `top_k`, что и у штатного роутера;
   - для каждого вызванного эксперта читается только его срез
     `gate_up_proj[e]` / `down_proj[e]` (или отдельные
     `gate_proj/up_proj/down_proj` в старом формате чекпоинта);
   - математика слоя повторяет штатную (проверено сравнением логитов).
6. Прочитанные веса кладутся в `_StreamExpertCache` — LRU с лимитом байт.
   При переполнении старые тензоры удаляются и память освобождается.
7. Если архитектура не опознана, включается старый запасной режим:
   mmap + сброс страниц экспертов после генерации.
8. В `info` события `ready` добавляются `moe_lazy: true` и `moe_stream: true`.

### GGUF-ветка (Qwen3-MoE и другие MoE в GGUF)
llama.cpp и так грузит GGUF через mmap и трогает только выбранных
экспертов, поэтому здесь эксперимент другой:
- при включённой настройке добавляется `--no-warmup` (прогрев не читает
  веса всех экспертов на старте);
- после каждого ответа вызывается сброс страниц:
  - **Windows** — `EmptyWorkingSet` для процесса `llama-server`
    (выгружает весь рабочий набор, не только экспертов);
  - **Linux/macOS** — `posix_fadvise(POSIX_FADV_DONTNEED)` для файла GGUF
    (сбрасывает page cache именно модели).
- в статусе модели появляется пометка `MoE mmap`.

Проверено на существующем GGUF (Forge-1-E2B-Q4_K_M): загрузка без
прогрева, два ответа подряд, сброс страниц между ними, процесс жив,
RSS рабочего набора падает до ~0 МБ, повторная генерация работает.

### Ограничения (важно)
- Поддержаны архитектуры с модулем `*Experts` и `gate_up_proj`/`down_proj`.
  Экзотические MoE с другой раскладкой пока идут по запасному пути.
- Предсказания следующего набора экспертов нет: кэш прогревается только
  фактическими вызовами. На первом токене и при смене темы будет много
  чтений с SSD.
- Режим несовместим с LoRA-адаптером (при адаптере автоматически
  отключается) и с 4-bit GPU (bitsandbytes).
- Не используется при обучении.
- Работает с safetensors (transformers) и GGUF (llama.cpp). На Windows
  GGUF-ветка выгружает весь рабочий набор `llama-server`, не только
  экспертов; KV-кэш тоже уходит в pagefile — это самый тяжёлый вариант.
- Скорость на реальной большой MoE-модели не измерялась; на CPU ожидаемо
  медленно, зато RAM ограничен кэшем, а не числом экспертов.

### Файлы
- `python/model_loader.py` — `_is_moe_config()`, `_stream_specs()`,
  `_StreamExpertCache`, `_make_stream_forward()`, `trim_expert_pages()`
  (запасной путь), параметр `moe_lazy`.
- `python/chat_engine.py` — `TransformersBackend(moe_lazy=...)`, отключение
  при LoRA, парсинг `moe_lazy` из команды `load`; `GgufBackend(moe_lazy=...)`,
  `--no-warmup` и `_trim_pages()` после ответа.
- `src/chat.rs` — поле `moe_lazy`, передача в `load`.
- `src/settings.rs` — `chat_moe_lazy`.
- `src/gui.rs` — чекбокс в настройках и в «Параметрах» чата.
- `src/i18n.rs` — RU/EN строки.

### Что дальше (кандидаты)
- Предсказание следующего набора экспертов (обученный или эвристический
  роутер) и асинхронный prefetch, как в Edge0.
- Кэш с приоритетом «горячих» экспертов на слой, а не общий LRU.
- Поддержка остальных раскладок MoE (DeepSeek, GPT-OSS, Llama 4 и т.п.).
- Настройка размера кэша в GUI.

---

## 3. Корень проекта определяется вверх по папкам

### Что было
Если запустить `target/release/local-forge.exe` из его папки, приложение
считало рабочей папкой `target/release`. Проверка под железо показывала
`models/gemma_base` и `database/train_all.jsonl` как отсутствующие, хотя
они лежат в корне проекта.

### Что стало
`workspace()` теперь ищет `models/` или `database/` не только в cwd и
одной папке выше, а до 6 уровней вверх — и от cwd, и от папки с exe.
Поэтому exe из `target/release` и exe в `Learning on CPU` одинаково
находят корень проекта.

Свежий exe дополнительно положен в привычное место
`Learning on CPU/local-forge.exe`; старый (11.11.2026) сохранён как
`local-forge-11.11.2026.exe.bak`.

### Файлы
- `src/main.rs` — `find_project()`, обновлённый `workspace()`.

---

## 4. Потоковые эксперты при обучении (эксперимент, только LoRA)

### Что добавлено
Тот же механизм, что в чате, теперь работает и в тренере:
- чекбокс **«MoE: потоковые эксперты с SSD (эксперимент, только LoRA)»**
  в блоке «Точность, память и железо»;
- CLI-флаг `--moe_lazy` (main.py → TrainingConfig.moe_lazy);
- загрузчик оставляет веса экспертов на диске, forward читает только
  выбранных роутером.

### Как работает backward
Так как база заморожена (LoRA), веса экспертов не требуют градиента.
Добавлен `_StreamLinear` (autograd.Function):
- forward: `linear(x, W)`, W читается из кэша/с диска;
- backward: W **не хранится в графе**, а читается заново, считается
  только `grad_x = grad_out @ W`.
Поэтому кэш остаётся ограниченным и при обучении, а не растёт от шага к шагу.
Gradient checkpointing совместим — при рекомпьюте эксперты читаются ещё раз.

### Ограничения
- Только `tune_mode = "lora"`. При `full`/GaLore режим автоматически
  выключается (веса экспертов остаются meta и не обучались бы).
- Несовместим с `torch.compile` — при включении обоих режим выключается.
- 4-bit GPU (QLoRA NF4) несовместим: включается обычная загрузка.
- Каждый шаг читает экспертов с SSD: обучение будет **очень** медленным,
  особенно с gradient checkpointing (двойное чтение). Это эксперимент.
- Размер кэша — `LOCAL_FORGE_MOE_CACHE_MB` (как в чате).

### Проверка
На мини-Qwen3-MoE (2 слоя, 8 экспертов, stacked-чекпоинт):
- loss и градиенты LoRA-параметров при `moe_lazy=True` совпадают с обычной
  загрузкой: `dloss = 0.0`, `grad maxdiff = 0.0`;
- проверено и без checkpointing (grad по входам), и с gradient checkpointing;
- один реальный шаг `loss.backward()` проходит, все LoRA-градиенты конечны.

### Файлы
- `python/model_loader.py` — `_StreamLinear`, потоковый forward.
- `python/trainer.py` — проверки совместимости, передача `moe_lazy`.
- `python/config.py` — `moe_lazy`.
- `python/main.py` — `--moe_lazy`.
- `src/main.rs` — поле `Launch.moe_lazy`, CLI и аргументы.
- `src/gui.rs` — чекбокс в форме обучения, флаг-парсер.
- `src/validate.rs` — зеркало настроек.

---

## 5. Окно «Обязательные ресурсы» при старте

### Зачем
Python может оказаться не там, где ожидается: на этой машине весь Python
лежал в venv Hermes-Agent, и после закрытия PyPath зависимости пропали.
Раньше приложение просто не могло запустить движок. Теперь при старте GUI
проверяет окружение в фоне и, если чего-то не хватает, открывает отдельное
окно с просьбой установить ресурсы.

### Что проверяется
`src/setup_check.rs` запускает `python -c` с `importlib.util.find_spec`
(без импорта torch, быстро):
- интерпретатор запускается;
- есть модули `torch`, `transformers`, `peft`, `safetensors`, `psutil`;
- если torch есть — импортируется и проверяется CUDA:
  `torch.cuda.is_available()`, `torch.version.cuda`, имя GPU;
- есть `llama_bin/llama-server(.exe)` для GGUF.

### Что в окне
- путь к найденному Python или ошибка запуска;
- список отсутствующих модулей;
- статус PyTorch CUDA: версия и имя GPU или предупреждение, что torch
  CPU-only;
- предупреждение про llama-server;
- кнопки: **Скачать Python** (python.org), **Установить зависимости**
  (запускает `setup.bat` / `setup.sh` в отдельном терминале),
  **Как включить GPU** (pytorch.org), **Проверить снова**,
  **Открыть настройки**, **Закрыть**.

Окно открывается и тогда, когда выбран GPU, а `torch.cuda.is_available()`
вернул `false`.

Проверка не блокирует запуск GUI: окно появляется после сплэша. Повторная
проверка заново резолвит Python и видит `<ws>/.venv`, созданный setup-скриптом.
Свой путь можно указать в Настройки → Пути (`python.txt` рядом с exe или
поле Python).

### Файлы
- `src/setup_check.rs` — фоновая проверка.
- `src/gui.rs` — `SetupState`, окно, кнопки, запуск setup.
- `src/main.rs` — `resolve_python` теперь смотрит и `<ws>/.venv`.
- `src/i18n.rs` — RU/EN строки.

---

## 6. Выбор CPU / GPU

### Что добавлено
Общая настройка **Настройки → Устройство → Авто / CPU / GPU**. Одна на весь
проект: применяется к чату и к обучению.

- **Авто** — для обучения CUDA, если доступна, иначе CPU; для чата CPU
  (консервативно, чтобы 9B-модель не улетела в 8 ГБ VRAM).
- **CPU** — принудительно CPU.
- **GPU** — принудительно CUDA.

В карточке «Устройство» показывается статус CUDA (версия, имя GPU или
«PyTorch CPU-only») и есть кнопка **«Проверить окружение»** — она заново
запускает проверку из окна ресурсов.

CLI: `--device auto|cpu|cuda`; конфиг: `config.device`.

### Чат
- transformers: при GPU модель после загрузки переносится `model.to("cuda")`;
  если `torch.cuda.is_available() == False` — понятная ошибка с просьбой
  поставить CUDA-сборку PyTorch/драйвер. MoE-стриминг на GPU отключается.
- GGUF: если рядом с `llama-server` есть `ggml-cuda.dll`/`libggml-cuda.so`,
  добавляется `-ngl 99`; иначе предупреждение и CPU (в релизе llama.cpp
  CPU-сборка).

### Обучение
- `--device cuda` без CUDA → `SystemExit` (без тихого отката).
- `--device cpu` — даже если CUDA есть.
- mmap-модель на GPU не переносится: нужен `--quant4 on` или модель
  меньше VRAM; тренер пишет это в лог.

### Ограничения
- Нужна CUDA-сборка PyTorch (на Windows `pip install torch` обычно даёт
  CUDA; Linux `setup.sh` ставит CPU-сборку — для GPU переустановить вручную).
- Для GGUF нужна CUDA-сборка llama.cpp; текущий `llama_bin` — CPU.
- Настройка «GPU» без драйвера/сборки не «схитрит» и не переключится молча
  на CPU — будет ошибка.

### Файлы
- `src/settings.rs` — `device`.
- `src/gui.rs` — карточка «Устройство», передача в чат/обучение.
- `src/chat.rs` — `device` в команде `load`.
- `src/main.rs` — `Launch.device`, `--device`.
- `python/config.py`, `python/main.py`, `python/trainer.py` — выбор устройства.
- `python/chat_engine.py` — GPU в transformers и `-ngl` в GGUF.

---

## 7. Поддержка GigaChat 4

### Что это за архитектура
GigaChat 4 — гибридный MoE от Sber: 37B-A4B и 708B-A41B, 32/64 слоя,
чередование Gated DeltaNet (GDN) и MLA с DeepSeek Sparse Attention (DSA),
192/256 экспертов, 8 активных + 1 shared, контекст до 1M.
HF-чекпоинты (`ai-sage/GigaChat4-*`) идут с `trust_remote_code` и FP8.

### Что добавлено
- **HF/transformers:** `model_loader` теперь передаёт
  `trust_remote_code=True` в `AutoConfig`/`AutoModelForCausalLM`
  (`from_pretrained` и `from_config`). Это нужно для кастомного
  `modeling_gigachat4.py`; без флага загрузка падала на неизвестной
  архитектуре.
- **GGUF:** собрана Windows CPU-сборка `llama-server` из draft PR
  llama.cpp **#32767** (commit b7d68b6, ветка `pr-32767`). В бинаре есть
  архитектура `gigachat4`; старый `llama_bin` сохранён как
  `llama_bin-cpu-old`, новый — в `llama_bin/llama-server.exe`.
- Для файлов с `gigachat` в имени автоматически добавляются:
  `--jinja`, `--reasoning-format deepseek`, `-np 1`
  (гибридные GDN-слои быстрее с одним слотом).
- **VRAM-режим (Edge0-подход):** для GigaChat 4 и при включённом MoE-
  чекбоксе всегда добавляется `--cpu-moe` (все веса экспертов остаются в
  RAM/на диске; на GPU едут attention и плотные слои). После каждого ответа
  страницы модели выгружаются, чтобы эксперты не накапливались в RAM.
  С CUDA-сборкой llama.cpp это даёт `-ngl 99 --cpu-moe`: attention в VRAM,
  эксперты в RAM/SSD. Текущий `llama_bin` — CPU-сборка, поэтому реально
  работает CPU-путь, без VRAM.
- Если сборка llama.cpp не знает `gigachat4`, движок пишет понятную
  подсказку про PR #32767 вместо сухого `unknown model architecture`.

### VRAM/SSD-политика
- `LOCAL_FORGE_MOE_TRIM=auto|always|never` (default `auto`).
  `auto` сбрасывает страницы только при RAM ≥90% или свободно <1.5 ГБ,
  не чаще раза в минуту; `never` — никогда. Так SSD не перечитывает
  экспертов после каждого ответа и меньше греется.
- Новый `llama-server` (PR #32767 + патч) получил `POST /evict-experts`:
  выгружает только host-тензоры `*_exps` через `OfferVirtualMemory`
  (Windows) или `madvise(MADV_DONTNEED)` (Linux/macOS). KV-кэш, attention
  и эмбеддинги остаются в памяти. Патч и инструкция — в
  `Learning on CPU/tools/llama-gigachat4/`.
- GigaChat 4 всегда грузится с `--no-warmup`, чтобы старт не читал
  веса всех экспертов с диска.
- Размер кэша экспертов: `LOCAL_FORGE_MOE_CACHE_MB` (default ~25% RAM).

### Ограничения
- Поддержка в llama.cpp пока **draft PR**, не в stable/master. Официальные
  сборки (и Linux CI, который скачивает официальный ubuntu-x64) GigaChat 4
  **не загрузят** — нужна сборка из PR.
- 37B FP8 ~40 ГБ, 708B — сотни ГБ; на 16 ГБ RAM / 8 ГБ VRAM не запустить.
  Практический путь — GGUF Q4 37B (~23 ГБ) на машине с большим RAM/GPU.
- Сборка llama.cpp сделана MinGW (GNU 16.2.0) с `_WIN32_WINNT=0x0A00`;
  CUDA в неё не включена, только CPU.
- MTP/DFlash2 speculative decoding не включались; только обычный инференс.

### Проверка
- `llama-server --version` → `1.0.0-dev (build 1501, commit b7d68b6e)`.
- В бинаре найдена строка `gigachat4`.
- Новая сборка проверена на существующем dense GGUF
  (`Forge-1-E2B-Q4_K_M`): health 200, генерация работает.
- Сама GigaChat 4 не скачивалась (23 ГБ для 37B Q4 и требования к RAM);
  загрузка архитектуры не проверялась вживую.

---

## 8. Эксперимент CPU+GPU при обучении (`--cpuandgpu`)

### Что это
Флаг `--cpuandgpu` (и чекбокс «CPU+GPU: часть слоёв на GPU, часть на CPU»
в блоке «Точность, память и железо») раскладывает модель через
`accelerate.device_map`: часть слоёв остаётся на CPU, часть едет в GPU.
Батч идёт по слоям последовательно; это **не** два одновременных форварда,
а конвейер с передачей активаций между устройствами.

### Как выбирается раскладка
- GPU-бюджет: ~85% свободной VRAM на момент загрузки;
- CPU-бюджет: ~80% доступной RAM;
- `device_map="auto"` + `max_memory`, `USE_HUB_KERNELS=NO`
  (на Windows нет triton, а hub-ядра liger не нужны для device_map).

### Ограничения
- Только LoRA. При `tune_mode != "lora"`, `torch.compile`, включённом
  MoE-стриминге или `device=cpu` режим автоматически выключается.
- Нужна CUDA-сборка PyTorch. 4-bit/quant4 с split не используется.
- Медленнее чистой GPU, быстрее CPU — полезен, когда модель не влезает
  в VRAM.
- Resume/checkpoint с mixed-device весами — экспериментально.

### Замер (случайная Qwen3 1.64B, LoRA, 1 шаг, bf16)
| Режим | Время шага |
|---|---|
| CPU-only | 1.56–1.78 с |
| GPU-only | 0.12–0.19 с |
| Ручной split 50/50 | 0.99 с |
| accelerate split, GPU-бюджет 2 ГиБ | 0.50 с |

Вывод: split даёт ~1.5–3x к CPU, но в 3–8 раз медленнее чистой GPU.
Поэтому флаг имеет смысл только при нехватке VRAM.

### Файлы
- `python/config.py` — `cpuandgpu`.
- `python/main.py` — `--cpuandgpu`.
- `python/model_loader.py` — ветка `device_map` + `max_memory`.
- `python/trainer.py` — проверки совместимости, `_place_model` для split.
- `src/main.rs`, `src/gui.rs` — флаг и чекбокс.

---

## 9. Hub-ядра transformers и stop во время загрузки

- В `main.py`, `trainer.py`, `chat_engine.py` и `model_loader.py` до
  импорта transformers выставляется `USE_HUB_KERNELS=NO`.
  Иначе transformers 5.x на CUDA подтягивает `kernels-community/activation`
  и liger-ядра, спамит
  `WARNING:kernels._internals._versions:You are using version 1 ...`
  и может надолго залипнуть на инициализации — выглядит как «обучение не
  начинается».
- `_start_listener()` теперь вызывается в начале `train()`, до загрузки
  модели. `stop`/`pause`, отправленные во время долгого load, больше не
  игнорируются: после загрузки тренер видит `stop_requested` и выходит
  без обучения.

---

## 10. GPU-обучение на 8 ГБ: QLoRA 4-bit

Для Gemma 4 E2B (10.2 ГБ bf16) на RTX 5050 Laptop 8 ГБ проверен путь
`--device cuda --quant4 auto`:

- `bitsandbytes 0.50.2` (Windows wheel) + CUDA-сборка PyTorch 2.11/cu128;
- загрузка NF4: ~16 с, **6.74 ГБ VRAM** (включая буферы), RAM процесса
  ~1.6 ГБ;
- AMP для QLoRA отключён (bnb считает в bf16), GradScaler не нужен;
- 3 шага обучения прошли, loss печатается, LoRA-адаптер сохраняется.

Это и есть практический GPU-аналог «mmap» для нехватки VRAM: веса лежат
в 4-bit в VRAM, а не целиком в bf16. `--cpuandgpu` для такой модели хуже —
он грузит все веса через `from_pretrained` и раскладывает слои.

Ограничения: 8 ГБ впритык; при OOM уменьши `--max_length` (например 512),
`--batch_size 1`, включи gradient checkpointing (по умолчанию включён).

---

## 11. OpenCode bridge (MVP)

Добавлен `python/opencode_proxy.py` — локальный OpenAI-совместимый прокси
между OpenCode и Local Forge:

- OpenCode подключается к `http://127.0.0.1:8765/v1`;
- `/v1/models` отдаёт `current-activated` сразу, без запуска модели;
- на первом `/v1/chat/completions` прокси открывает `local-forge.exe`,
  ждёт загрузку модели и пересылает запрос в Local Forge API (`:8000`);
- стриминг SSE сохраняется;
- при запуске без GUI правит `settings.json` (`chat_api=true`), чтобы API
  включился после загрузки;
- ключ фиксированный `1`, пороги и путь к exe настраиваются аргументами.

Файлы: `python/OPENCODE_PROXY.md`,
`python/opencode_local_forge.example.jsonc`,
`python/start_opencode_proxy.bat`.

---

## 12. Qwen4 (Qwen4-35B-A3B)

Добавлена поддержка архитектуры Qwen4.

**GGUF:**

- `chat_engine` определяет `qwen4` в имени файла и включает:
  `--jinja`, `--reasoning-format deepseek`, `-np 1`, `--no-warmup`,
  `--cpu-moe`.
- Ищет отдельную PLE/engram-таблицу рядом с моделью и в
  `engram/ple/ngram`, передаёт её в `--ple` (сначала Q8_0, иначе BF16).
- Текущий `llama_bin/llama-server.exe` знает `qwen4exp` и умеет `--ple`.
- HF-модель разбита на два GGUF-шарда; Local Forge выбирает первый.

**Transformers:**

- `transformers` поднят до `5.26.0`, добавлены `tiktoken` и `xgrammar`.
- `model_loader` для Qwen4 берёт вложенный `text_config` и грузит
  `Qwen4MoeForCausalLM` через `AutoModelForCausalLM`.
- Ограничение: PLE/ngram-таблица Qwen4-35B-A3B ~90 ГБ и шардирована;
  mmap-лоадер её не объединяет. Для 35B практический путь — GGUF;
  transformers подходит для текстовых/малых Qwen4.

---

## 13. Вкладка «Инструкции»

Добавлена отдельная вкладка `Инструкции` (`Tab::Docs`) с встроенными
пошаговыми материалами. Тексты лежат в `python/docs/*.ru.md` и `*.en.md`,
встраиваются в exe через `include_str!` (`src/docs.rs`).

Первая инструкция — «Что делать, если на ноутбуке не работает NVIDIA GPU?».
В карточке есть кнопка **«Проверить GPU и драйвер»**:

- `python/nvidia_check.py` находит NVIDIA GPU через WMI/PowerShell и
  `nvidia-smi`;
- показывает установленную версию драйвера;
- запрашивает последнюю версию для PCI Device ID в сервисе NVIDIA GFE;
- показывает, актуален ли драйвер, и кнопку открытия официальной страницы.

Проверка выполняется в фоне и не блокирует GUI.

---

## 14. Подпись exe (локально)

`sign_exe.ps1` создаёт самоподписанный code-signing сертификат
`CN=Local Forge Dev` в `Cert:\CurrentUser\My`, импортирует публичную часть
в `CurrentUser\Root` и `TrustedPublisher` и подписывает:
`Learning on CPU\local-forge.exe`, `target\release\local-forge.exe`,
`llama_bin\llama-server.exe`.

```powershell
powershell -ExecutionPolicy Bypass -File .\sign_exe.ps1 -Create -Trust
Get-AuthenticodeSignature "Learning on CPU\local-forge.exe"
```

Ограничения:
- сертификат самоподписанный: другие машины/пользователи его не доверяют;
- для публичного релиза нужен Authenticode-сертификат от CA;
- после каждой пересборки exe подпись исчезает — подписывать заново;
- подпись **не меняет** requestedExecutionLevel; манифест остаётся
  `asInvoker`.

---

## Проверка

- `cargo test --all-targets` — 18 passed (на момент записи).
- `python -m py_compile model_loader.py chat_engine.py` — OK.
- Потоковый режим проверен на собранной мини-MoE (Qwen3-MoE, 8 экспертов,
  2 слоя) в обоих форматах чекпоинта — упакованном 3D и по-экспертном:
  логиты совпадают с обычной загрузкой (maxdiff ≤ 6e-8), кэш заполняется
  и ограничен.
- Обучение: loss и градиенты LoRA с потоковыми экспертами совпадают с
  обычной загрузкой (dloss = 0, grad maxdiff = 0), в том числе при
  gradient checkpointing.
- На реальной большой MoE-модели скорость и RSS ещё не измерялись.

---

## 15. Dory 2.0 (looped-модель NVIDIA)

### Что это
NVIDIA-Nemotron-Labs-Dory2.0-4B — гибрид GDP + attention, у которого
общий блок из 24 слоёв повторяется 1–4 раза (`n_recurrent_loops`).
Attention-KV-кэш есть только у слоёв `*` (6 из 52 в этой модели);
в режиме `last_loop` циклы делят один кэш (память как при одном цикле).

### Как добавлено
- **llama.cpp:** ветка `shan18/llama.cpp`, `nemotron-academia`, commit
  `c7a2009584dce855eb7dece379010e89f1ceb521`. Собрана Windows CPU-сборка
  (MinGW/Ninja) → `llama_bin-dory2/` с MinGW runtime DLL.
- **Выбор сборки:** `chat_engine.find_llama_server_for(arch)` читает
  `general.architecture` из GGUF; `dory2`/`qwen4exp` → `llama_bin-dory2`,
  `gigachat4` и остальные → `llama_bin`. Есть проверка, что бинарник знает
  архитектуру (строка в файле), иначе понятная ошибка.
- **Циклы:** `GgufBackend` принимает `dory_loops` и `dory_kv_mode`,
  передаёт `--override-kv "dory2.num_loops=int:N,dory2.recurrent_kv_cache_mode=str:…"`.
- **GUI:** в «Параметрах запуска» Dory-модели показываются «Циклов»
  (из модели/1..max_loops) и «KV-кэш циклов»; настройки сохраняются в
  `settings.json` (`chat_dory_loops`, `chat_dory_kv_mode`).
- **Память:** оценка учитывает число циклов и `last_loop` (KV только
  attention-слои по `layer_pattern`).
- **Проверка:** Dory2.0-4B-Q4_K-small загружена, сервер ответил
  `{"status":"ok"}`, чат вернул ответ; loops=2/3 и per_loop/last_loop
  передаются в альфа-сервер, в статусе «Dory2 loops=N (mode)».

### Ограничения
- Сборка CPU (как и прежняя); на Windows CUDA-сборка Dory не проверялась.
- Селектор циклов виден только для модели с `architecture=dory2`.
- Потолок циклов берётся из `dory2.loop_conditioning.max_loops` (4 у 4B).
