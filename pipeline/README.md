# Pipeline — Справочное руководство разработчика

> Система транскрипции речи и диаризации спикеров на основе Whisper large-v3 + pyannote/SpeechBrain + ECAPA-TDNN

---

## Содержание

1. [Быстрый старт (Quick Start)](#быстрый-старт)
2. [Структура проекта](#структура-проекта)
3. [Требования к системе](#требования-к-системе)
4. [Установка](#установка)
5. [Настройка .env](#настройка-env)
6. [Куда сохраняются результаты](#куда-сохраняются-результаты)
7. [Локальный запуск (test_local.py)](#локальный-запуск-test_localpy)
   - [Базовый запуск](#базовый-запуск)
   - [Все флаги](#все-флаги)
   - [Сценарии использования](#сценарии-использования)
8. [FastAPI сервер (main.py)](#fastapi-сервер-mainpy)
   - [Запуск сервера](#запуск-сервера)
   - [Эндпоинты](#эндпоинты)
   - [Параметры запроса](#параметры-запроса)
   - [Формат ответа](#формат-ответа)
9. [Voice Bank — база голосов](#voice-bank--база-голосов)
10. [Поддерживаемые форматы аудио](#поддерживаемые-форматы-аудио)
11. [Известные проблемы и решения](#известные-проблемы-и-решения)
12. [Порядок шагов внутри pipeline](#порядок-шагов-внутри-pipeline)
13. [Модули core/ — описание каждого](#модули-core--описание-каждого)
14. [Переменные окружения (полный список)](#переменные-окружения-полный-список)

---

## Быстрый старт

Минимальные шаги для запуска транскрипции с нуля:

```bash
# 1. Установить зависимости
cd pipeline
pip install -r requirements.txt

# 2. Настроить токен HuggingFace
cp .env.example .env
# Открыть .env и вставить: HF_TOKEN=hf_ваш_токен_здесь

# 3. Запустить транскрипцию
python test_local.py my_audio.mp3

# 4. Результаты появятся в:
#    pipeline/work/outputs/<run_id>/speaker_transcript.txt
```

> **Нет HuggingFace токена?** Используйте бэкенд SpeechBrain — он не требует авторизации:
> ```bash
> python test_local.py my_audio.mp3 --backend speechbrain
> ```

> **Проблемы с CUDA?** Принудительно переключить на CPU:
> ```bash
> # Windows:
> set CUDA_VISIBLE_DEVICES=-1
> python test_local.py my_audio.mp3
>
> # Linux / macOS:
> export CUDA_VISIBLE_DEVICES=-1
> python test_local.py my_audio.mp3
> ```

---

## Структура проекта

```
pipeline/
├── .env                    ← создать из .env.example, добавить HF_TOKEN
├── .env.example            ← шаблон переменных окружения
├── requirements.txt        ← зависимости Python
├── main.py                 ← FastAPI HTTP-сервер
├── test_local.py           ← CLI-скрипт для локального запуска
├── tulpar8.py              ← оригинальный Tulpar v5 (только справочник, не вызывать напрямую)
├── work/                   ← создаётся автоматически при первом запуске
│   ├── tmp/                ← временные WAV-чанки (можно очищать вручную)
│   ├── speaker_bank/       ← база голосов (embeddings ECAPA-TDNN)
│   └── outputs/            ← результаты обработки по run_id
└── core/
    ├── __init__.py         ← инициализация пакета
    ├── config.py           ← конфигурация из .env, пути к папкам
    ├── audio.py            ← конвертация аудио через ffmpeg
    ├── transcribe.py       ← ASR через Whisper large-v3
    ├── diarize.py          ← диаризация (pyannote / SpeechBrain)
    ├── speakers.py         ← идентификация спикеров, ECAPA-TDNN embeddings
    ├── outputs.py          ← сохранение результатов (TXT, TSV, JSON, ZIP)
    ├── kazakh.py           ← постобработка казахских текстов, нормализация
    └── pipeline.py         ← основной оркестратор: объединяет все шаги
```

> **Примечание:** `tulpar8.py` — референсный файл оригинальной реализации Tulpar v5 с пословным выравниванием (word alignment). Он не вызывается напрямую — его логика интегрирована в `pipeline.py` при передаче флага `--tulpar word_alignment`.

---

## Требования к системе

### Python

| Версия | Статус |
|--------|--------|
| 3.10   | ✅ Поддерживается |
| 3.11   | ✅ Поддерживается (рекомендуется) |
| 3.12   | ✅ Поддерживается |
| 3.13   | ✅ Поддерживается |
| < 3.10 | ❌ Не поддерживается |

### ffmpeg

ffmpeg должен быть доступен в системном PATH. Проверить:

```bash
ffmpeg -version
```

**Установка:**

```bash
# Windows (через winget):
winget install Gyan.FFmpeg

# macOS (через Homebrew):
brew install ffmpeg

# Ubuntu / Debian:
sudo apt install ffmpeg

# Fedora / RHEL:
sudo dnf install ffmpeg
```

> После установки на Windows откройте новый терминал, чтобы PATH обновился.

### CUDA (GPU ускорение)

| Версия CUDA | Совместимость с ctranslate2 |
|-------------|----------------------------|
| 11.x        | ✅ Совместима |
| 12.x        | ✅ **Рекомендуется** |
| 13.x        | ❌ **Несовместима** — используйте CPU |

Если установлена CUDA 13.x, принудительно переключите на CPU:

```bash
set CUDA_VISIBLE_DEVICES=-1   # Windows
export CUDA_VISIBLE_DEVICES=-1  # Linux / macOS
```

Для проверки доступности CUDA:

```python
import torch
print(torch.cuda.is_available())
print(torch.version.cuda)
```

### Node.js (только для фронтенда)

Если используется веб-интерфейс — требуется **Node.js 22 LTS**.

> **Внимание:** Node.js v25 несовместим с пакетом `better-sqlite3` — нативные модули не соберутся. Используйте строго **Node.js 22 LTS**.

Скачать: https://nodejs.org/en/download (выбрать «22 LTS»)

### HuggingFace токен

Требуется для диаризации через **pyannote.audio**. Без токена доступен только бэкенд SpeechBrain.

1. Зарегистрируйтесь на https://huggingface.co
2. Перейдите в https://huggingface.co/settings/tokens
3. Создайте токен с доступом `read`
4. Примите условия использования модели:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
5. Вставьте токен в `.env` (см. раздел [Настройка .env](#настройка-env))

---

## Установка

### Шаг 1: Перейти в папку pipeline

```bash
cd pipeline
```

### Шаг 2: (Опционально) Создать виртуальное окружение

```bash
# Создать
python -m venv venv

# Активировать — Windows:
venv\Scripts\activate

# Активировать — Linux / macOS:
source venv/bin/activate
```

### Шаг 3: Установить зависимости

```bash
pip install -r requirements.txt
```

Зависимости включают:
- `faster-whisper` — быстрая реализация Whisper через ctranslate2
- `pyannote.audio` — диаризация спикеров
- `speechbrain` — альтернативный бэкенд диаризации + ECAPA-TDNN эмбеддинги
- `fastapi` + `uvicorn` — HTTP-сервер
- `soundfile` — чтение/запись WAV (не требует torchaudio)
- `python-dotenv` — загрузка `.env`

> **Windows + SpeechBrain:** если возникает ошибка `WinError 1314` (symlink), включите **Developer Mode** в настройках Windows (`Settings → Update & Security → For developers → Developer Mode`).

---

## Настройка .env

### Создать .env из шаблона

```bash
# Windows:
copy .env.example .env

# Linux / macOS:
cp .env.example .env
```

### Содержимое .env

```dotenv
# Обязательно — токен HuggingFace для pyannote
HF_TOKEN=hf_ваш_токен_здесь

# Опционально — рабочая папка (по умолчанию: pipeline/work/)
# PIPELINE_WORK_DIR=C:/Users/Assan/my_project/work

# Опционально — принудительно CPU (при несовместимой CUDA)
# CUDA_VISIBLE_DEVICES=-1

# Опционально — папка кеша моделей HuggingFace
# HF_HOME=C:/Users/Assan/.cache/huggingface
```

### Как получить HF_TOKEN

1. Откройте https://huggingface.co/settings/tokens
2. Нажмите **New token**
3. Тип: **Read**
4. Скопируйте токен — он начинается с `hf_`
5. Вставьте в `.env`: `HF_TOKEN=hf_...`

> **Безопасность:** токен никогда не хардкодится в коде. Он всегда читается из `.env` через `python-dotenv`. Не коммитьте `.env` в git — он добавлен в `.gitignore`.

---

## Куда сохраняются результаты

Все результаты хранятся в папке `pipeline/work/`, которая создаётся автоматически при первом запуске.

### Полная структура work/

```
work/
├── tmp/                            ← временные WAV-чанки (безопасно удалять)
│
├── speaker_bank/                   ← база голосов
│   ├── speaker_bank.json           ← эмбеддинги ECAPA-TDNN по спикерам
│   ├── speaker_bank.zip            ← архив базы голосов
│   └── pretrained_ecapa/           ← скачанная модель ECAPA-TDNN (кешируется)
│
└── outputs/
    ├── <run_id>/                   ← папка одного запуска
    │   ├── speaker_transcript.txt          ← финальный транскрипт с именами
    │   ├── speaker_transcript.tsv          ← транскрипт в табличном виде
    │   ├── diarization_segments.tsv        ← сырые сегменты диаризации
    │   ├── metrics.json                    ← метрики обработки (время, кол-во сегм.)
    │   │
    │   ├── split_speakers_by_name/         ← аудио нарезано по спикерам
    │   │   ├── Асан/
    │   │   │   ├── 0001_00-05_00-12.wav    ← отрезок: номер_начало_конец
    │   │   │   ├── 0002_00-18_00-24.wav
    │   │   │   └── ...
    │   │   ├── Бот/
    │   │   │   └── ...
    │   │   └── merged_by_speaker/          ← все реплики спикера склеены в один файл
    │   │       ├── Асан.wav
    │   │       └── Бот.wav
    │   │
    │   └── stage_01_raw_asr/               ← промежуточные результаты ASR
    │       ├── raw_full_transcript_no_speakers.txt   ← сырой Whisper без спикеров
    │       ├── raw_whisper_segments.tsv              ← сегменты Whisper с таймштампами
    │       └── raw_asr.json                          ← полный JSON с метаданными ASR
    │
    └── <run_id>.zip                ← финальный ZIP со всем содержимым папки
```

### Формат run_id

```
<имя_файла_без_расширения>_<unix_timestamp>
```

Примеры:
```
interview_1749380000
recording_1749381500
kaz_meeting_1749400000
```

### Формат имён WAV-чанков

```
<номер>_<начало>_<конец>.wav
```

Где время задаётся в формате `MM-SS` (минуты-секунды):
```
0001_00-05_00-12.wav   ← реплика с 0:05 до 0:12
0015_03-42_03-58.wav   ← реплика с 3:42 до 3:58
```

### Финальный ZIP

Файл `<run_id>.zip` содержит полную копию папки `<run_id>/` — удобен для передачи результатов. В ответе FastAPI он возвращается в поле `zip_b64` как base64-строка.

---

## Локальный запуск (test_local.py)

`test_local.py` — CLI-интерфейс для запуска pipeline прямо из терминала без HTTP-сервера. Идеален для тестирования, отладки и пакетной обработки.

### Базовый запуск

```bash
python test_local.py my_audio.mp3
```

Это выполнит полный pipeline с настройками по умолчанию:
- Язык: автоопределение
- Диаризация: pyannote
- Спикеры: автоопределение (1–4)
- Удаление слов-паразитов: включено

---

### Все флаги

| Флаг | Значение по умолчанию | Описание |
|------|-----------------------|----------|
| `audio` | — | Путь к аудиофайлу (обязательный аргумент) |
| `--backend` / `-b` | `pyannote` | Движок диаризации: `pyannote` или `speechbrain` |
| `--lang` / `-l` | `auto` | Язык ASR: `auto`, `ru`, `kk`, `en` |
| `--speakers` / `-s` | `0` | Количество спикеров (0 = автоопределение) |
| `--min-speakers` | `1` | Минимум спикеров при автоопределении |
| `--max-speakers` | `4` | Максимум спикеров при автоопределении |
| `--tulpar` | `off` | Режим Tulpar v5: `off` или `word_alignment` |
| `--names` | `""` | Имена спикеров: `"SPEAKER_00=Асан,SPEAKER_01=Бот"` |
| `--reference` / `-r` | — | Эталонные аудиофайлы голосов для voice bank |
| `--no-fillers` | — | Не удалять слова-паразиты (эм, ну, вот, типа...) |
| `--no-bank-update` | — | Не обновлять voice bank после обработки |
| `--threshold` | `0.55` | Порог косинусного сходства для авто-идентификации голоса (0..1) |

#### Подробнее о флагах

**`--backend`**
- `pyannote` — высокое качество диаризации, требует HF_TOKEN. Использует pyannote.audio 3.1 с моделью `pyannote/speaker-diarization-3.1`.
- `speechbrain` — не требует HF_TOKEN, работает без интернет-авторизации. Слегка уступает по качеству на сложных записях.

**`--lang`**
- `auto` — Whisper сам определяет язык по первым 30 секундам аудио.
- `ru` — принудительно русский (ускоряет работу, повышает точность для русских записей).
- `kk` — казахский. Рекомендуется использовать совместно с `--tulpar word_alignment`.
- `en` — английский.

**`--speakers`**
- `0` — автоопределение количества спикеров в диапазоне `--min-speakers` .. `--max-speakers`.
- Любое целое > 0 — фиксировать ровно это число спикеров.

**`--tulpar`**
- `off` — стандартное сегментное ASR (каждый сегмент диаризации транскрибируется отдельно).
- `word_alignment` — включает Tulpar v5: пословное выравнивание временных меток. Повышает точность казахского языка.

**`--names`**
- Строка в формате `SPEAKER_XX=Имя`, разделённая запятыми.
- Имена присваиваются после диаризации вместо безликих `SPEAKER_00`, `SPEAKER_01`.
- Эти же имена записываются в voice bank, если включён `--bank-update`.

**`--reference` / `-r`**
- Передать один или несколько WAV-файлов с чистым голосом конкретного спикера.
- Эти файлы анализируются, из них извлекается ECAPA-TDNN эмбеддинг и записывается в voice bank.
- В сочетании с `--names` — обучает базу с нуля.

**`--threshold`**
- Порог косинусного сходства для идентификации голоса из voice bank.
- `0.55` — значение по умолчанию, достаточно либеральное.
- Повысить до `0.65`–`0.75` если происходит неверная идентификация (ложные совпадения).
- Понизить до `0.40`–`0.50` если спикеры не узнаются (пропуски).

---

### Сценарии использования

#### Простая транскрипция

```bash
python test_local.py recording.mp3
```

#### Указать язык явно

```bash
# Русский
python test_local.py recording.mp3 --lang ru

# Казахский
python test_local.py recording.mp3 --lang kk

# Английский
python test_local.py recording.mp3 --lang en
```

#### Известное количество спикеров

```bash
python test_local.py interview.wav --speakers 2
```

Фиксирует ровно 2 спикера — диаризация не будет угадывать их количество. Рекомендуется, когда вы точно знаете, сколько людей в записи.

#### Диаризация без HF токена (SpeechBrain)

```bash
python test_local.py recording.mp3 --backend speechbrain
```

Не требует авторизации HuggingFace. Полезно при отсутствии токена или в закрытых сетях.

#### С Tulpar (казахский word alignment)

```bash
python test_local.py kaz_audio.mp3 --tulpar word_alignment --lang kk
```

Активирует пословное выравнивание Tulpar v5, повышающее точность временных меток для казахских текстов.

#### Присвоить имена спикерам

```bash
python test_local.py meeting.mp3 --names "SPEAKER_00=Асан,SPEAKER_01=Бот,SPEAKER_02=Алия"
```

Спикеры в транскрипте будут подписаны именами вместо `SPEAKER_00`, `SPEAKER_01` и т.д.

#### Добавить эталонные голоса в базу

```bash
python test_local.py meeting.mp3 -r asan.wav bot.wav aliya.wav
```

`asan.wav`, `bot.wav`, `aliya.wav` — чистые записи голосов соответствующих людей. После этого запуска их эмбеддинги сохранятся в voice bank. В следующих запусках спикеры будут распознаваться автоматически.

#### Первый запуск — обучить базу голосов

```bash
python test_local.py record1.mp3 \
  -r asan.wav bot.wav \
  --names "SPEAKER_00=Асан,SPEAKER_01=Бот"
```

Этот запуск:
1. Транскрибирует `record1.mp3`
2. Обучает voice bank по `asan.wav` и `bot.wav`
3. Присваивает имена через `--names`
4. Связывает имена с эмбеддингами в `speaker_bank.json`

#### Следующие запуски — авто-идентификация

```bash
python test_local.py record2.mp3
# Имена Асан и Бот будут присвоены автоматически по голосу
```

После первого обучения pipeline при каждом запуске сравнивает голоса из нового файла с сохранёнными эмбеддингами и автоматически проставляет имена.

#### Всё вместе — максимальный запуск

```bash
python test_local.py interview.mp3 \
  --backend pyannote \
  --lang kk \
  --speakers 2 \
  --tulpar word_alignment \
  --names "SPEAKER_00=Асан,SPEAKER_01=Бот" \
  -r asan_ref.wav bot_ref.wav \
  --threshold 0.60
```

#### Принудительно CPU (несовместимая CUDA)

```bash
# Windows:
set CUDA_VISIBLE_DEVICES=-1
python test_local.py recording.mp3

# Linux / macOS:
export CUDA_VISIBLE_DEVICES=-1
python test_local.py recording.mp3
```

#### Не сохранять в voice bank

```bash
python test_local.py recording.mp3 --no-bank-update
```

Полезно при обработке разовых записей, когда не нужно загрязнять базу голосов.

#### Оставить слова-паразиты

```bash
python test_local.py recording.mp3 --no-fillers
```

По умолчанию pipeline удаляет «эм», «ну», «вот», «типа», «как бы» и т.д. Этот флаг отключает фильтрацию — удобно для детального лингвистического анализа.

#### Изменить диапазон автоопределения спикеров

```bash
python test_local.py panel_discussion.mp3 --min-speakers 3 --max-speakers 8
```

Задаёт подсказку для алгоритма диаризации при автоопределении.

---

## FastAPI сервер (main.py)

`main.py` — HTTP API-сервер на базе FastAPI. Используется Node.js фронтендом или любым другим клиентом.

### Запуск сервера

**Через uvicorn (рекомендуется):**

```bash
uvicorn main:app --host 127.0.0.1 --port 8765
```

**Напрямую:**

```bash
python main.py
```

**С автоперезагрузкой при разработке:**

```bash
uvicorn main:app --host 127.0.0.1 --port 8765 --reload
```

**Открыть на всех интерфейсах (для доступа по сети):**

```bash
uvicorn main:app --host 0.0.0.0 --port 8765
```

После запуска документация API доступна по адресу: http://127.0.0.1:8765/docs

---

### Эндпоинты

#### GET /health — проверка живости

Возвращает статус сервера, версию и конфигурацию окружения.

```bash
curl http://127.0.0.1:8765/health
```

Ответ:

```json
{
  "status": "ok",
  "version": "2.0.0",
  "cuda": false,
  "work_dir": "C:/Users/Assan/pipeline/work",
  "hf_token": true
}
```

| Поле | Описание |
|------|----------|
| `status` | Всегда `"ok"` если сервер запущен |
| `version` | Версия pipeline |
| `cuda` | `true` если CUDA доступна и используется |
| `work_dir` | Абсолютный путь к рабочей папке |
| `hf_token` | `true` если HF_TOKEN задан в окружении |

---

#### POST /process — JSON + base64 аудио

Основной эндпоинт для обработки аудио. Принимает файл в виде base64-строки в JSON-теле. Используется Node.js прокси-сервером.

```bash
curl -X POST http://127.0.0.1:8765/process \
  -H "Content-Type: application/json" \
  -d '{
    "audio_b64": "<base64 строка>",
    "filename": "recording.wav",
    "diar_backend": "pyannote",
    "language": "auto",
    "num_speakers": 0,
    "tulpar_mode": "off",
    "speaker_names_text": "SPEAKER_00=Асан\nSPEAKER_01=Бот"
  }'
```

Кодирование файла в base64 (Python):

```python
import base64
with open("recording.mp3", "rb") as f:
    audio_b64 = base64.b64encode(f.read()).decode()
```

---

#### POST /process-form — multipart/form-data

Удобный эндпоинт для прямой загрузки файла без base64-кодирования. Работает из браузера, curl, Postman.

```bash
curl -X POST http://127.0.0.1:8765/process-form \
  -F "file=@recording.mp3" \
  -F "diar_backend=pyannote" \
  -F "language=auto" \
  -F "num_speakers=2"
```

С именами спикеров:

```bash
curl -X POST http://127.0.0.1:8765/process-form \
  -F "file=@meeting.mp3" \
  -F "diar_backend=pyannote" \
  -F "language=ru" \
  -F "num_speakers=3" \
  -F 'speaker_names_text=SPEAKER_00=Асан
SPEAKER_01=Бот
SPEAKER_02=Алия'
```

---

### Параметры запроса

Применяются к обоим эндпоинтам (`/process` и `/process-form`):

| Параметр | Тип | По умолчанию | Описание |
|----------|-----|--------------|----------|
| `hf_token` | string | из .env | Переопределить HuggingFace токен для этого запроса |
| `diar_backend` | string | `"pyannote"` | Движок диаризации: `pyannote` или `speechbrain` |
| `num_speakers` | int | `0` | Количество спикеров (0 = автоопределение) |
| `min_speakers` | int | `1` | Минимум спикеров при автоопределении |
| `max_speakers` | int | `4` | Максимум спикеров при автоопределении |
| `language` | string | `"auto"` | Язык ASR: `auto`, `ru`, `kk`, `en` |
| `clean_fillers` | bool | `true` | Удалять слова-паразиты из транскрипта |
| `tulpar_mode` | string | `"off"` | Режим Tulpar: `off` или `word_alignment` |
| `speaker_names_text` | string | `""` | Имена спикеров, разделённые `\n`: `SPEAKER_00=Асан\nSPEAKER_01=Бот` |
| `use_reference_identification` | bool | `true` | Использовать voice bank для идентификации |
| `update_speaker_bank` | bool | `true` | Обновлять voice bank после обработки |
| `speaker_match_threshold` | float | `0.55` | Порог косинусного сходства для авто-идентификации (0..1) |
| `min_segment_duration` | float | `0.70` | Минимальная длительность сегмента (секунды) — короче игнорируются |
| `merge_same_speaker_gap` | float | `1.0` | Объединять соседние реплики одного спикера с паузой до N секунд |

---

### Формат ответа

```json
{
  "status": "ok",
  "run_id": "interview_1749380000",
  "rows": [
    {
      "start": 1.2,
      "end": 5.8,
      "speaker": "SPEAKER_00",
      "speaker_name": "Асан",
      "text": "Привет, как дела?"
    },
    {
      "start": 6.1,
      "end": 10.4,
      "speaker": "SPEAKER_01",
      "speaker_name": "Бот",
      "text": "Всё отлично, спасибо!"
    }
  ],
  "transcript_text": "[00:01.200 - 00:05.800] Асан:\nПривет, как дела?\n\n[00:06.100 - 00:10.400] Бот:\nВсё отлично, спасибо!\n\n...",
  "zip_b64": "<base64-строка финального ZIP-архива>",
  "speaker_display_map": {
    "SPEAKER_00": "Асан",
    "SPEAKER_01": "Бот"
  },
  "metrics": [
    {"stage": "conversion", "duration_sec": 0.8},
    {"stage": "asr_stage1", "duration_sec": 12.3},
    {"stage": "diarization", "duration_sec": 4.1},
    {"stage": "asr_stage2", "duration_sec": 9.7}
  ],
  "diar_segments_count": 42,
  "language": "ru"
}
```

| Поле | Тип | Описание |
|------|-----|----------|
| `status` | string | `"ok"` при успехе, `"error"` при ошибке |
| `run_id` | string | Идентификатор запуска (используется для имён файлов) |
| `rows` | array | Массив транскрибированных сегментов |
| `rows[].start` | float | Начало сегмента (секунды) |
| `rows[].end` | float | Конец сегмента (секунды) |
| `rows[].speaker` | string | Системный ID спикера (`SPEAKER_00`, ...) |
| `rows[].speaker_name` | string | Имя спикера (из `--names` или voice bank) |
| `rows[].text` | string | Транскрибированный текст сегмента |
| `transcript_text` | string | Полный форматированный транскрипт (для отображения) |
| `zip_b64` | string | base64 финального ZIP-архива с результатами |
| `speaker_display_map` | object | Маппинг `SPEAKER_XX` → отображаемое имя |
| `metrics` | array | Метрики времени выполнения по стадиям |
| `diar_segments_count` | int | Количество сегментов диаризации |
| `language` | string | Определённый или указанный язык аудио |

---

## Voice Bank — база голосов

Voice bank — это постоянная база данных голосовых эмбеддингов, позволяющая автоматически идентифицировать спикеров в новых записях без ручного указания имён.

### Как это работает

1. **Извлечение эмбеддинга:** Модель **ECAPA-TDNN** (SpeechBrain) анализирует аудиофрагменты голоса и создаёт векторное представление (эмбеддинг) размерностью 192.

2. **Хранение:** Эмбеддинги хранятся в `pipeline/work/speaker_bank/speaker_bank.json`. Каждый спикер — усреднённый вектор по всем его обработанным репликам.

3. **Идентификация:** При каждом новом запуске pipeline сравнивает голос из текущей записи с сохранёнными эмбеддингами по **косинусному сходству**. Если сходство превышает порог `threshold` (по умолчанию 0.55) — спикер автоматически получает сохранённое имя.

4. **Обновление:** После каждого запуска с `update_speaker_bank=True` эмбеддинг обновляется скользящим средним, что улучшает точность со временем.

### Структура speaker_bank.json

```json
{
  "Асан": {
    "embedding": [0.123, -0.456, 0.789, ...],
    "count": 15,
    "updated_at": "2025-06-08T12:00:00"
  },
  "Бот": {
    "embedding": [-0.234, 0.567, -0.012, ...],
    "count": 8,
    "updated_at": "2025-06-08T11:30:00"
  }
}
```

### Добавить голоса через CLI

```bash
python test_local.py audio.mp3 -r asan.wav bot.wav
```

Передать чистые записи голоса каждого спикера в флаге `-r`. Вместе с `--names` обучает базу с нуля.

### Сбросить базу голосов

```bash
# Windows:
del pipeline\work\speaker_bank\speaker_bank.json

# Linux / macOS:
rm pipeline/work/speaker_bank/speaker_bank.json
```

При следующем запуске база создастся заново.

### Перенести базу на другой компьютер

```bash
# Скопировать файл:
pipeline/work/speaker_bank/speaker_bank.json

# На новом компьютере положить его в то же место:
pipeline/work/speaker_bank/speaker_bank.json
```

База голосов полностью портабельна — не привязана к машине, ОС или моделям.

### Настройка порога идентификации

| Симптом | Рекомендация |
|---------|--------------|
| Спикеры путаются (ложная идентификация) | Повысить `--threshold` до `0.65`–`0.75` |
| Спикеры не узнаются (всегда `SPEAKER_XX`) | Понизить `--threshold` до `0.40`–`0.50` |
| Один спикер разбивается на двух | Понизить `--threshold` |
| Два спикера сливаются в одного | Повысить `--threshold` |

---

## Поддерживаемые форматы аудио

Pipeline принимает **любой формат, поддерживаемый ffmpeg**. Внутри все форматы автоматически конвертируются в 16 kHz моно WAV перед обработкой.

| Категория | Форматы |
|-----------|---------|
| Аудио | `mp3`, `wav`, `m4a`, `ogg`, `flac`, `aac`, `wma`, `opus`, `aiff` |
| Видео (извлечение аудиодорожки) | `mp4`, `mkv`, `webm`, `avi`, `mov`, `wmv` |
| Другое | Любой контейнер, распознаваемый ffmpeg |

Рекомендуемые форматы для наилучшего качества:
- **WAV 16 kHz** или выше — без потерь, без конвертации
- **FLAC** — без потерь, меньше размер
- **MP3 128 kbps+** — с потерями, но хорошее качество

> **Важно:** для корректной работы ffmpeg должен быть в системном PATH. Если ffmpeg не найден, pipeline выдаст ошибку на стадии конвертации.

---

## Известные проблемы и решения

| Проблема | Причина | Решение |
|----------|---------|---------|
| `cublas64_12.dll not found` или `CUBLAS error` | CUDA 13.x несовместима с ctranslate2 | Установить `set CUDA_VISIBLE_DEVICES=-1` для принудительного использования CPU |
| `fetch failed` при загрузке pyannote | Не задан HF_TOKEN в `.env` | Добавить `HF_TOKEN=hf_...` в файл `.env`, перезапустить сервер |
| `401 Unauthorized` при загрузке pyannote | HF токен невалиден или не приняты условия использования модели | Принять условия модели на https://huggingface.co/pyannote/speaker-diarization-3.1 |
| `AudioDecoder error` или `torchcodec` ошибка | torchaudio 2.12 на Windows имеет несовместимость | Pipeline использует `soundfile` — `torchaudio` не требуется; удалить или обновить `torchaudio` |
| `WinError 1314` (symlink) при SpeechBrain | SpeechBrain создаёт симлинки, Windows требует привилегий | Включить **Developer Mode**: `Параметры → Для разработчиков → Режим разработчика` |
| `better-sqlite3` ошибка при сборке Node | Node.js v25 несовместим с нативными модулями | Использовать **Node.js 22 LTS** (строго) |
| Неверная идентификация спикера | Низкий threshold, похожие голоса | Повысить `--threshold 0.65` или выше |
| Спикер не распознаётся из voice bank | Высокий threshold или мало обучающих данных | Понизить `--threshold 0.45`, добавить больше эталонных файлов через `-r` |
| Модель скачивается каждый раз | Нет кеша или изменился путь `HF_HOME` | Первый запуск всегда скачивает модели; при повторных — кешируются в `HF_HOME` (~/.cache/huggingface) |
| Долгая обработка на CPU | Нет GPU или CUDA отключена | Нормально для CPU: ~5–15 мин/час аудио; для GPU — 2–5 мин/час |
| `No module named 'core'` | Запуск из неправильной директории | Убедиться, что текущая директория — `pipeline/` |
| Пустой транскрипт или тишина | Слишком тихая запись или неверный формат | Проверить, что ffmpeg читает файл: `ffprobe my_audio.mp3` |

---

## Порядок шагов внутри pipeline

Ниже описан полный цикл обработки, выполняемый при каждом вызове через CLI или API. Реализован в `core/pipeline.py`.

```
┌─────────────────────────────────────────────────────────────┐
│                        PIPELINE                             │
│                                                             │
│  1. Инициализация                                           │
│     └─ Загрузить .env, установить HF_TOKEN в окружение     │
│     └─ Создать run_id, создать папки work/                  │
│                                                             │
│  2. Конвертация аудио (core/audio.py)                       │
│     └─ ffmpeg → 16 kHz моно WAV                            │
│     └─ Сохранить во work/tmp/                              │
│                                                             │
│  3. Stage 1: Raw ASR (core/transcribe.py)                   │
│     └─ Whisper large-v3 транскрибирует весь файл целиком   │
│     └─ Определить язык (если auto)                         │
│     └─ Сохранить в stage_01_raw_asr/                       │
│        ├─ raw_full_transcript_no_speakers.txt              │
│        ├─ raw_whisper_segments.tsv                         │
│        └─ raw_asr.json                                     │
│                                                             │
│  4. Загрузка voice bank (core/speakers.py)                  │
│     └─ Читать speaker_bank.json                            │
│                                                             │
│  5. Добавить эталонные голоса (если --reference/-r)         │
│     └─ ECAPA-TDNN → извлечь эмбеддинги из ref-файлов      │
│     └─ Записать в voice bank с именами из --names          │
│                                                             │
│  6. Диаризация (core/diarize.py)                            │
│     └─ pyannote.audio 3.1 ИЛИ SpeechBrain                 │
│     └─ Результат: список сегментов {start, end, speaker}   │
│                                                             │
│  7. Объединение соседних сегментов (core/pipeline.py)       │
│     └─ Сегменты одного спикера с паузой < gap → merge      │
│     └─ Отфильтровать слишком короткие (< min_duration)     │
│                                                             │
│  8. Идентификация спикеров (core/speakers.py)               │
│     └─ Для каждого сегмента извлечь ECAPA-TDNN эмбеддинг  │
│     └─ Сравнить с voice bank по косинусному сходству       │
│     └─ Если > threshold → присвоить имя из банка           │
│     └─ Иначе → применить имена из --names (если заданы)    │
│                                                             │
│  9. Stage 2: Сегментное ASR (core/transcribe.py)            │
│     └─ Whisper large-v3 транскрибирует каждый сегмент      │
│     └─ Применить знание языка из Stage 1                   │
│                                                             │
│ 10. (опционально) Tulpar word alignment (tulpar8.py)        │
│     └─ Пословное выравнивание таймштампов                  │
│     └─ Только при --tulpar word_alignment                  │
│                                                             │
│ 11. Постобработка (core/kazakh.py)                          │
│     └─ Удалить слова-паразиты (если clean_fillers)         │
│     └─ Нормализация казахских символов (если kk)           │
│                                                             │
│ 12. Финальное слияние (core/pipeline.py)                    │
│     └─ Merge соседних реплик одного спикера                │
│                                                             │
│ 13. Сохранение результатов (core/outputs.py)                │
│     └─ speaker_transcript.txt                              │
│     └─ speaker_transcript.tsv                              │
│     └─ diarization_segments.tsv                            │
│     └─ metrics.json                                        │
│     └─ split_speakers_by_name/ (WAV чанки + merged)        │
│     └─ Финальный ZIP                                        │
│                                                             │
│ 14. Обновление voice bank (если update_speaker_bank)        │
│     └─ Скользящее среднее эмбеддингов                      │
│     └─ Сохранить speaker_bank.json                         │
└─────────────────────────────────────────────────────────────┘
```

---

## Модули core/ — описание каждого

### `core/config.py`

Конфигурационный модуль. Загружает `.env` через `python-dotenv`, определяет пути к рабочим папкам.

**Экспортирует:**
- `HF_TOKEN: str` — токен HuggingFace из окружения
- `WORK_DIR: Path` — корневая рабочая папка (`pipeline/work/` или из `PIPELINE_WORK_DIR`)
- `TMP_DIR: Path` — папка для временных файлов (`work/tmp/`)
- `SPEAKER_BANK_DIR: Path` — папка voice bank (`work/speaker_bank/`)
- `OUTPUTS_DIR: Path` — папка результатов (`work/outputs/`)
- `ensure_dirs()` — создать все папки если не существуют

---

### `core/audio.py`

Работа с аудиофайлами. Конвертация через системный `ffmpeg`.

**Экспортирует:**
- `convert_to_wav(input_path, output_path, sample_rate=16000)` — конвертировать любой формат в 16 kHz моно WAV
- `split_audio(wav_path, segments, output_dir)` — нарезать WAV по сегментам диаризации
- `merge_audio_files(file_list, output_path)` — склеить список WAV-файлов в один
- `get_duration(path)` — получить длительность аудиофайла в секундах

---

### `core/transcribe.py`

ASR-транскрипция через `faster-whisper` (Whisper large-v3).

**Экспортирует:**
- `load_whisper_model(device)` — загрузить модель (кешируется в памяти при повторных вызовах)
- `transcribe_full(wav_path, language)` — транскрибировать весь файл, вернуть сегменты и определённый язык
- `transcribe_segment(wav_path, language, start, end)` — транскрибировать один сегмент
- `transcribe_segments(wav_path, segments, language)` — транскрибировать список сегментов

Whisper работает в режиме `large-v3`. Первая загрузка модели ~2 ГБ — скачивается один раз в `HF_HOME`.

---

### `core/diarize.py`

Диаризация — определение кто и когда говорит.

**Экспортирует:**
- `diarize_pyannote(wav_path, hf_token, num_speakers, min_speakers, max_speakers)` — диаризация через `pyannote.audio 3.1`
- `diarize_speechbrain(wav_path, num_speakers, min_speakers, max_speakers)` — диаризация через SpeechBrain
- `diarize(wav_path, backend, ...)` — роутер, вызывает нужный бэкенд

Возвращает список сегментов: `[{"start": float, "end": float, "speaker": "SPEAKER_00"}, ...]`

---

### `core/speakers.py`

Идентификация спикеров по голосу через ECAPA-TDNN эмбеддинги.

**Экспортирует:**
- `load_ecapa_model()` — загрузить модель ECAPA-TDNN (SpeechBrain, кеш в `pretrained_ecapa/`)
- `extract_embedding(wav_path, start, end)` — извлечь голосовой эмбеддинг для временного отрезка
- `load_speaker_bank(bank_path)` — загрузить voice bank из JSON
- `save_speaker_bank(bank, bank_path)` — сохранить voice bank в JSON
- `identify_speaker(embedding, bank, threshold)` — найти ближайшего спикера в банке
- `update_bank_with_segments(bank, segments_with_embeddings)` — обновить банк скользящим средним
- `add_reference_files(bank, ref_files, names)` — добавить эталонные голоса в банк

---

### `core/outputs.py`

Сохранение и упаковка результатов.

**Экспортирует:**
- `save_transcript_txt(rows, output_path)` — сохранить форматированный текстовый транскрипт
- `save_transcript_tsv(rows, output_path)` — сохранить TSV таблицу с колонками start/end/speaker/text
- `save_diarization_tsv(segments, output_path)` — сохранить сырые сегменты диаризации
- `save_metrics_json(metrics, output_path)` — сохранить метрики в JSON
- `split_audio_by_speaker(wav_path, rows, output_dir)` — нарезать аудио по спикерам + merged
- `create_zip(run_dir, zip_path)` — упаковать папку результатов в ZIP
- `zip_to_base64(zip_path)` — прочитать ZIP и вернуть base64-строку

---

### `core/kazakh.py`

Постобработка текстов, специфичная для казахского языка.

**Экспортирует:**
- `normalize_kazakh(text)` — нормализация казахских символов (замена похожих латинских/русских на правильные казахские)
- `remove_fillers(text, language)` — удалить слова-паразиты (поддерживаются: `ru`, `kk`, `en`)
- `FILLER_WORDS_RU` — список русских слов-паразитов
- `FILLER_WORDS_KK` — список казахских слов-паразитов

Список русских слов-паразитов включает: эм, ну, вот, вот так, типа, как бы, в общем, короче, значит, так сказать, собственно, ладно и другие.

---

### `core/pipeline.py`

Главный оркестратор. Объединяет все модули в полный цикл обработки.

**Экспортирует:**
- `run_pipeline(audio_path, config)` — запустить полный pipeline, вернуть `PipelineResult`

`PipelineResult` — датакласс с полями:
- `run_id: str`
- `rows: List[Dict]` — финальные транскрибированные сегменты
- `transcript_text: str`
- `zip_path: Path`
- `zip_b64: str`
- `speaker_display_map: Dict[str, str]`
- `metrics: List[Dict]`
- `diar_segments_count: int`
- `language: str`

---

### `core/__init__.py`

Инициализация пакета. Реэкспортирует `run_pipeline` для удобного импорта:

```python
from core import run_pipeline
```

---

## Переменные окружения (полный список)

| Переменная | По умолчанию | Обязательна | Описание |
|------------|--------------|-------------|----------|
| `HF_TOKEN` | — | Для pyannote | HuggingFace токен. Получить на https://huggingface.co/settings/tokens |
| `PIPELINE_WORK_DIR` | `pipeline/work/` | Нет | Рабочая папка для хранения результатов, voice bank и временных файлов. Можно задать абсолютный путь. |
| `CUDA_VISIBLE_DEVICES` | — | Нет | Установить в `-1` для принудительного использования CPU. Необходимо при CUDA 13.x или отсутствии GPU. |
| `HF_HOME` | `~/.cache/huggingface` | Нет | Папка кеша моделей HuggingFace. Изменить если стандартный диск переполнен или нужен общий кеш. |

### Шаблон .env.example

```dotenv
# ============================================================
# pipeline/.env.example
# Скопируйте этот файл в .env и заполните значения
# ============================================================

# [ОБЯЗАТЕЛЬНО] HuggingFace токен для диаризации pyannote
# Получить на: https://huggingface.co/settings/tokens
HF_TOKEN=hf_ВАШ_ТОКЕН_ЗДЕСЬ

# [ОПЦИОНАЛЬНО] Рабочая папка (по умолчанию: pipeline/work/)
# PIPELINE_WORK_DIR=C:/Users/Assan/my_project/work

# [ОПЦИОНАЛЬНО] Принудительно CPU (-1 отключает все GPU)
# Нужно при CUDA 13.x или несовместимых драйверах
# CUDA_VISIBLE_DEVICES=-1

# [ОПЦИОНАЛЬНО] Кеш моделей HuggingFace
# HF_HOME=C:/Users/Assan/.cache/huggingface
```

---

## Дополнительные замечания

### Время первого запуска

При первом запуске происходит загрузка моделей — это нормально:

| Модель | Размер | Назначение |
|--------|--------|------------|
| Whisper large-v3 | ~3 ГБ | ASR транскрипция |
| pyannote/speaker-diarization-3.1 | ~300 МБ | Диаризация спикеров |
| SpeechBrain ECAPA-TDNN | ~100 МБ | Голосовые эмбеддинги |

Все модели кешируются в `HF_HOME` после первой загрузки.

### Рекомендации по качеству записи

Для наилучшего результата транскрипции:
- Запись без фоновых шумов
- Один спикер не перебивает другого
- Разборчивая речь, нормальный темп
- Минимальное эхо и реверберация
- Не менее 0.5–1 секунды речи на сегмент

### Производительность

| Конфигурация | Примерная скорость |
|--------------|--------------------|
| GPU (CUDA 12, RTX 3090) | 10–20× реального времени |
| GPU (CUDA 12, RTX 3060) | 5–10× реального времени |
| CPU (современный многоядерный) | 0.5–1× реального времени |

> Час аудио на хорошем GPU обрабатывается за 3–12 минут. На CPU — за 60–120 минут.

---

*Документация актуальна для pipeline v2.0.0. Для уточнений и обновлений обращайтесь к исходным файлам в `core/`.*
