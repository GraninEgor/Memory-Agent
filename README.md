# Mindly — Агент с долговременной памятью

**автор:** Гранин Егор
**Группа:** 972401

Mindly — AI-агент велнес-коучинга с постоянной кросс-сессионной памятью. Создан для стартапа, которому нужны AI-коучи для общения с клиентами между сессиями, при этом агент помнит всё, что было сказано за месяцы разговоров.

---

## Быстрый старт

```bash
# 1. Настройка окружения
cp .env.example .env
# Отредактируйте .env: вставьте OPENROUTER_API_KEY

# 2. Запуск агента
python main.py
```

Введите имя пользователя и начинайте общаться. Агент помнит всё между сессиями.

### Команды

| Команда | Описание |
|---------|----------|
| `/help` | Показать доступные команды |
| `/persona <id>` | Сменить персону (tough-love / wellness-friend) |
| `/personas` | Список доступных персон |
| `/forget <запрос>` | Забыть воспоминания по запросу |
| `/forget_all` | Удалить ВСЕ воспоминания |
| `/whoami` | Показать текущего пользователя и персону |
| `/quit` | Выход |

---

## Дизайн-документ

Полный ML System Design Document: [`/docs/ml_system_design_doc.md`](docs/ml_system_design_doc.md)

---

## Архитектура

```
Сообщение
  ↓
MemoryRetriever.build_context()
  ├── Qdrant (mem0.search) — семантический поиск top-5 фактов
  ├── Qdrant (get_all) — цели, предпочтения, запретные темы
  └── in-memory dict — последние 5 пар диалога
  ↓
System prompt (персона + контекст + история)
  ↓
LLM (OpenRouter) → streaming ответ пользователю
  ↓
MemoryExtractor.extract() — отдельный LLM-вызов
  ↓
MemoryStore.store_memory() → Qdrant (embed + save)
```

**Два слоя памяти:**
1. **Qdrant (через mem0):** Векторная БД на диске. Тексты фактов эмбеддятся (`text-embedding-3-small`) и ищутся по косинусной близости. Персистентна между перезапусками.
2. **In-memory dict:** Последние 20 пар диалога в Python-словаре. Сбрасывается при перезапуске.

---

## Персоны

| ID | Имя | Стиль |
|----|-----|-------|
| `tough-love` | Сержант | Прямой, армейский стиль. Короткие фразы, бросает вызов |
| `wellness-friend` | Велнес-подружка | Тёплая, безопасное пространство |

**Память общая для всех персон.** Пользователь может переключаться между персонами без потери контекста.

---

## Демо-скрипты

### Кросс-сессионное запоминание
```bash
python scripts/demo_recall.py
```
Пользователь делится фактами в сессии 1 → перезапуск → сессия 2 (другая персона) — агент помнит.

### Тенантная изоляция
```bash
python scripts/demo_tenants.py
```
Воспоминания пользователя A не видны пользователю B. Проверено через Qdrant-фильтр.

### Контролируемое забывание
```bash
python scripts/demo_forget.py
```
Целевое забывание (по смыслу) и полное удаление памяти.

---

## Бенчмарк

```bash
python eval/longmem_eval.py
```

---

## Docker

```bash
docker compose up
```

Запускает CLI-агента с постоянными томами данных.

---

## Зависимости

| Компонент | Название |
|-----------|----------|
| LLM | OpenRouter (qwen/qwen3-next-80b-a3b-instruct:free) |
| Эмбеддинги | OpenAI text-embedding-3-small (via OpenRouter) |
| Слой памяти | mem0ai (Qdrant backend) |
| CLI | Rich |

---

## Структура проекта

```
Memory_Agent/
├── main.py                     # Точка входа
├── pyproject.toml              # Зависимости
├── requirements.txt            # pip freeze
├── Dockerfile                  # Docker сборка
├── docker-compose.yaml         # Docker compose
├── .env.example                # Шаблон окружения
├── .gitignore
├── README.md
├── EVIDENCE.md                 # Файл доказательств
├── docs/
│   └── ml_system_design_doc.md # ML System Design Document
├── src/
│   ├── agent.py                # Класс MindlyAgent
│   ├── cli.py                  # CLI интерфейс
│   ├── config.py               # Конфигурация
│   ├── logger.py               # Логирование
│   ├── memory/
│   │   ├── store.py            # mem0 + Qdrant CRUD
│   │   ├── extractor.py        # LLM-извлечение памяти
│   │   └── retriever.py        # Сборка контекста
│   └── personas/
│       └── definitions.py      # Персоны
├── eval/
│   └── longmem_eval.py         # Бенчмарк
├── scripts/
│   ├── demo_recall.py          # Демо cross-session
│   ├── demo_tenants.py         # Демо изоляции
│   └── demo_forget.py          # Демо забывания
└── data/                       # Постоянные данные (gitignored)
    ├── mem0/                   # Qdrant on-disk
    └── log_file.log            # Логи
```
