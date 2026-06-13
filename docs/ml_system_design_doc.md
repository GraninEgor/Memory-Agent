# ML System Design Doc
## Дизайн ML системы — Mindly MVP

### 1. Цели и предпосылки

#### 1.1. Зачем идем в разработку продукта?

- **Бизнес-цель:** Mindly — приложение велнес-коучинга. Сейчас ~200 клиентов. Подписка не покрывает оплату живому коучу. AI-агент с долговременной памятью возьмёт на себя общение между сессиями, снижая нагрузку на коучей.
- **Почему ML:** агент помнит контекст между сессиями (имена, семья, цели, прогресс) → персонализированный опыт 24/7 → рост удержания и LTV.
- **Успех итерации:** рабочий прототип с межсессионным recall, две персоны с общей памятью, забывание по команде, tenant isolation, численная оценка на бенчмарке.

#### 1.2. Бизнес-требования и ограничения

| # | Требование | Источник |
|---|-----------|----------|
| 1 | Память фактов (имена, семья, работа, цели, предпочтения, паттерны) | CEO |
| 2 | Проактивный recall | CEO |
| 3 | Do-not-probe (темы, которые нельзя поднимать первым) | CEO |
| 4 | Tenant isolation | CEO |
| 5 | User-controlled forgetting / полное удаление (152-ФЗ) | CEO |
| 6 | Переключение персон с единой памятью | CEO |
| 7 | Стриминг, TTFT < 1 с | CEO |
| 8 | Бюджет ~$3,000/мес, цель 10k MAU к концу года | CEO |
| 9 | Горизонт памяти ≥ 1 год | CEO |

- **Ограничения:** CPU-only для демо, без файнтюна, только промптинг + слой памяти, чистый чат без инструментов.

#### 1.3. Что входит в скоуп

- **Входит:** CLI (Rich), две персоны с общей памятью, межсессионный recall, забывание (целевое + полное), tenant isolation, стриминг, бенчмарк LongMemEval, логирование, Docker.
- **Не входит:** WebUI, веб-поиск, напоминания, файнтюн, self-hosted LLM, production SLA.
- **Техдолг:** нет версионирования памяти, username-based auth, нет шифрования в покое.

#### 1.4. Предпосылки решения

- **Данные:** 5000 сессий, 200 клиентов, 18 мес (логи чатов + транскрипты).
- **Архитектура памяти — сравнение:**

| Подход | Плюсы | Минусы | Решение |
|--------|-------|--------|--------|
| **Mem0** | Интеграции, бенчмарки, zero-config | LLM для извлечения, чёрный ящик | Принят |
| Hand-rolled (ChromaDB + SQLite) | Полный контроль, $0, нет vendor lock-in | Больше инженерных усилий | Отклонён |
| Letta (MemGPT) | OS-архитектура | Избыточно для чат-only MVP | Отклонён |

- **LLM:** OpenRouter (free tier), модель Qwen3-Next-80B-A3B-Instruct, конфигурируется через `.env`.
- **Хранение:**

| Компонент | Выбор | Почему |
|-----------|-------|--------|
| Слой памяти | mem0 (Qdrant backend) | Zero-config, фильтр по user_id, OpenRouter-эмбеддинги |
| Структурное хранилище | В памяти (Python dict) | История сессии не обязательна после записи в mem0 |
| Эмбеддинги | OpenAI text-embedding-3-small (via OpenRouter) | ~1536d, бесплатно через OpenRouter |
| CLI | Rich | Красивый терминал |
| Эксперименты | W&B | Логирование бенчмарка |

### 2. Методология

#### 2.1. Постановка задачи

- **Тип:** Stateful conversational agent with long-term user memory.
- **Входы:** `user_id: str`, `persona: str`, `message: str`, `stream: bool`.
- **Выходы:** `Iterator[str] | str` (поток токенов или строка).
- **Что делает система:**
  1. mem0.search() → релевантные воспоминания (фильтр user_id) + последние 5 оборотов истории (in-memory).
  2. Формирует system prompt: персона + воспоминания + цели + DNP + история.
  3. LLM (OpenRouter) → стримит ответ.
  4. Post-hoc: LLM экстракция фактов (JSON: тип, важность, категория, DNP) → mem0.add().
  5. `/forget <query>` → mem0.delete() по семантическому запросу.
  6. `/forget_all` → полная очистка user_id из mem0.

#### 2.2. Блок-схема решения

```
User Message → mem0.search() top-5 (filter user_id)
    → Build context (persona + memories + history)
    → OpenRouter LLM → stream response to user
    → LLM extraction → save to mem0.add()
    → Log all operations
```

#### 2.3. Этапы

| Этап | Что сделано | Результат |
|------|------------|-----------|
| 1. Окружение | mem0ai + OpenRouter + Python | Инфраструктура готова |
| 2. Память | MemoryStore (mem0 wrapper), MemoryExtractor (LLM JSON), MemoryRetriever (контекст) | Слой памяти работает |
| 3. Агент + CLI | MindlyAgent.chat()/forget(), Rich CLI, стриминг | Рабочий агент |
| 4. Изоляция | mem0 `user_id` фильтр, demo_tenants.py | Тенанты изолированы |
| 5. Персоны | tough-love (Сержант) + wellness-friend (Велнес-подружка), общая память | Переключение без потери |
| 6. Docker | Dockerfile + docker-compose.yaml, demo_recall.py / demo_forget.py | Развёртывание одной командой |
| 7. TTFT | Не инструментирован | Запланировано |
| 8. LongMemEval | **Recall@5 = TBD** | Бенчмарк написан, не запущен |

### 3. Подготовка пилота

#### 3.1. Способ оценки

- **Бенчмарк:** LongMemEval (10 вопросов, 5 сессий). Категории: факты, цели, предпочтения, DNP, забывание, жизненные события.
- **Почему LongMemEval:** многосессионный сценарий, чёткие метрики. Не LoCoMo — дорого для API.
- **Бейзлайн:** Zero-shot LLM без памяти (~20%, реализован в `eval/comparison_baseline.py`).

| Метрика | Цель | Факт |
|---------|------|------|
| Recall@5 | ≥50% | TBD |
| TTFT p95 | <2s | TBD |
| Tenant isolation | 0 утечек | ✅ |
| Забывание | 100% | ✅ |

#### 3.2. Успех пилота

- **Инженерные критерии:** LongMemEval ≥50%, изоляция 0 утечек, забывание работает, Docker работает.
- **Продуктовый критерий:** CEO на демо видит межсессионный recall, переключение персон, забывание по команде.

#### 3.3. Подготовка

- **Затраты:** $0 (OpenRouter free tier, локальные эмбеддинги).
- **Ограничения:** ~20 rpm OpenRouter.

### 4. Внедрение

#### 4.1. Архитектура

| Компонент | Технология |
|-----------|-----------|
| LLM | OpenRouter (Qwen3-Next-80B free) |
| Эмбеддинги | OpenAI text-embedding-3-small (via OpenRouter) |
| Слой памяти | mem0 (Qdrant backend, persistent) |
| История сессии | Python dict (in-memory) |
| CLI | Rich |
| Агент | MindlyAgent (Python) |
| Память | MemoryStore (mem0 wrapper) + MemoryExtractor + MemoryRetriever |
| Персоны | tough-love / wellness-friend |
| Логи | Python logging (файл + stdout) |
| Эксперименты | W&B |

- **mem0 metadata:** user_id, type (fact/goal/preference/do_not_probe/pattern/life_event), importance (1-10), category, do_not_probe, created_at.
- **История сессии:** Python dict (последние 20 оборотов, не сохраняется между перезапусками — mem0 хранит всё необходимое).

#### 4.2. Инфраструктура

- **Демо:** 1 CPU-машина, Docker, локальная mem0 (Qdrant), OpenRouter API.
- **Плюсы:** $0, минимальный код, бенчмарки от mem0.
- **Минусы:** mem0 — чёрный ящик, OpenRouter rate-limited, нет WebUI.
- **10k MAU (Фаза 2):** mem0 → production Qdrant, LLM self-hosted (Llama-3-8B на A10G, ~$360/мес).

#### 4.3. Требования

| Параметр | MVP | 10k MAU |
|----------|-----|---------|
| TTFT p95 | TBD | <1 с |
| Throughput | 1 req/s | 50 req/s |
| Memory retrieval | <100ms | <50ms |

#### 4.4. Безопасность системы

- **Аутентификация:** по имени пользователя (MVP). Production: OAuth2.
- **Prompt injection:** фильтр `user_id` на всех запросах mem0, constrained prompt (temp=0.1), JSON-only extraction.

#### 4.5. Безопасность данных

-   персонализация данных
-   forget_all удаляет из mem0.
- **Изоляция:** фильтр `user_id` на всех запросах mem0. Верифицировано `demo_tenants.py`.
- **Срок хранения:** 1 год.

#### 4.6. Издержки

| Сценарий | В месяц |
|----------|---------|
| Демо (free tier) | $0 |
| Hosted API (10k MAU) | ~$285 |
| Self-hosted (10k MAU, A10G) | ~$360 |

Бюджет CEO ($3,000/мес) покрывает любой сценарий с >5x запасом.

#### 4.7. Integration points (Фаза 2)

- `POST /api/v1/auth/validate` — валидация токена → user_id.
- `POST /webhook/forget_all` — удаление аккаунта → forget_all.
- Внутренний API: POST `/chat` (SSE), DELETE `/memory`.

#### 4.8. Риски

| # | Риск | Вероятность | Влияние | Митигация |
|---|------|------------|---------|-----------|
| R1 | Утечка памяти между пользователями | Средняя | Критическое | `where={"user_id"}` + автотест |
| R2 | OpenRouter недоступен | Средняя | Высокое | Смена модели через .env |
| R3 | TTFT > 2s | Средняя | Среднее | Объединить response + extraction |
| R4 | LongMemEval < 50% | Средняя | Высокое | Baseline ~20%, дельта важнее абсолютного числа |

---