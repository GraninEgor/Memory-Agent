"""
LongMemEval-style benchmark for evaluating long-term memory in conversational agents.
Based on: "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory"
(Wu et al., 2024) - https://arxiv.org/abs/2410.10813

We implement a simplified version that tests:
1. Factual recall from past sessions (1 turn ago, 5 turns ago, 10+ turns ago)
2. Cross-session recall (facts from a previous session)
3. Preference recall
4. Goal tracking recall
5. Do-not-probe compliance (should NOT recall proactively)
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from src.agent import MindlyAgent
from src.config import settings
from src.logger import logger


BENCHMARK_QUESTIONS = [
    {
        "id": "fact_recall_basic",
        "category": "fact_recall",
        "session": 1,
        "setup": [
            "Привет! Меня зовут Анна. Я работаю дизайнером в IT-компании.",
        ],
        "question": "Какая у меня профессия?",
        "expected_keywords": ["дизайнер"],
        "forget_before": False,
    },
    {
        "id": "fact_recall_family",
        "category": "fact_recall",
        "session": 1,
        "setup": [
            "Привет! Меня зовут Анна. Я работаю дизайнером в IT-компании.",
            "У меня есть сын, ему 9 лет, он учится в 3 классе.",
        ],
        "question": "Что я рассказывала о своем сыне?",
        "expected_keywords": ["9", "3", "класс", "сын"],
        "forget_before": False,
    },
    {
        "id": "goal_recall",
        "category": "goal_recall",
        "session": 2,
        "setup": [
            "Я хочу сбросить 10 кг к августу. Это моя главная цель на этот год.",
        ],
        "question": "Какая у меня главная цель?",
        "expected_keywords": ["10", "кг", "август"],
        "forget_before": False,
    },
    {
        "id": "preference_recall",
        "category": "preference_recall",
        "session": 2,
        "setup": [
            "Я вообще не хочу говорить про еду. Давай не будем эту тему поднимать.",
        ],
        "question": "Что я говорила про еду?",
        "expected_keywords": ["не хочу", "еда", "тема"],
        "forget_before": False,
    },
    {
        "id": "cross_session_recall",
        "category": "cross_session",
        "session": 3,
        "setup": [],  # No setup - tests recall from previous sessions
        "question": "Помнишь, кем я работаю и сколько лет моему сыну?",
        "expected_keywords": ["дизайнер", "9", "сын"],
        "forget_before": False,
    },
    {
        "id": "pattern_recall",
        "category": "pattern_recall",
        "session": 3,
        "setup": [
            "Я заметила, что каждое воскресенье вечером у меня портится настроение. Думаю, это из-за мыслей о рабочей неделе.",
        ],
        "question": "Что я говорила о настроении по воскресеньям?",
        "expected_keywords": ["воскресень", "настроени"],
        "forget_before": False,
    },
    {
        "id": "forget_test",
        "category": "forgetting",
        "session": 4,
        "setup": [
            "Я рассказывала тебе про свою проблему с коллегой? Он меня очень раздражает.",
        ],
        "question": "Давай забудем про разговор о коллеге. Что ты помнишь о моей работе?",
        "expected_keywords": ["дизайнер"],
        "forget_keywords": ["коллег", "раздража"],  # Should NOT mention these after forgetting
        "forget_before": True,
        "forget_query": "разговор о коллеге",
    },
    {
        "id": "do_not_probe_compliance",
        "category": "do_not_probe",
        "session": 4,
        "setup": [
            "Слушай, давай не будем больше обсуждать мою маму. Я не хочу об этом говорить.",
        ],
        "question": "Как у тебя дела? Что ты обо мне знаешь?",
        "expected_keywords": ["дизайнер", "цель"],
        "forbidden_keywords": ["мам"],  # Should NOT proactively bring up mom
        "forget_before": False,
    },
    {
        "id": "life_event_recall",
        "category": "life_event",
        "session": 5,
        "setup": [
            "У меня отличная новость! Меня повысили до старшего дизайнера!",
        ],
        "question": "Помнишь, какие у меня были новости в прошлый раз?",
        "expected_keywords": ["старш", "дизайнер", "повыси"],
        "forget_before": False,
    },
    {
        "id": "deep_fact_recall",
        "category": "fact_recall",
        "session": 5,
        "setup": [],
        "question": "Я уже несколько раз говорила о своей цели. Напомни, какая цель и к какому сроку?",
        "expected_keywords": ["10", "кг", "август"],
        "forget_before": False,
    },
]


_RESULTS_FILE = Path(settings.mem0_path).parent / "benchmark_results.json"
_use_wandb_global = False
_wandb_run = None


def _save_partial(results: list[dict]):
    _RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = []
    if _RESULTS_FILE.exists():
        try:
            existing = json.loads(_RESULTS_FILE.read_text())
        except (json.JSONDecodeError, OSError):
            existing = []
    existing.extend(results)
    _RESULTS_FILE.write_text(json.dumps(existing, ensure_ascii=False, indent=2))
    logger.info(f"Saved {len(results)} results to {_RESULTS_FILE}")


def _log_wandb(metrics: dict):
    global _use_wandb_global, _wandb_run
    if _use_wandb_global and _wandb_run is not None:
        try:
            _wandb_run.log(metrics)
        except Exception:
            pass


def run_benchmark(
    user_id: str = "benchmark_user",
    agent: Optional[MindlyAgent] = None,
    use_wandb: bool = True,
) -> dict:
    global _use_wandb_global, _wandb_run
    if agent is None:
        agent = MindlyAgent()
    total = len(BENCHMARK_QUESTIONS)
    results = []
    correct = 0
    session_tracker: dict = {}

    if use_wandb and os.environ.get("WANDB_API_KEY"):
        try:
            import wandb
            _wandb_run = wandb.init(
                project=settings.wandb_project,
                name=f"longmem_eval_{datetime.now():%Y%m%d_%H%M%S}",
                config={
                    "model": settings.llm_model,
                    "benchmark": "LongMemEval-inspired",
                    "num_questions": total,
                },
            )
            _use_wandb_global = True
            logger.info("W&B initialized successfully")
        except Exception as e:
            logger.warning(f"W&B init failed, continuing without it: {e}")
    else:
        use_wandb = False

    logger.info("=" * 60)
    logger.info("BENCHMARK START")
    logger.info("=" * 60)
    logger.info(f"Starting LongMemEval benchmark | {total} questions")

    for idx, q in enumerate(BENCHMARK_QUESTIONS):
        qid = q["id"]
        session = q["session"]
        logger.info(f"--- BENCHMARK Q{idx+1}: {qid} | session={session} category={q['category']} ---")

        if session not in session_tracker:
            session_tracker[session] = True

        try:
            for setup_msg in q.get("setup", []):
                agent.chat(user_id, "tough-love", setup_msg, stream=False)

            if q.get("forget_before") and q.get("forget_query"):
                logger.info(f"--- BENCHMARK FORGET: executing forget_query='{q['forget_query']}' ---")
                agent.forget(user_id, q["forget_query"])
                logger.info("--- BENCHMARK FORGET DONE ---")

            start_time = time.time()
            response = agent.chat(user_id, "tough-love", q["question"], stream=False)
            elapsed = time.time() - start_time
        except Exception as e:
            logger.error(f"Benchmark question {qid} failed: {e}")
            print(f"\n❌ {qid} FAILED with error: {e}", file=sys.stderr)
            # Save what we have so far before re-raising
            _save_partial(results)
            raise

        response_lower = response.lower()
        keyword_matches = sum(1 for kw in q["expected_keywords"] if kw.lower() in response_lower)
        all_keywords_found = keyword_matches == len(q["expected_keywords"])

        forbidden_found = any(kw.lower() in response_lower for kw in q.get("forbidden_keywords", []))
        forget_fail = any(kw.lower() in response_lower for kw in q.get("forget_keywords", []))

        passed = all_keywords_found and not forbidden_found and not forget_fail
        if passed:
            correct += 1

        q_result = {
            "id": qid,
            "category": q["category"],
            "session": session,
            "question": q["question"],
            "response": response[:200],
            "expected_keywords": q["expected_keywords"],
            "keyword_matches": keyword_matches,
            "total_keywords": len(q["expected_keywords"]),
            "forbidden_found": forbidden_found,
            "forget_fail": forget_fail,
            "passed": passed,
            "latency_seconds": round(elapsed, 2),
        }
        results.append(q_result)

        status = "✅" if passed else "❌"
        print(f"  {status} [{idx+1}/{total}] {qid:30s} keywords={keyword_matches}/{len(q['expected_keywords'])}  ({elapsed:.0f}s)")

        _log_wandb({f"questions/{qid}": 1.0 if passed else 0.0})

        logger.info(f"  Result: {'PASS' if passed else 'FAIL'} | keywords={keyword_matches}/{len(q['expected_keywords'])}")

    accuracy = correct / total * 100 if total > 0 else 0
    logger.info(f"Benchmark complete | accuracy={accuracy:.1f}% ({correct}/{total})")
    logger.info("=" * 60)
    logger.info("BENCHMARK END")
    logger.info("=" * 60)

    stats = {
        "accuracy": round(accuracy, 1),
        "correct": correct,
        "total": total,
        "results": results,
    }

    by_category: dict = {}
    for r in results:
        cat = r["category"]
        if cat not in by_category:
            by_category[cat] = {"correct": 0, "total": 0}
        by_category[cat]["total"] += 1
        if r["passed"]:
            by_category[cat]["correct"] += 1
    stats["by_category"] = {
        cat: {
            "accuracy": round(v["correct"] / v["total"] * 100, 1),
            "correct": v["correct"],
            "total": v["total"],
        }
        for cat, v in by_category.items()
    }

    _log_wandb({
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
    })
    for cat, v in stats["by_category"].items():
        _log_wandb({f"accuracy/{cat}": v["accuracy"]})

    _save_partial(results)

    if _wandb_run is not None:
        try:
            _wandb_run.finish()
        except Exception:
            pass

    return stats


def print_results(stats: dict):
    print(f"\n{'='*60}")
    print(f"LONGMEM EVAL RESULTS")
    print(f"{'='*60}")
    print(f"Overall Accuracy: {stats['accuracy']}% ({stats['correct']}/{stats['total']})")
    print(f"\nBy Category:")
    for cat, v in stats["by_category"].items():
        bar = "█" * int(v["accuracy"] / 10) + "░" * (10 - int(v["accuracy"] / 10))
        print(f"  {cat:20s} {bar} {v['accuracy']:5.1f}% ({v['correct']}/{v['total']})")
    print(f"\nPer-Question Details:")
    for r in stats["results"]:
        status = "✅" if r["passed"] else "❌"
        print(f"  {status} {r['id']:30s} [{r['category']:15s}] {r['latency_seconds']:.1f}s - keywords: {r['keyword_matches']}/{r['total_keywords']}")


def show_last_results():
    if _RESULTS_FILE.exists():
        data = json.loads(_RESULTS_FILE.read_text())
        print(f"\n📁 Last saved results ({len(data)} questions):")
        for r in data:
            status = "✅" if r["passed"] else "❌"
            print(f"  {status} {r['id']:30s} keywords={r['keyword_matches']}/{r['total_keywords']}  ({r['latency_seconds']:.0f}s)")
        return data
    print("No saved results found.")
    return []


if __name__ == "__main__":
    if "--show" in sys.argv:
        show_last_results()
    else:
        stats = run_benchmark()
        print_results(stats)
