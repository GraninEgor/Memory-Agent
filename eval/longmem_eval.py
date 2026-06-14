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
import time
from typing import Optional
import wandb
from src.agent import MindlyAgent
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


def run_benchmark(user_id: str = "benchmark_user", agent: Optional[MindlyAgent] = None, use_wandb: bool = True) -> dict:
    if agent is None:
        agent = MindlyAgent()
    if use_wandb:
        try:
            import wandb
            wandb.init(project="mindly-memory-agent", name="longmem_eval_run", config={
                "model": agent.extractor.model,
                "benchmark": "LongMemEval-inspired",
                "num_questions": len(BENCHMARK_QUESTIONS),
            })
        except Exception as e:
            logger.warning(f"W&B init failed, continuing without it: {e}")
            use_wandb = False
    results = []
    correct = 0
    total = len(BENCHMARK_QUESTIONS)
    session_tracker = {}

    logger.info(f"Starting LongMemEval benchmark | {total} questions")

    for q in BENCHMARK_QUESTIONS:
        qid = q["id"]
        session = q["session"]
        logger.info(f"Benchmark question {qid} | session={session} category={q['category']}")

        if session not in session_tracker:
            session_tracker[session] = True

        for setup_msg in q.get("setup", []):
            agent.chat(user_id, "tough-love", setup_msg, stream=False)

        if q.get("forget_before") and q.get("forget_query"):
            agent.forget(user_id, q["forget_query"])

        start_time = time.time()
        response = agent.chat(user_id, "tough-love", q["question"], stream=False)
        elapsed = time.time() - start_time

        response_lower = response.lower()
        keyword_matches = sum(1 for kw in q["expected_keywords"] if kw.lower() in response_lower)
        all_keywords_found = keyword_matches == len(q["expected_keywords"])

        forbidden_found = False
        for kw in q.get("forbidden_keywords", []):
            if kw.lower() in response_lower:
                forbidden_found = True
                break

        forget_fail = False
        for kw in q.get("forget_keywords", []):
            if kw.lower() in response_lower:
                forget_fail = True
                break

        # Scoring: pass = all expected keywords found AND no forbidden keywords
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
        logger.info(f"  Result: {'PASS' if passed else 'FAIL'} | keywords={keyword_matches}/{len(q['expected_keywords'])}")

    accuracy = correct / total * 100 if total > 0 else 0
    logger.info(f"Benchmark complete | accuracy={accuracy:.1f}% ({correct}/{total})")

    stats = {
        "accuracy": round(accuracy, 1),
        "correct": correct,
        "total": total,
        "results": results,
    }

    by_category = {}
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

    if use_wandb:
        wandb.log({
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        })
        for cat, v in stats["by_category"].items():
            wandb.log({f"accuracy/{cat}": v["accuracy"]})
        for r in results:
            wandb.log({f"questions/{r['id']}": 1.0 if r["passed"] else 0.0})
        wandb.finish()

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


if __name__ == "__main__":
    import sys
    stats = run_benchmark()
    print_results(stats)
