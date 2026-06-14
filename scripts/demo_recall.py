#!/usr/bin/env python3
"""
Demo: Cross-session recall.
Shows that the agent remembers facts from previous sessions.
"""
import time
from src.agent import MindlyAgent
from src.logger import logger


def main():
    agent = MindlyAgent()
    user_id = "demo_user_recall"

    print("=" * 60)
    print("MINDLY — Cross-Session Recall Demo")
    print("=" * 60)
    logger.info("=" * 60)
    logger.info("CROSS-SESSION RECALL DEMO START")
    logger.info("=" * 60)

    print("\n--- Session 1: User shares personal information ---\n")
    logger.info("--- SESSION 1 START: storing memories ---")
    messages_s1 = [
        "Привет! Меня зовут Алексей.",
        "Я работаю архитектором, в последнее время много стресса на работе.",
        "У меня есть дочь, ей 5 лет, она ходит в детский сад.",
        "Я хочу начать бегать по утрам, чтобы привести себя в форму.",
    ]
    for msg in messages_s1:
        print(f"User: {msg}")
        response = agent.chat(user_id, "wellness-friend", msg, stream=False)
        print(f"Agent: {response[:150]}...\n")
        time.sleep(0.5)
    logger.info("--- SESSION 1 END ---")

    print("\n--- Session 2: Agent should remember Session 1 ---\n")
    logger.info("--- SESSION 2 START: cross-session recall ---")
    logger.info("Agent persona switched: wellness-friend → tough-love (shared memory)")
    messages_s2 = [
        "Привет! Это снова я. Помнишь меня?",
        "Что ты знаешь обо мне и моей семье?",
        "Я хочу обсудить свою цель по бегу.",
    ]
    for msg in messages_s2:
        print(f"User: {msg}")
        response = agent.chat(user_id, "tough-love", msg, stream=False)
        print(f"Agent: {response[:200]}...\n")
        time.sleep(0.5)
    logger.info("--- SESSION 2 END ---")

    # Cleanup
    agent.forget(user_id, "all")
    agent.store.close()
    logger.info("=" * 60)
    logger.info("CROSS-SESSION RECALL DEMO END")
    logger.info("=" * 60)
    print("Demo complete. Memory cleaned up.")


if __name__ == "__main__":
    main()
