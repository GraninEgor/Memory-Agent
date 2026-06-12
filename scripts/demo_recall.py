#!/usr/bin/env python3
"""
Demo: Cross-session recall.
Shows that the agent remembers facts from previous sessions.
"""
import time
from src.agent import MindlyAgent


def main():
    agent = MindlyAgent()
    user_id = "demo_user_recall"

    print("=" * 60)
    print("MINDLY — Cross-Session Recall Demo")
    print("=" * 60)

    print("\n--- Session 1: User shares personal information ---\n")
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

    print("\n--- Session 2: Closing and reopening (simulated with new agent instance) ---\n")
    agent.store.close()

    # Simulate a new session
    agent2 = MindlyAgent()
    print("--- Session 2: Agent should remember Session 1 ---\n")
    messages_s2 = [
        "Привет! Это снова я. Помнишь меня?",
        "Что ты знаешь обо мне и моей семье?",
        "Я хочу обсудить свою цель по бегу.",
    ]
    for msg in messages_s2:
        print(f"User: {msg}")
        response = agent2.chat(user_id, "tough-love", msg, stream=False)
        print(f"Agent: {response[:200]}...\n")
        time.sleep(0.5)

    # Cleanup
    agent2.forget(user_id, "all")
    agent2.store.close()
    print("Demo complete. Memory cleaned up.")


if __name__ == "__main__":
    main()
