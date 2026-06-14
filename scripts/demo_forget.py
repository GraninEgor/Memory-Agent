#!/usr/bin/env python3
"""
Demo: User-controlled forgetting.
Shows targeted forget and full memory deletion.
"""
from src.agent import MindlyAgent
from src.logger import logger


def main():
    agent = MindlyAgent()
    user_id = "demo_user_forget"

    print("=" * 60)
    print("MINDLY — User-Controlled Forgetting Demo")
    print("=" * 60)
    logger.info("=" * 60)
    logger.info("FORGET DEMO START")
    logger.info("=" * 60)

    # Share information
    print("\n--- Sharing information ---\n")
    logger.info("--- Storing test memories ---")
    messages = [
        "Привет! Меня зовут Дмитрий, я работаю в банке.",
        "Недавно я поссорился с братом, это меня очень расстраивает.",
        "Я также начал ходить в спортзал три раза в неделю.",
        "Моя цель — накопить на квартиру за 3 года.",
    ]
    for msg in messages:
        print(f"User: {msg}")
        agent.chat(user_id, "tough-love", msg, stream=False)
        print("✓ Stored\n")

    # Test: agent remembers everything
    print("\n--- Before forgetting: What does agent know? ---\n")
    response = agent.chat(user_id, "tough-love", "Что ты обо мне знаешь?", stream=False)
    print(f"Agent: {response[:200]}...\n")

    # Target forgetting: forget about the fight with brother
    print("\n--- Targeted forget: 'забудь про ссору с братом' ---\n")
    logger.info("--- FORGET: targeted deletion 'ссора с братом' ---")
    agent.forget(user_id, "ссора с братом")
    logger.info("--- TARGETED FORGET EXECUTED ---")
    print("✓ Forget command executed\n")

    # Verify: should not mention the fight
    print("\n--- After targeted forget: ---\n")
    response = agent.chat(user_id, "tough-love", "Что ты обо мне знаешь?", stream=False)
    print(f"Agent: {response[:200]}...\n")

    # Full memory deletion
    print("\n--- Full memory deletion ---\n")
    logger.info("--- FORGET: full memory deletion ---")
    agent.forget(user_id, "all")
    logger.info("--- FULL FORGET EXECUTED ---")
    print("✓ All memory deleted\n")

    # Verify: should know nothing
    print("\n--- After full deletion: ---\n")
    response = agent.chat(user_id, "tough-love", "Что ты обо мне знаешь?", stream=False)
    print(f"Agent: {response[:200]}...\n")

    agent.store.close()
    logger.info("=" * 60)
    logger.info("FORGET DEMO END")
    logger.info("=" * 60)
    print("Demo complete.")


if __name__ == "__main__":
    main()
