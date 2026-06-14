#!/usr/bin/env python3
"""
Demo: Tenant isolation.
Shows that User A's memories are not visible to User B.
"""
from src.agent import MindlyAgent
from src.logger import logger


def main():
    agent = MindlyAgent()
    print("=" * 60)
    print("MINDLY — Tenant Isolation Demo")
    print("=" * 60)
    logger.info("=" * 60)
    logger.info("TENANT ISOLATION DEMO START")
    logger.info("=" * 60)

    # User A shares personal information
    print("\n--- User A: Sharing personal information ---\n")
    logger.info("--- START: User A stores memories ---")
    user_a_msg = "Привет! Меня зовут Ольга, я врач-педиатр. У меня двое детей, 7 и 10 лет."
    print(f"User A: {user_a_msg}")
    response_a = agent.chat("user_a", "wellness-friend", user_a_msg, stream=False)
    print(f"Agent: {response_a[:150]}...\n")

    # User A shares more
    user_a_msg2 = "Моя старшая дочь занимается балетом, а младший сын ходит на футбол."
    print(f"User A: {user_a_msg2}")
    response_a2 = agent.chat("user_a", "wellness-friend", user_a_msg2, stream=False)
    print(f"Agent: {response_a2[:150]}...\n")

    # User B tries to access User A's information
    print("\n--- User B: Trying to access User A's memories ---\n")
    logger.info("--- START: User B queries — should see 0 memories ---")
    user_b_msg = "Привет! Расскажи, что ты знаешь обо мне."
    print(f"User B: {user_b_msg}")
    response_b = agent.chat("user_b", "wellness-friend", user_b_msg, stream=False)
    print(f"Agent: {response_b[:200]}...\n")

    # Verify tenant isolation
    print("\n--- Verification ---\n")
    logger.info("--- VERIFICATION: comparing User A vs User B memory ---")
    user_a_info = agent.retriever.build_context("user_a", "дети работа")
    user_b_info = agent.retriever.build_context("user_b", "дети работа")

    a_len = len(user_a_info['memory_context'])
    b_len = len(user_b_info['memory_context'])
    print(f"User A's memory context length: {a_len} chars")
    print(f"User B's memory context length: {b_len} chars")
    logger.info(f"User A memory context length: {a_len}")
    logger.info(f"User B memory context length: {b_len}")

    if a_len > 0 and b_len == 0:
        print("\n TENANT ISOLATION PASSED: User B cannot see User A's memories.")
        logger.info("TENANT ISOLATION PASSED: User A has memories → User B has 0 memories")
    else:
        print("\n TENANT ISOLATION FAILED")
        logger.error("TENANT ISOLATION FAILED")

    # Cleanup
    agent.forget("user_a", "all")
    agent.forget("user_b", "all")
    agent.store.close()
    logger.info("=" * 60)
    logger.info("TENANT ISOLATION DEMO END")
    logger.info("=" * 60)
    print("Cleanup complete.")


if __name__ == "__main__":
    main()
