from agent.memory_store import MemoryStore
from h7.embedder import Embedder

class MemoryAgent:
    def __init__(self, memory_store: MemoryStore, embedder: Embedder):
        """
        Initialize the Memory Agent.

        Args:
            memory_store (MemoryStore): The memory store instance.
            embedder (Embedder): The embedding model instance.
        """
        pass

    def run(self, user_input: str) -> str:
        """
        Run the conversational agent loop with persistent memory support.

        Args:
            user_input (str): User query or instruction.

        Returns:
            str: Generated agent response.
        """
        pass
