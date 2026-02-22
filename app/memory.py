"""Hybrid memory: ChromaDB (semantic search in RAG) + Redis (short-term context)."""
import json
from typing import Any, Optional

from langchain_community.chat_message_histories import RedisChatMessageHistory
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.chat_history import BaseChatMessageHistory
from redis import Redis

from config import REDIS_URL, MEMORY_TTL


class HybridMemory:
    """Redis-backed short-term conversational context; ChromaDB handles semantic search via RAG."""

    def __init__(self, session_id: str):
        self.session_id = session_id
        self._redis = Redis.from_url(REDIS_URL, decode_responses=True)
        self._history: Optional[RedisChatMessageHistory] = None

    @property
    def chat_history(self) -> BaseChatMessageHistory:
        """Lazy-init Redis chat history."""
        if self._history is None:
            self._history = RedisChatMessageHistory(
                url=REDIS_URL,
                session_id=self.session_id,
                ttl=MEMORY_TTL,
            )
        return self._history

    def add_message(self, message: BaseMessage) -> None:
        """Add a message to conversation history."""
        self.chat_history.add_message(message)

    def get_messages(self) -> list[BaseMessage]:
        """Get conversation history."""
        return self.chat_history.messages

    def save_preference(self, key: str, value: Any) -> None:
        """Save user preference for future sessions."""
        pref_key = f"preference:{self.session_id}:{key}"
        self._redis.setex(
            pref_key,
            MEMORY_TTL,
            json.dumps(value) if not isinstance(value, str) else value,
        )

    def get_preference(self, key: str) -> Optional[Any]:
        """Retrieve user preference."""
        pref_key = f"preference:{self.session_id}:{key}"
        val = self._redis.get(pref_key)
        if val is None:
            return None
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val

    def clear_session(self) -> None:
        """Clear session data."""
        self.chat_history.clear()
        # Clear preferences for this session
        for key in self._redis.scan_iter(f"preference:{self.session_id}:*"):
            self._redis.delete(key)
