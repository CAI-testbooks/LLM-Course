from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class Session:
    id: str
    history: list[dict] = field(default_factory=list)
    touched: float = field(default_factory=time.monotonic)
    lock: threading.RLock = field(default_factory=threading.RLock)


class SessionStore:
    """Bounded process-local sessions; restart clears all conversations."""

    def __init__(self, max_sessions: int = 128, ttl_seconds: int = 21600, max_messages: int = 128):
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.max_sessions, self.ttl_seconds, self.max_messages = (
            max_sessions,
            ttl_seconds,
            max_messages,
        )
        self.lock = threading.RLock()

    def acquire(self, session_id: str | None = None) -> Session:
        with self.lock:
            now = time.monotonic()
            for key in list(self.sessions):
                if now - self.sessions[key].touched > self.ttl_seconds:
                    del self.sessions[key]
            if session_id:
                if session_id not in self.sessions:
                    raise KeyError("会话不存在或已经过期，请新建会话。")
                session = self.sessions[session_id]
                self.sessions.move_to_end(session_id)
            else:
                while len(self.sessions) >= self.max_sessions:
                    self.sessions.popitem(last=False)
                session = Session(uuid.uuid4().hex)
                self.sessions[session.id] = session
            session.touched = now
            return session

    def append(self, session: Session, question: str, answer: str) -> None:
        with session.lock:
            session.history.extend(
                [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
            )
            if len(session.history) > self.max_messages:
                session.history = session.history[-self.max_messages :]

    def delete(self, session_id: str) -> None:
        with self.lock:
            self.sessions.pop(session_id, None)
