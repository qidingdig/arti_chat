import sqlite3
from typing import List, Tuple, Optional
import array

try:
    import numpy as np  # 可选，用于更高效 f16 压缩
    _HAS_NUMPY = True
except Exception:
    _HAS_NUMPY = False


def _to_bytes_f16(vec: List[float]) -> bytes:
    if not _HAS_NUMPY:
        arr = array.array('f', vec)  # float32
        return arr.tobytes()
    arr32 = np.asarray(vec, dtype=np.float32)
    arr16 = arr32.astype(np.float16)
    return arr16.tobytes()


def _from_bytes_f16(b: bytes) -> List[float]:
    if not _HAS_NUMPY:
        arr = array.array('f')
        arr.frombytes(b)
        return list(arr)
    return np.frombuffer(b, dtype=np.float16).astype('float32').tolist()


def _cosine(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / ((na ** 0.5) * (nb ** 0.5))


class VectorStore:
    def __init__(self, db_path: str = "memory.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self):
        self.conn.execute("""
        CREATE TABLE IF NOT EXISTS memories(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session TEXT,
            text TEXT,
            vector BLOB,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """)
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_session ON memories(session)")
        self.conn.execute("CREATE INDEX IF NOT EXISTS idx_memories_session_text ON memories(session, text)")
        self.conn.commit()

    def exists(self, session: str, text: str) -> bool:
        cur = self.conn.execute(
            "SELECT 1 FROM memories WHERE session=? AND text=? LIMIT 1",
            (session, text)
        )
        return cur.fetchone() is not None

    def add_memory(self, session: str, text: str, vector: List[float]):
        try:
            vb = _to_bytes_f16(vector)
        except Exception:
            arr = array.array('f', vector)
            vb = arr.tobytes()
        self.conn.execute(
            "INSERT INTO memories(session, text, vector) VALUES(?,?,?)",
            (session, text, vb)
        )
        self.conn.commit()

    def load_all(self, session: str) -> List[Tuple[int, str, bytes]]:
        cur = self.conn.execute(
            "SELECT id, text, vector FROM memories WHERE session=? ORDER BY id DESC",
            (session,)
        )
        return list(cur)

    def search(self, session: str, query_vec: List[float], top_k: int = 3) -> List[Tuple[int, str, float]]:
        items = self.load_all(session)
        scored: List[Tuple[int, str, float]] = []
        for mid, text, vb in items:
            try:
                vec = _from_bytes_f16(vb)
            except Exception:
                arr = array.array('f')
                arr.frombytes(vb)
                vec = list(arr)
            score = _cosine(query_vec, vec)
            scored.append((mid, text, score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return scored[:max(0, top_k)]

    def total_count(self, session: str) -> int:
        cur = self.conn.execute("SELECT COUNT(*) FROM memories WHERE session=?", (session,))
        row = cur.fetchone()
        return int(row[0]) if row else 0

    def delete_oldest(self, session: str, keep: int):
        cur = self.conn.execute(
            "SELECT id FROM memories WHERE session=? ORDER BY id DESC LIMIT -1 OFFSET ?",
            (session, keep)
        )
        ids = [row[0] for row in cur]
        if ids:
            q = f"DELETE FROM memories WHERE id IN ({','.join('?'*len(ids))})"
            self.conn.execute(q, ids)
            self.conn.commit()

    def clear_session(self, session: str):
        self.conn.execute("DELETE FROM memories WHERE session=?", (session,))
        self.conn.commit()

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass