from typing import List, Optional, Callable
import re
from embedder import EmbeddingClient
from vector_store import VectorStore

DISTILL_PROMPT = """
你是一个“记忆提炼器”。从这轮对话中，提炼对后续长期对话“稳定且有用”的记忆，
例如：用户身份、偏好、禁忌、进行中的项目/目标、固定事实、个性化设定。
排除一次性闲聊、临时数字、短期无用信息。限制在80字以内。若无可记忆信息，返回空。
用户: {user}
助手: {assistant}
输出：
""".strip()


def _clean_memory_text(text: str) -> str:
    if not text:
        return ""
    # 移除各种 <think> 变体
    text = re.sub(r"<\s*think\b[^>]*>[\s\S]*?(?:<\s*/\s*think\s*>|$)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\s*think\b[^\]]*\][\s\S]*?(?:\[\s*/\s*think\s*\]|$)", "", text, flags=re.IGNORECASE)
    text = re.sub(r"```(?:thought|thinking|think)[\s\S]*?```", "", text, flags=re.IGNORECASE)

    # 单行精简
    text = text.strip().strip("“”\"'").replace("\r", "")
    if "\n" in text:
        text = text.split("\n", 1)[0].strip()

    # 过滤重复/低信息密度
    if re.search(r"(.)\1{5,}", text):
        return ""
    letters = sum(c.isalnum() for c in text)
    if letters / max(len(text), 1) < 0.3:
        return ""

    # 限长
    if len(text) > 80:
        text = text[:80]

    # 无效词
    bad = {"无", "空", "没有", "无记忆", "无可记忆信息"}
    if text in bad:
        return ""
    return text


class MemoryEngine:
    def __init__(self, session: str = "default", max_memories: int = 2000, min_score: float = 0.3):
        self.session = session
        self.max_memories = max_memories
        self.min_score = min_score
        self.embedder = EmbeddingClient()
        self.store = VectorStore()

    def distill(self, user_text: str, assistant_text: str, llm_call: Callable[[str], str]) -> Optional[str]:
        prompt = DISTILL_PROMPT.format(user=user_text, assistant=assistant_text)
        try:
            out = llm_call(prompt).strip()
        except Exception:
            return None
        out = _clean_memory_text(out)
        if not out or len(out) < 2:
            return None
        return out

    def save_memory(self, text: str):
        # 去重
        if self.store.exists(self.session, text):
            return
        vec = self.embedder.embed_texts([text])[0]
        self.store.add_memory(self.session, text, vec)
        # 简单容量控制
        if self.store.total_count(self.session) > self.max_memories:
            self.store.delete_oldest(self.session, keep=self.max_memories)

    def retrieve(self, query: str, top_k: int = 3) -> List[str]:
        qv = self.embedder.embed_texts([query])[0]
        # 先放大检索，再过滤
        hits = self.store.search(self.session, qv, top_k=max(top_k * 3, top_k))
        cleaned: List[str] = []
        seen = set()
        for _, t, score in hits:
            if score < self.min_score:
                continue
            ct = _clean_memory_text(t)
            if not ct:
                continue
            if ct in seen:
                continue
            seen.add(ct)
            cleaned.append(ct)
            if len(cleaned) >= top_k:
                break
        return cleaned

    def clear_session(self):
        self.store.clear_session(self.session)

    def close(self):
        self.store.close()