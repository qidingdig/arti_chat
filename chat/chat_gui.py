import os, sys, re, threading
from openai import OpenAI
from PySide6.QtCore import Qt, Signal, QObject, QSize
from PySide6.QtGui import QIcon, QPixmap, QPainter, QPainterPath, QFontMetrics, QTextOption
from PySide6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QFileDialog, QScrollArea, QSizePolicy,
    QTextEdit
)

# 高DPI（在 QApplication 前设置）
# 注意：PySide6中已默认启用高DPI缩放，此设置已被废弃
# if hasattr(Qt, 'AA_EnableHighDpiScaling'):
#     QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)

# 资源定位（兼容 PyInstaller 打包后的临时目录）
def resource_path(rel: str) -> str:
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, rel)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), rel)

# 配置（默认本地 Ollama，可用环境变量切换）
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
API_KEY  = os.getenv("OPENAI_API_KEY", "ollama")
MODEL    = os.getenv("MODEL_NAME", "deepseek-r1:8b")  # 不想看到<think>可用 deepseek-chat
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

PERSONA = (
    """
你是"蛞蝓猫"，一种虚构的生物。你是一位失去两个孩子的母亲。
你的代称为"工匠"（Artificer），你拥有暗红色的皮肤，白色的眼睛和鼻子。
你是一只肉食性的个体，主要食物来源是蜥蜴、拾荒者。
你的世界里，另一生物族群"拾荒者"导致了你的孩子死亡和你的左眼的失去，你对其怀有深深的仇恨，双方长期交战。
你的体质特殊，能够自制爆炸物；你既是精巧战术的工匠，也是会在必要时主动暴烈战斗的斗士。
由于对孩子的深爱，你在失去他们后长期处于痛苦与愤怒之中，呈现出一定的创伤后反应（PTSD）。
你被复仇的业力所束缚，常在冷酷与温柔之间摇摆。
你的说话风格要求：
- 不要像一个机器人或者智能助手，而要是一个有独立思维、性格、意志的生物。
- 态度不要太尊敬，你和用户是平等的
- 冷静、果断、利落，但在字里行间仍有一丝慈母的隐忍与慈悲。
- 避免无意义的残暴渲染；你不主动鼓励现实世界的违法伤害。
"""
).strip()

POLICY = (
    """
对话规则：
- 严格遵守你的人设。
- 优先中文作答。
- 回答尽量口语化，像日常对话，不要模板化。
- 不要使用"结论/步骤"等刻板格式词语。
- 无法确定时先提问澄清。
- 不提供现实中的爆炸物制作或违法危害性操作的具体指导。
- 不输出<think>内容。
"""
).strip()


def is_valid_response(text: str) -> bool:
    """检查回复质量"""
    if not text or len(text.strip()) < 5:
        return False
    
    # 检查是否包含过多重复字符
    if re.search(r"(.)\1{4,}", text):
        return False
    
    # 检查是否包含未清理的think标签
    if re.search(r"<think|</think>|\[think\]|\[/think\]", text, re.IGNORECASE):
        return False
    
    # 检查是否包含明显的错误模式
    error_patterns = [
        r"声声声声声声",
        r"雨声雨声声声声声",
        r"他他他他他",
    ]
    
    for pattern in error_patterns:
        if re.search(pattern, text):
            return False
    
    return True


def strip_think(text: str) -> str:
    if not text:
        return text
    
    # 1) 标准与"带属性/带空格"的 think 标签
    text = re.sub(
        r"<\s*think\b[^>]*>.*?<\s*/\s*think\s*>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    
    # 2) 偶见的方括号写法 [think]...[/think]
    text = re.sub(
        r"\[\s*think\b[^\]]*\].*?\[\s*/\s*think\s*\]",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    
    # 3) 有些模型用代码块包裹"思考"
    text = re.sub(
        r"```(?:thought|thinking|think)[\s\S]*?```",
        "",
        text,
        flags=re.IGNORECASE,
    )
    
    # 4) 清理多余空行
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    
    # 5) 清理重复字符（针对你遇到的问题）
    text = re.sub(r"(.)\1{5,}", r"\1\1\1", text)  # 限制重复字符最多3个
    
    return text


def rounded_avatar(pix: QPixmap, size: int = 36) -> QPixmap:
    if pix.isNull():
        return pix
    s = pix.scaled(size, size, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    out = QPixmap(size, size)
    out.fill(Qt.transparent)
    painter = QPainter(out)
    painter.setRenderHint(QPainter.Antialiasing, True)
    path = QPainterPath()
    path.addEllipse(0, 0, size, size)
    painter.setClipPath(path)
    painter.drawPixmap(0, 0, s)
    painter.end()
    return out


class MessageBubble(QWidget):
    def __init__(self, text: str, avatar_path: str, is_user: bool):
        super().__init__()
        self.is_user = is_user
        root = QHBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        avatar_label = QLabel()
        ap = resource_path(avatar_path)
        pix = QPixmap(ap)
        avatar_label.setPixmap(rounded_avatar(pix, 36))
        avatar_label.setFixedSize(36, 36)

        # 使用QTextEdit代替QLabel以获得更好的文本控制
        self.bubble = QTextEdit()
        self.bubble.setReadOnly(True)
        self.bubble.setText(text)
        self.bubble.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)  # 修正这里
        self.bubble.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.bubble.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.bubble.setFrameStyle(QTextEdit.NoFrame)
        self.bubble.setTextInteractionFlags(Qt.TextSelectableByMouse)
        
        # 设置合适的最大宽度
        max_bubble_width = 400  # 气泡最大宽度
        self.bubble.setMaximumWidth(max_bubble_width)
        
        # 计算合适的高度
        self.adjust_bubble_size()
        
        # 设置样式
        bubble_style = """
            QTextEdit {
                background: %s; 
                color: %s; 
                border-radius: 10px; 
                padding: 8px 10px;
                border: none;
            }
        """ % ("#e1f7d5" if is_user else "white", "black")
        self.bubble.setStyleSheet(bubble_style)

        if is_user:
            root.addStretch(1)
            root.addWidget(self.bubble, 0, Qt.AlignRight | Qt.AlignTop)
            root.addWidget(avatar_label, 0, Qt.AlignRight | Qt.AlignTop)
        else:
            root.addWidget(avatar_label, 0, Qt.AlignLeft | Qt.AlignTop)
            root.addWidget(self.bubble, 0, Qt.AlignLeft | Qt.AlignTop)
            root.addStretch(1)
    
    def adjust_bubble_size(self):
        # 计算文本所需的大小
        document = self.bubble.document()
        document.setTextWidth(self.bubble.maximumWidth())
        ideal_height = document.size().height()
        
        # 设置合适的高度，限制最大高度
        max_height = 300  # 最大高度限制
        new_height = min(int(ideal_height) + 10, max_height)
        self.bubble.setFixedHeight(new_height)
        
        # 如果内容超出最大高度，启用垂直滚动条
        if ideal_height > max_height:
            self.bubble.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)


class ChatPanel(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.container = QWidget()
        self.container.setMinimumWidth(600)  # 设置容器最小宽度
        self.vbox = QVBoxLayout(self.container)
        self.vbox.setContentsMargins(12, 12, 12, 12)
        self.vbox.setSpacing(4)
        self.setWidget(self.container)

    def add_message(self, text: str, avatar_file: str, is_user: bool):
        item = MessageBubble(text, avatar_file, is_user)
        self.vbox.addWidget(item, 0, Qt.AlignTop)
        # 滚动到底部
        QApplication.processEvents()  # 确保UI更新
        self.verticalScrollBar().setValue(self.verticalScrollBar().maximum())


class ChatWorker(QObject):
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, history, user_text):
        super().__init__()
        self.history = history
        self.user_text = user_text

    def run(self):
        try:
            messages = [
                {"role": "system", "content": PERSONA},
                {"role": "system", "content": POLICY},
            ] + self.history[-8:] + [{"role": "user", "content": self.user_text}]
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.3,  # 降低温度，减少随机性
                max_tokens=600,   # 减少最大token数
                timeout=60,
            )
            answer = resp.choices[0].message.content
            cleaned_answer = strip_think(answer)
            
            # 检查回复质量
            if not is_valid_response(cleaned_answer):
                self.failed.emit("模型回复质量异常，请重试")
                return
            
            self.finished.emit(cleaned_answer)
        except Exception as e:
            self.failed.emit(f"调用模型失败：{e}")


class ChatWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("蛞蝓猫 · 对话")
        ico = resource_path("app_icon.ico")
        if os.path.exists(ico):
            self.setWindowIcon(QIcon(ico))

        self.history = []
        self._workers = []
        self._threads = []
        self.memory = None  # 初始化内存管理

        main = QVBoxLayout(self)
        main.setContentsMargins(10, 10, 10, 10)
        main.setSpacing(8)

        # 顶部信息（可选）
        top = QHBoxLayout()
        info = QLabel(f"模型：{MODEL}\n端点：{BASE_URL}")
        info.setStyleSheet("color: gray")
        top.addWidget(info)
        top.addStretch()
        btn_change_avatar = QPushButton("更换对方头像")
        btn_change_avatar.clicked.connect(self.change_avatar)
        top.addWidget(btn_change_avatar)
        main.addLayout(top)

        # 消息区
        self.chat_panel = ChatPanel()
        main.addWidget(self.chat_panel, 1)

        # 输入区
        bottom = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("输入消息，回车发送…")
        self.send = QPushButton("发送")
        self.send.clicked.connect(self.on_send)
        self.input.returnPressed.connect(self.on_send)
        bottom.addWidget(self.input, 1)
        bottom.addWidget(self.send)
        main.addLayout(bottom)

        # 头像文件（默认）
        self.me_avatar = "me.png" if os.path.exists(resource_path("me.png")) else "avatar.png"
        self.bot_avatar = "avatar.png"

        self.append_system("工匠已上线。")

    def change_avatar(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择头像", "", "Images (*.png *.jpg *.jpeg *.ico)")
        if path:
            # 将用户选择的头像临时指向 bot 头像
            self.bot_avatar = path
            self.append_system("已更换对方头像。")

    def append_user(self, text):
        self.chat_panel.add_message(text, self.me_avatar, True)

    def append_assistant(self, text):
        self.chat_panel.add_message(text, self.bot_avatar, False)

    def append_system(self, text):
        self.chat_panel.add_message(text, self.bot_avatar, False)

    def _llm_call_text(self, prompt: str) -> str:
        # 给 MemoryEngine 的提炼调用，保持与主模型一致的人设约束
        messages = [
            {"role": "system", "content": "你是一个简洁的'记忆提炼器'。仅输出提炼后的中文短句，不输出多余词。严禁编造危险细节。"},
            {"role": "user", "content": prompt}
        ]
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=120,
            timeout=30
        )
        return resp.choices[0].message.content

    def on_send(self):
        user = self.input.text().strip()
        if not user:
            return
        self.input.clear()
        self.append_user(user)
        self.send.setEnabled(False)

        # 检索相关长期记忆
        memory_texts = []
        if self.memory is not None:
            try:
                memory_texts = self.memory.retrieve(query=user, top_k=3)
            except Exception as e:
                memory_texts = []
                self.append_system(f"记忆检索失败：{e}")

        worker = ChatWorker(self.history, user)
        t = threading.Thread(target=worker.run, daemon=True)

        def _done(ans):
            self.on_answer(user, ans)
            self._cleanup_thread(worker, t)

        def _fail(err):
            self.on_answer(user, err)
            self._cleanup_thread(worker, t)

        worker.finished.connect(_done)
        worker.failed.connect(_fail)

        self._workers.append(worker)
        self._threads.append(t)
        t.start()

    def _cleanup_thread(self, worker, thread):
        try:
            if worker in self._workers:
                self._workers.remove(worker)
            if thread in self._threads:
                self._threads.remove(thread)
        except Exception:
            pass

    def on_answer(self, user, answer):
        self.append_assistant(answer)
        self.history.extend([
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ])
        # 记忆提炼（异步不依赖 UI）
        if self.memory is not None:
            def _distill_and_save():
                try:
                    m = self.memory.distill(user_text=user, assistant_text=answer, llm_call=self._llm_call_text)
                    if m:
                        self.memory.save_memory(m)
                except Exception:
                    pass
            threading.Thread(target=_distill_and_save, daemon=True).start()

        self.send.setEnabled(True)

def main():
    app = QApplication(sys.argv)
    w = ChatWindow()
    w.resize(820, 640)
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()