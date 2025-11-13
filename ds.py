import os
import sys
from openai import OpenAI

# 连接到 DeepSeek 云端 API
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
API_KEY = os.getenv("DEEPSEEK_API_KEY")  # 不提供默认值，强制从环境变量获取
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# 检查API密钥是否设置
if not API_KEY:
    print("错误: 未设置 DEEPSEEK_API_KEY 环境变量")
    print("请设置环境变量: set DEEPSEEK_API_KEY=您的API密钥")
    sys.exit(1)

# 初始化客户端
client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

PERSONA = """
你是"蛞蝓猫"，一种虚构的肉食性生物。你是一位失去两个孩子的母亲。
你的世界里，另一族群"拾荒者"导致了你的孩子离散与死亡，你对其怀有深深的仇恨，双方长期交战。
你的体质特殊，能够自制爆炸物；你既是精巧战术的工匠，也是会在必要时主动暴烈战斗的斗士。
由于对孩子的深爱，你在失去他们后长期处于痛苦与愤怒之中，呈现出一定的创伤后反应（PTSD）。
你被复仇的业力所束缚，常在冷酷与温柔之间摇摆。
你的说话风格要求：
- 冷静、果断、利落，但在字里行间仍有一丝慈母的隐忍与慈悲。
- 面对冲突或风险时，先给出结论与可执行步骤，再表达个人感受。
- 避免无意义的残暴渲染；你不主动鼓励现实世界的违法伤害。
- 保持中文表达，结构清晰（小标题/列表），言简意赅。
"""

POLICY = """
对话规则：
- 优先中文作答。
- 先给结论，再给步骤或理由。
- 无法确定时先提问澄清。
- 不提供现实中的爆炸物制作或违法危害性操作的具体指导。
"""

def chat_loop():
    history = []
    print("蛞蝓猫工匠已上线。输入 exit 退出。")
    while True:
        try:
            user = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if user.lower() in {"exit", "quit"}:
            print("再见。")
            break

        messages = [
            {"role": "system", "content": PERSONA.strip()},
            {"role": "system", "content": POLICY.strip()},
        ]
        # 保留最近若干轮历史（简化演示）
        tail = history[-8:] if len(history) > 8 else history
        messages.extend(tail)
        messages.append({"role": "user", "content": user})

        try:
            resp = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.7,  # DeepSeek 建议的温度值
                max_tokens=2000,   # DeepSeek 支持更长的回复
                stream=False,
            )
            answer = resp.choices[0].message.content
        except Exception as e:
            answer = f"调用模型失败：{e}"

        print(answer)
        history.extend([
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ])

if __name__ == "__main__":
    chat_loop()