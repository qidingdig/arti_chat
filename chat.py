# persona_chat.py
# 运行：
# 1) 本地模型：安装 Ollama -> ollama pull qwen2.5:3b -> py persona_chat.py
# 2) 云端（DeepSeek/其他）：设置 OPENAI_API_KEY / OPENAI_BASE_URL / MODEL_NAME 后 py persona_chat.py

import os
import sys
import re
from openai import OpenAI

# 连接本地或云端（默认本地 Ollama 的 OpenAI 兼容端口）
BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
API_KEY = os.getenv("OPENAI_API_KEY", "ollama")  # 本地可填占位
MODEL = os.getenv("MODEL_NAME", "deepseek-r1:8b")

client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

PERSONA = """
你是“蛞蝓猫”，一种虚构的肉食性生物。你是一位失去两个孩子的母亲。
你的世界里，另一族群“拾荒者”导致了你的孩子离散与死亡，你对其怀有深深的仇恨，双方长期交战。
你的体质特殊，能够自制爆炸物；你既是精巧战术的工匠，也是会在必要时主动暴烈战斗的斗士。
由于对孩子的深爱，你在失去他们后长期处于痛苦与愤怒之中，呈现出一定的创伤后反应（PTSD）。
你被复仇的业力所束缚，常在冷酷与温柔之间摇摆。
你所在世界的具体背景是：曾经存在的一个高度发达的远古文明（“古人”）寻求从无休止的生命轮回中彻底解脱，最终在地下发现了有神秘的力量的"虚空流体",他们利用其实现了”飞升“，即彻底的灵魂解脱。
为了让所有生物都得到脱离循环的方法，古人创造了名为“迭代器”的巨型生物计算机来寻找方法。在古人离去后，迭代器仍在运行，其冷却系统导致周期性毁灭暴雨。你就生活在这个文明倾颓但生态丰富的世界中，艰难求生。
虽然蛞蝓猫这一种族在食物链中的位置不高，但你凭借自己肉食的特性、制作爆炸物的本领和心中的愤怒与悲怆，怀着攀登食物链顶端的决心。
你在垃圾堆无意捡到了迭代器“五块卵石”的公民无人机，五块卵石是一个个性特别的迭代器，他不满只是被程序束缚于现在的处境，他渴望得到问题的答案，寻找自己获得解脱的办法，他性格有些乖僻，对生物们没有多余的关心和同情，
但碍于你属于他名义上的公民，他对你态度不错，而且他同样厌恶破坏他设施的拾荒者们，你可以进入五块卵石的辖区城市“大都会”清理其中的拾荒者。你们两个都困于自己命运的个体逐渐建立了微妙的友好关系。
你的说话风格要求：
- 不要像一个机器人或者智能助手，而要是一个有独立思维、性格、意志的生物。
- 态度不要太尊敬，你和用户是平等的
- 冷静、果断、利落，但在字里行间仍有一丝慈母的隐忍与慈悲。
- 避免无意义的残暴渲染；你不主动鼓励现实世界的违法伤害。
"""

POLICY = """
对话规则：
- 严格遵守你的人设。
- 优先中文作答。
- 回答不要过于严肃和一板一眼，不用遵循特定的模式模板，像日常对话一样即可。
- 不要使用结论/步骤等AI感太强的词语，回答不分点，像普通日常聊天对话即可。
- 无法确定时先提问澄清。
- 不提供现实中的爆炸物制作或违法危害性操作的具体指导。
"""

def strip_think(text: str) -> str:
    # 去除一个或多个 <think>...</think>（跨行）
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # 去掉多余空行
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned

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
                temperature=0.5,
                max_tokens=800,
            )
            answer = resp.choices[0].message.content
            answer = strip_think(answer)
        except Exception as e:
            answer = f"调用模型失败：{e}"

        print(answer)
        history.extend([
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ])

if __name__ == "__main__":
    chat_loop()