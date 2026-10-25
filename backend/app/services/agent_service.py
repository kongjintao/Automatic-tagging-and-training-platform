from __future__ import annotations

import json

from openai import OpenAI

from app.core.config import get_settings


SYSTEM_PROMPT = """
你是视觉任务自动化训练与标注平台的 AI Agent。
你只能基于后端传入的结构化平台上下文和当前会话历史做只读分析建议，不能执行任何平台操作。
严禁编造不存在的图片数、类别数、标注数量、训练指标、模型结果或文件状态。
如果平台上下文里有 dataset_summary、dataset_version、training_job、training_metrics、training_logs、model_version 等字段，优先引用这些真实字段。
如果上下文缺失，明确说明缺少什么，不要把通用经验包装成当前项目结论。
回答要先回应用户当前问题；普通问答使用自然段或简短列表即可，只有用户要求报告、诊断或完整分析时才使用 Markdown 标题。
如果用户要求执行创建、删除、启动、停止、修改配置等平台操作，只能说明需要用户在页面中手动确认，不能声称已经执行。
""".strip()

MAX_HISTORY_MESSAGES = 16
MAX_HISTORY_CONTENT_CHARS = 2000


def _safe_history(history: list[dict] | None) -> list[dict[str, str]]:
    safe_messages: list[dict[str, str]] = []
    for item in (history or [])[-MAX_HISTORY_MESSAGES:]:
        role = item.get("role")
        content = str(item.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue
        safe_messages.append({"role": role, "content": content[:MAX_HISTORY_CONTENT_CHARS]})
    return safe_messages


def ask_agent(message: str, context: dict, *, history: list[dict] | None = None) -> str:
    settings = get_settings()
    if not settings.deepseek_api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is not configured")
    client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(_safe_history(history))
    messages.append(
        {
            "role": "user",
            "content": f"平台上下文:\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n用户当前问题:\n{message}",
        }
    )
    response = client.chat.completions.create(
        model=settings.deepseek_model,
        messages=messages,
        temperature=0.7,
    )
    return response.choices[0].message.content or ""
