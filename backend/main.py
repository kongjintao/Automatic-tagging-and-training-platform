from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MODEL = "deepseek-v4-flash"
DEEPSEEK_CHAT_URL = "https://api.deepseek.com/chat/completions"
MAX_MESSAGE_CHARS = 4000


SYSTEM_PROMPT = """
你是视觉任务自动化训练与标注平台的 AI Training Agent。

职责：
1. 根据数据集统计、标注质量、训练配置和训练日志给出具体建议。
2. 推荐目标检测或图像分割模型、学习率、batch size、epoch 和数据增强策略。
3. 诊断训练异常，例如过拟合、欠拟合、类别不均衡、标注错误、学习率不合适。
4. 不要编造平台上下文里没有提供的指标。
5. 涉及启动训练、删除数据、覆盖配置时，只能建议用户确认，不能假装已经执行。

回复要求：
- 使用中文。
- 只能基于平台上下文回答；上下文没有的数据必须明确说明缺失。
- 给出可执行建议，但不能声称已经执行任何平台操作。
- 如果上下文不足，明确说明还需要哪些数据。
- 必须使用以下固定格式：
  ### 结论摘要
  用 1 到 3 句话概括判断。
  ### 主要发现
  用项目符号列出关键证据；没有证据时写“暂无足够上下文”。
  ### 建议
  用项目符号给出可执行建议。
  ### 风险等级
  只能填写 low、medium、high 三者之一，并说明原因。
  ### 需用户确认
  如果建议涉及创建训练、启动训练、停止训练、删除、覆盖配置或部署，写“需要”；否则写“不需要”。
""".strip()


@dataclass(frozen=True)
class AgentRequest:
    message: str
    dataset_id: str | None
    training_job_id: str | None
    context: dict[str, Any]


class AgentConfigError(RuntimeError):
    pass


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def json_response(handler: BaseHTTPRequestHandler, status: HTTPStatus, payload: dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    handler.send_response(status.value)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
    handler.send_header("Access-Control-Allow-Headers", "Content-Type")
    handler.end_headers()
    handler.wfile.write(body)


def parse_json_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    content_length = handler.headers.get("Content-Length")
    if not content_length:
        raise ValueError("请求体不能为空")

    try:
        body_size = int(content_length)
    except ValueError as exc:
        raise ValueError("Content-Length 无效") from exc

    if body_size <= 0:
        raise ValueError("请求体不能为空")
    if body_size > 128 * 1024:
        raise ValueError("请求体过大")

    raw_body = handler.rfile.read(body_size)
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("请求体必须是 JSON") from exc

    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    return payload


def parse_agent_request(payload: dict[str, Any]) -> AgentRequest:
    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("message 不能为空")

    message = message.strip()
    if len(message) > MAX_MESSAGE_CHARS:
        raise ValueError(f"message 不能超过 {MAX_MESSAGE_CHARS} 个字符")

    dataset_id = payload.get("dataset_id")
    if dataset_id is not None and not isinstance(dataset_id, str):
        raise ValueError("dataset_id 必须是字符串")

    training_job_id = payload.get("training_job_id")
    if training_job_id is not None and not isinstance(training_job_id, str):
        raise ValueError("training_job_id 必须是字符串")

    context = payload.get("context", {})
    if context is None:
        context = {}
    if not isinstance(context, dict):
        raise ValueError("context 必须是对象")

    return AgentRequest(
        message=message,
        dataset_id=dataset_id,
        training_job_id=training_job_id,
        context=context,
    )


def get_demo_dataset_context(dataset_id: str | None) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id or "demo-dataset",
        "task_types": ["object_detection", "segmentation"],
        "images": 1248,
        "annotated_images": 473,
        "annotation_instances": 3562,
        "classes": {
            "目标A": 1560,
            "目标B": 980,
            "目标C": 710,
            "背景": 180,
            "其他": 132,
        },
        "quality_checks": {
            "empty_annotation_images": 21,
            "tiny_boxes": 48,
            "out_of_bounds_boxes": 0,
            "duplicate_boxes": 13,
            "class_imbalance": "目标A 数量约为 其他 类别的 11.8 倍",
        },
        "storage_size": "2.4 GB",
    }


def get_demo_training_context(training_job_id: str | None) -> dict[str, Any]:
    return {
        "training_job_id": training_job_id or "latest",
        "selected_task": "object_detection",
        "selected_model": "yolov8",
        "config": {
            "learning_rate": 0.001,
            "batch_size": 16,
            "epochs": 50,
            "optimizer": "AdamW",
            "augmentation": ["flip", "color_jitter", "mosaic"],
        },
        "latest_metrics": {
            "train_loss": 0.342,
            "val_loss": 0.488,
            "mAP50": 0.742,
            "mAP50_95": 0.516,
        },
        "recent_logs": [
            "Epoch 12/50 train_loss=0.342 val_loss=0.488 mAP50=0.742",
            "类别 其他 的召回率低于 0.40，可能存在类别样本不足",
            "验证集 loss 连续 3 轮下降缓慢",
        ],
    }


def build_platform_context(request: AgentRequest) -> dict[str, Any]:
    context = {
        "dataset": get_demo_dataset_context(request.dataset_id),
        "training": get_demo_training_context(request.training_job_id),
    }
    if request.context:
        context["frontend_context"] = request.context
    return context


def call_deepseek(message: str, platform_context: dict[str, Any]) -> str:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise AgentConfigError("缺少 DEEPSEEK_API_KEY。请在 backend/.env 或系统环境变量中配置。")

    model = os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "平台上下文：\n"
                    f"{json.dumps(platform_context, ensure_ascii=False, indent=2)}\n\n"
                    "用户问题：\n"
                    f"{message}"
                ),
            },
        ],
        "temperature": 1.0,
        "max_tokens": 1200,
    }

    request = urllib.request.Request(
        DEEPSEEK_CHAT_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"DeepSeek API 返回 {exc.code}: {error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"无法连接 DeepSeek API: {exc.reason}") from exc

    try:
        data = json.loads(response_body)
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("DeepSeek API 响应格式异常") from exc


class AgentHandler(BaseHTTPRequestHandler):
    server_version = "VisionAgentBackend/0.1"

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT.value)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/api/health":
            json_response(
                self,
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "vision-training-agent",
                    "deepseek_configured": bool(os.getenv("DEEPSEEK_API_KEY", "").strip()),
                    "model": os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
                    "endpoints": {
                        "health": "GET /api/health",
                        "agent_chat": "POST /api/agent/chat",
                    },
                },
            )
            return

        if self.path == "/api/agent/chat":
            json_response(
                self,
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "message": "此接口服务已启动。聊天需要使用 POST JSON 调用，而不是直接在浏览器地址栏打开。",
                    "example": {
                        "method": "POST",
                        "url": "http://127.0.0.1:8000/api/agent/chat",
                        "body": {
                            "message": "帮我分析当前数据集适合使用什么模型",
                            "dataset_id": "demo-dataset",
                            "training_job_id": "latest",
                        },
                    },
                },
            )
            return

        json_response(self, HTTPStatus.NOT_FOUND, {"error": "未找到接口"})

    def do_POST(self) -> None:
        if self.path != "/api/agent/chat":
            json_response(self, HTTPStatus.NOT_FOUND, {"error": "未找到接口"})
            return

        try:
            payload = parse_json_body(self)
            agent_request = parse_agent_request(payload)
            platform_context = build_platform_context(agent_request)
            answer = call_deepseek(agent_request.message, platform_context)
        except ValueError as exc:
            json_response(self, HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except AgentConfigError as exc:
            json_response(self, HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
            return
        except RuntimeError as exc:
            json_response(self, HTTPStatus.BAD_GATEWAY, {"error": str(exc)})
            return
        except Exception:
            json_response(self, HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "服务内部错误"})
            return

        json_response(
            self,
            HTTPStatus.OK,
            {
                "answer": answer,
                "model": os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL),
            },
        )

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))


def main() -> None:
    load_dotenv(BASE_DIR / ".env")

    host = os.getenv("HOST", DEFAULT_HOST)
    try:
        port = int(os.getenv("PORT", str(DEFAULT_PORT)))
    except ValueError:
        port = DEFAULT_PORT

    server = ThreadingHTTPServer((host, port), AgentHandler)
    print(f"Agent backend running at http://{host}:{port}")
    print("Health check: http://127.0.0.1:8000/api/health")
    server.serve_forever()


if __name__ == "__main__":
    main()
