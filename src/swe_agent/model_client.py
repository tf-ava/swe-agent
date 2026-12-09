"""通过 Responses API 发送一次非流式请求，供主对话和历史摘要共用。"""

import os
from dataclasses import dataclass
from typing import Any

from dotenv import dotenv_values
from openai import AsyncOpenAI

from swe_agent.config import AppPaths, ConfigError, SessionConfig


@dataclass(slots=True)
class ModelReply:
    output: list[dict[str, Any]]
    status: str
    usage: dict[str, Any] | None
    incomplete_reason: str | None
    error: dict[str, Any] | None


def _api_key(name: str, paths: AppPaths) -> str:
    key = os.environ.get(name)
    if not key or not key.strip():
        try:
            values = dotenv_values(paths.env_file, encoding="utf-8-sig", interpolate=False)
        except (OSError, UnicodeError) as exc:
            raise ConfigError(f"无法读取密钥文件：{paths.env_file}") from exc
        key = values.get(name)
    if not key or not key.strip():
        raise ConfigError(f"请在进程环境或 {paths.env_file} 中设置 {name}")
    return key.strip()


async def request_model(
    config: SessionConfig,
    paths: AppPaths,
    input_items: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    summary: bool = False,
) -> ModelReply:
    """使用本轮配置发送准备好的输入，按服务返回的顺序保留输出项。"""
    params: dict[str, Any] = {
        "model": config.compress_model if summary else config.model,
        "input": input_items,
        "store": False,
    }
    if not summary:
        # 主对话由本地历史续接；推理模型需要随输出返回可回传的推理项。
        params["include"] = ["reasoning.encrypted_content"]
        if tools:
            params.update(tools=tools, tool_choice="auto")
        if config.reasoning_effort is not None:
            params["reasoning"] = {"effort": config.reasoning_effort}

    async with AsyncOpenAI(base_url=config.base_url, api_key=_api_key(config.api_key_env, paths)) as client:
        response = await client.responses.create(**params)

    if response.status is None:
        raise ValueError("模型服务返回的响应缺少 status")
    return ModelReply(
        output=[item.to_dict(mode="json") for item in response.output],
        status=response.status,
        usage=response.usage.to_dict() if response.usage is not None else None,
        incomplete_reason=response.incomplete_details.reason if response.incomplete_details else None,
        error=response.error.to_dict() if response.error else None,
    )
