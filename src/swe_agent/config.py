"""定义配置结构和数据路径；导入模块或读取配置时不会创建文件。"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Mapping
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    field_validator,
    model_validator,
)

from swe_agent.tools_new.catalog import BUILTIN_TOOLS


class ConfigError(ValueError):
    """应用路径或配置文件无效。"""


@dataclass(frozen=True, slots=True)
class AppPaths:
    """应用共用的数据路径，与各个 session 的工作目录无关。"""

    data_dir: Path

    @property
    def config_file(self) -> Path:
        return self.data_dir / "config.toml"

    @property
    def env_file(self) -> Path:
        return self.data_dir / ".env"

    @property
    def database_file(self) -> Path:
        return self.data_dir / "sessions.sqlite3"


def resolve_app_paths() -> AppPaths:
    """先从启动环境确定数据目录，再由调用方读取配置和 .env 文件。"""
    configured = os.environ.get("SWE_AGENT_HOME")
    if configured is None:
        data_dir = Path.home() / ".sweagent"
    else:
        if not configured.strip():
            raise ConfigError("SWE_AGENT_HOME must not be empty")
        data_dir = Path(configured).expanduser()
        if not data_dir.is_absolute():
            raise ConfigError("SWE_AGENT_HOME must be an absolute path")

    return AppPaths(data_dir=data_dir.resolve())


NonEmptyString = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
PositiveInteger = Annotated[int, Field(gt=0)]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]


class MCPServer(BaseModel):
    """本地 stdio 服务的启动方式。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    command: NonEmptyString
    args: tuple[str, ...] = Field(default=(), strict=False)


class MCPTools(BaseModel):
    """会话启用的工具及免审批范围，均使用服务提供的原始工具名。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    tools: Annotated[tuple[NonEmptyString, ...], Field(strict=False)] | None = None
    auto_approve: tuple[NonEmptyString, ...] = Field(default=(), strict=False)

    @model_validator(mode="after")
    def check_auto_approve(self) -> "MCPTools":
        if self.tools is not None and not set(self.auto_approve).issubset(self.tools):
            raise ValueError("免审批的 MCP 工具必须在启用列表中")
        return self


class SessionConfig(BaseModel):
    """会话和本轮快照共用的配置。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    model: NonEmptyString
    reasoning_effort: ReasoningEffort | None = None
    base_url: NonEmptyString
    api_key_env: Annotated[str, StringConstraints(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]
    compress_model: NonEmptyString
    context_token_limit: PositiveInteger
    keep_recent_messages: PositiveInteger
    max_steps: PositiveInteger
    max_subagents: int = Field(default=0, ge=0)
    auto_approve_level: Literal["none", "low", "medium", "high"]
    system_prompt_file: NonEmptyString | None = None
    skill_dir: NonEmptyString | None = None
    sandbox_image: NonEmptyString | None = None
    sandbox_read_only: bool = True
    sandbox_network: bool = False
    load_project_instructions: bool
    enabled_builtin_tools: tuple[NonEmptyString, ...]
    mcp: dict[NonEmptyString, MCPTools] = Field(default_factory=dict)

    @field_validator("enabled_builtin_tools", mode="before")
    @classmethod
    def freeze_tool_names(cls, value: object) -> object:
        # TOML 和 JSON 中的数组读作 list，配置快照里用不可变的 tuple。
        return tuple(value) if isinstance(value, list) else value

    @field_validator("enabled_builtin_tools")
    @classmethod
    def validate_tool_names(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        for name in names:
            if name not in BUILTIN_TOOLS:
                raise ValueError(f"未知内置工具：{name}")
        if len(set(names)) != len(names):
            raise ValueError("内置工具名重复")
        return names

    def system_prompt_path(self, paths: AppPaths) -> Path | None:
        """相对路径从 config.toml 所在目录算起。读取文件由上下文模块负责。"""
        if self.system_prompt_file is None:
            return None
        return paths.data_dir / Path(self.system_prompt_file).expanduser()

    def skill_dir_path(self, paths: AppPaths) -> Path | None:
        if self.skill_dir is None:
            return None
        return paths.data_dir / Path(self.skill_dir).expanduser()

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        try:
            parsed = urlsplit(value)
            _ = parsed.port  # 读取该属性时会同时检查端口是否合法。
        except ValueError as exc:
            raise ValueError("base_url must be a valid HTTP(S) URL") from exc
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or any(char.isspace() for char in value)
        ):
            raise ValueError("base_url must be a valid HTTP(S) URL")
        return value


class AppConfig(BaseModel):
    """配置文件的内容；其中的默认配置只在创建 session 时复制使用。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    session_defaults: SessionConfig
    mcp_servers: dict[NonEmptyString, MCPServer] = Field(default_factory=dict)

    def mcp_server(self, name: str) -> MCPServer:
        if name not in self.mcp_servers:
            raise ConfigError(f"未在 config.toml 中定义 MCP 服务：{name}")
        return self.mcp_servers[name]

    @model_validator(mode="after")
    def check_default_servers(self) -> "AppConfig":
        for name in self.session_defaults.mcp:
            self.mcp_server(name)
        return self


def load_app_config(paths: AppPaths) -> AppConfig:
    """读取并校验 config.toml，不创建或修复文件和目录。

    MODEL、MAX_STEPS 等普通环境变量不参与配置合并。
    模型模块在发起请求时读取密钥。
    """
    try:
        content = paths.config_file.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise ConfigError(
            f"Configuration file not found: {paths.config_file}. "
            "Run 'swe-agent init' first."
        ) from exc
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Cannot read configuration file: {paths.config_file}") from exc

    try:
        data = tomllib.loads(content)
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {paths.config_file}: {exc}") from exc

    try:
        return AppConfig.model_validate(data)
    except ValidationError as exc:
        # 只报告出错字段和原因，不回显可能包含敏感信息的输入值。
        details = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors(include_input=False)
        )
        raise ConfigError(f"Invalid configuration in {paths.config_file}: {details}") from exc


def apply_config_overrides(
    config: SessionConfig, overrides: Mapping[str, object]
) -> SessionConfig:
    """合并显式指定的设置。MCP 按服务更新，传 None 关闭该服务。"""
    changes = dict(overrides)
    if isinstance(changes.get("mcp"), dict):
        servers = dict(config.mcp)
        for name, settings in changes["mcp"].items():
            if settings is None:
                servers.pop(name, None)
            else:
                servers[name] = settings
        changes["mcp"] = servers
    return SessionConfig.model_validate(config.model_dump() | changes)


def build_turn_config(
    config: SessionConfig, *, model: str | None = None, reasoning_effort: ReasoningEffort | None = None,
) -> SessionConfig:
    """在会话配置上应用本轮指定的模型和推理强度。"""
    options = {"model": model, "reasoning_effort": reasoning_effort}
    return apply_config_overrides(config, {key: value for key, value in options.items() if value is not None})
