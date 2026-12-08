"""从技能目录读取简介，按名称加载 SKILL.md 正文。"""

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, TextIO

import yaml
from pydantic import BaseModel, ConfigDict, Field

from swe_agent.tools_new.execution import execute_tool
from swe_agent.tools_new.spec import ToolEnvironment, ToolSpec, function_tool_schema


@dataclass(frozen=True, slots=True)
class Skill:
    path: Path
    description: str


def _read_description(stream: TextIO, path: Path) -> str:
    """读完 YAML 文件头，将读取位置留在正文开头。"""
    if stream.readline().rstrip() != "---":
        raise ValueError(f"{path} 缺少 YAML 文件头")
    lines = []
    for line in stream:
        if line.rstrip() == "---":
            break
        lines.append(line)
    else:
        raise ValueError(f"{path} 的 YAML 文件头缺少结束标记 ---")

    try:
        header = yaml.safe_load("".join(lines))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path} 的 YAML 文件头无效：{exc}") from exc
    if not isinstance(header, dict) or header.get("name") != path.parent.name:
        raise ValueError(f"{path} 的 name 必须与目录名 {path.parent.name} 一致")
    description = header.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError(f"{path} 的 description 必须是非空字符串")
    return description.strip()


def _read_skill_file(path: Path, *, body: bool) -> str:
    # 路径固定为 <技能根目录>/<名称>/SKILL.md。每次打开前检查，防止发现后链接发生变化。
    target = path.resolve(strict=True)
    if not target.is_relative_to(path.parent.parent):
        raise ValueError(f"{path} 指向技能目录之外")
    if not target.is_file():
        raise ValueError(f"{path} 必须是普通文件")
    try:
        with target.open(encoding="utf-8-sig") as stream:
            description = _read_description(stream, path)
            return stream.read() if body else description
    except UnicodeError as exc:
        raise ValueError(f"{path} 需要使用 UTF-8 编码") from exc


def discover_skills(root: Path | None) -> dict[str, Skill]:
    if root is None:
        return {}

    skills = {}
    for directory in sorted(root.resolve(strict=True).iterdir()):
        path = directory / "SKILL.md"
        if not directory.is_dir() or not path.exists():
            continue
        skills[directory.name] = Skill(path, _read_skill_file(path, body=False))
    return skills


def read_skill(skills: dict[str, Skill], name: str) -> str:
    if name not in skills:
        raise ValueError(f"未知技能：{name}")
    return _read_skill_file(skills[name].path, body=True)


class LoadSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(description="可用技能列表中的名称。")


def build_skill_tool(root: Path | None) -> ToolSpec | None:
    skills = discover_skills(root)
    if not skills:
        return None

    async def load_skill(_environment: ToolEnvironment, name: str) -> dict[str, Any]:
        try:
            content = read_skill(skills, name)
        except (OSError, ValueError) as exc:
            return {"success": False, "error": str(exc)}
        return {"success": True, "path": str(skills[name].path), "content": content}

    descriptions = "\n".join(f"- {name}：{skill.description}" for name, skill in skills.items())
    return ToolSpec(
        schema=function_tool_schema(
            "load_skill", f"任务与某项技能匹配时，按名称读取该技能的完整说明。\n可用技能：\n{descriptions}",
            LoadSkillArgs,
        ),
        execute=partial(execute_tool, LoadSkillArgs, load_skill),
        effect="read",
        risk_level="low",
    )
