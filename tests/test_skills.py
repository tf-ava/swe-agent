"""验证技能发现和按需读取。"""

import tempfile
import unittest
from pathlib import Path

from swe_agent.skills import build_skill_tool, discover_skills, read_skill


class SkillTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "skills"
        self.root.mkdir()

    def write_skill(self, name, content):
        path = self.root / name / "SKILL.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_discover_and_read_current_body(self):
        header = "---\nname: review\ndescription: >\n  审阅代码\n---\n"
        path = self.write_skill("review", header + "原文")
        self.write_skill("test", "---\nname: test\ndescription: 补充测试\n---\n正文")
        self.write_skill("other/nested", "不应扫描更深的目录")
        skills = discover_skills(self.root)
        self.assertEqual(list(skills), ["review", "test"])
        self.assertEqual(skills["review"].description, "审阅代码")
        self.assertEqual(skills["review"].path, path)

        body = "新正文\n---\n保留分隔线\n"
        path.write_text(header + body, encoding="utf-8")
        self.assertEqual(read_skill(skills, "review"), body)
        with self.assertRaisesRegex(ValueError, "未知技能"):
            read_skill(skills, "../review")

    def test_disabled_empty_and_missing_directory(self):
        self.assertIsNone(build_skill_tool(None))
        self.assertIsNone(build_skill_tool(self.root))
        with self.assertRaises(FileNotFoundError):
            discover_skills(self.root / "missing")

    def test_invalid_header_identifies_file(self):
        for header in ("name: other\ndescription: 简介", "name: review", "name: ["):
            with self.subTest(header=header):
                path = self.write_skill("review", f"---\n{header}\n---\n正文")
                with self.assertRaises(ValueError) as error:
                    discover_skills(self.root)
                self.assertIn(str(path), str(error.exception))
