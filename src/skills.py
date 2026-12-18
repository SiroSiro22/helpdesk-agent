"""Tính năng #5: Bộ nạp Agent Skills theo chuẩn Progressive Disclosure 3 mức.

- Mức 1 (Discovery): Chỉ nạp `name` + `description` vào <available_skills> trong System Prompt tĩnh.
- Mức 2 (Activation): Agent gọi `siro_load_skill(skill_name)` để đọc thân `SKILL.md`.
- Mức 3 (Execution): Agent gọi `siro_load_skill(skill_name, resource_path)` đọc `references/...`
  hoặc gọi `siro_run_return_verifier(...)` chạy script xác định.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SKILLS_DIR = PROJECT_ROOT / "skills"


@dataclass(frozen=True)
class SkillMeta:
    name: str
    description: str
    allowed_tools: tuple[str, ...]
    skill_dir: Path


def _parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    """Parse YAML frontmatter tối giản không cần thêm thư viện bên ngoài."""
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, flags=re.DOTALL)
    if not match:
        return {}, text

    raw_fm, body = match.group(1), match.group(2)
    meta: dict[str, str] = {}
    current_key: str | None = None
    buf: list[str] = []

    for line in raw_fm.splitlines():
        if re.match(r"^[a-zA-Z0-9_-]+:\s*", line):
            if current_key is not None:
                meta[current_key] = " ".join(x.strip() for x in buf if x.strip())
            key, val = line.split(":", 1)
            current_key = key.strip()
            val = val.strip()
            buf = [] if val in (">", "|", "") else [val]
        elif current_key is not None:
            buf.append(line.strip())

    if current_key is not None:
        meta[current_key] = " ".join(x.strip() for x in buf if x.strip())
    return meta, body.strip()


def discover_skills(skills_dir: Path = DEFAULT_SKILLS_DIR) -> list[SkillMeta]:
    """Mức 1 (Discovery): Quét thư mục skills/*/SKILL.md lấy metadata gọn nhẹ."""
    if not skills_dir.is_dir():
        return []
    found: list[SkillMeta] = []
    for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
        meta, _ = _parse_frontmatter(skill_md.read_text(encoding="utf-8"))
        name = meta.get("name") or skill_md.parent.name
        description = meta.get("description", "").strip()
        allowed_raw = meta.get("allowed-tools", "")
        allowed = tuple(t.strip() for t in allowed_raw.split(",") if t.strip())
        found.append(
            SkillMeta(
                name=name,
                description=description,
                allowed_tools=allowed,
                skill_dir=skill_md.parent,
            )
        )
    return found


def render_skill_catalog(skills: list[SkillMeta]) -> str:
    """Sinh block <available_skills> ngắn gọn, thứ tự cố định để giữ nguyên Prefix Cache."""
    if not skills:
        return "<available_skills>(none)</available_skills>"
    lines = ["<available_skills>"]
    for s in skills:
        lines.append(f"- {s.name}: {s.description}")
    lines.append("</available_skills>")
    return "\n".join(lines)


def load_skill_content(
    skill_name: str,
    resource_path: str | None = None,
    *,
    skills_dir: Path = DEFAULT_SKILLS_DIR,
) -> dict[str, Any]:
    """Mức 2 & 3: Đọc SKILL.md hoặc tài nguyên trong references/ (chặn path traversal tuyệt đối)."""
    skills = {s.name: s for s in discover_skills(skills_dir)}
    name = (skill_name or "").strip()
    if name not in skills:
        return {
            "ok": False,
            "error": "skill_not_found",
            "hint": f"Skill '{name}' không tồn tại. Các skill khả dụng: {', '.join(sorted(skills))}.",
        }

    skill_root = skills[name].skill_dir.resolve()
    rel = (resource_path or "SKILL.md").strip()
    target = (skill_root / rel).resolve()

    # Chặn path traversal (../, đường dẫn ngoài thư mục skill)
    if not target.is_relative_to(skill_root):
        return {
            "ok": False,
            "error": "path_outside_skill_sandbox",
            "hint": "Chỉ được đọc file nằm trong thư mục của skill (ví dụ: 'SKILL.md' hoặc 'references/return-policy.md').",
        }

    if not target.is_file():
        available = sorted(
            p.relative_to(skill_root).as_posix()
            for p in skill_root.rglob("*.md")
            if p.is_file()
        )
        return {
            "ok": False,
            "error": "skill_resource_not_found",
            "hint": f"Không tìm thấy '{rel}' trong skill '{name}'. Các file khả dụng: {', '.join(available)}.",
        }

    content = target.read_text(encoding="utf-8")
    return {
        "ok": True,
        "skill": name,
        "path": target.relative_to(skill_root).as_posix(),
        "chars": len(content),
        "content": content,
    }
