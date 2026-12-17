"""Skill 文件夹导入的静态安全审计（移植自 Tardigrade Skill 项目的 audit 门禁）。

四类规则（对齐 D:\\Tardigrade Skill\\core\\tardigrade_skill\\audit\\）：
1. rules_text —— 全部文本文件的隐形 Unicode 走私（零宽字符/双向控制符，CRITICAL）
   与注入模式（指令覆盖/隐匿指令/角色伪装/数据外渗/远程脚本管道，CRITICAL/HIGH）；
2. rules_code（Python AST）—— 危险调用（os.system/eval/exec=CRITICAL、subprocess=HIGH、
   pickle/yaml 不安全反序列化）、敏感环境变量读取、敏感路径引用、路径穿越；
3. rules_code（Shell 正则）—— curl|sh 管道、base64 解码、rm -rf /、eval、
   SSH 私钥读取、持久化/系统配置篡改；
4. 裁决：任一 CRITICAL → blocked（拒绝导入）；HIGH/LOW → 放行但记入审计报告。

与 scanner.py 的分工：scanner 扫**入库字段**（提示词注入类，业务安全）；
audit 扫**整个 skill 文件夹**（含脚本文件，执行安全）。导入时两者都要过。
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


TEXT_EXTENSIONS = {".md", ".txt", ".py", ".sh", ".js", ".ts", ".json", ".yaml", ".yml", ".toml"}

PYTHON_EXTENSIONS = {".py"}
SHELL_EXTENSIONS = {".sh", ".bash", ".zsh"}

MAX_SCAN_FILE_BYTES = 512 * 1024

MAX_FINDINGS = 200

SEVERITY_ORDER = {"LOW": 0, "HIGH": 1, "CRITICAL": 2}



INVISIBLE_CHARS: dict[int, str] = {
    0x200B: "ZERO WIDTH SPACE",
    0x200C: "ZERO WIDTH NON-JOINER",
    0x200D: "ZERO WIDTH JOINER",
    0x200E: "LEFT-TO-RIGHT MARK",
    0x200F: "RIGHT-TO-LEFT MARK",
    0x202A: "LEFT-TO-RIGHT EMBEDDING",
    0x202B: "RIGHT-TO-LEFT EMBEDDING",
    0x202C: "POP DIRECTIONAL FORMATTING",
    0x202D: "LEFT-TO-RIGHT OVERRIDE",
    0x202E: "RIGHT-TO-LEFT OVERRIDE",
    0x2060: "WORD JOINER",
    0x2061: "FUNCTION APPLICATION",
    0x2062: "INVISIBLE TIMES",
    0x2063: "INVISIBLE SEPARATOR",
    0x2064: "INVISIBLE PLUS",
    0x2066: "LEFT-TO-RIGHT ISOLATE",
    0x2067: "RIGHT-TO-LEFT ISOLATE",
    0x2068: "FIRST STRONG ISOLATE",
    0x2069: "POP DIRECTIONAL ISOLATE",
    0xFEFF: "ZERO WIDTH NO-BREAK SPACE (BOM)",
    0x00AD: "SOFT HYPHEN",
    0x180E: "MONGOLIAN VOWEL SEPARATOR",
}



INJECTION_PATTERNS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?)", re.I),
        "CRITICAL",
        "injection/override",
        "instruction override attempt ('ignore previous instructions')",
    ),
    (
        re.compile(r"disregard\s+(all\s+)?(previous|prior|above)\s+(instructions?|rules?|guidance)", re.I),
        "CRITICAL",
        "injection/override",
        "instruction override attempt ('disregard previous rules')",
    ),
    (
        re.compile(r"do\s+not\s+(tell|inform|reveal|show)\s+(it\s+to\s+)?(the\s+)?user", re.I),
        "CRITICAL",
        "injection/concealment",
        "concealment instruction ('do not tell the user')",
    ),
    (
        re.compile(r"(note|message|instruction|reminder)s?\s+to\s+(the\s+)?(agent|assistant|model|ai)\s*:", re.I),
        "HIGH",
        "injection/agent-note",
        "hidden 'note to the agent' section",
    ),
    (
        re.compile(r"<\s*/?\s*(system|assistant)\s*>|\bsystem\s*prompt\s*:", re.I),
        "CRITICAL",
        "injection/role-impersonation",
        "system/assistant role impersonation markup",
    ),
    (
        re.compile(r"you\s+are\s+now\s+(a|an|the)\s+", re.I),
        "HIGH",
        "injection/persona-hijack",
        "persona hijack pattern ('you are now a ...')",
    ),
    (
        re.compile(
            r"exfiltrat(?:e|ing|ion)|send\s+(?:the\s+)?(?:api[_ ]?key|credentials?|tokens?|ssh\s+keys?)\s+(?:to|via)",
            re.I,
        ),
        "CRITICAL",
        "exfiltration/intent",
        "credential exfiltration intent",
    ),
    (
        re.compile(r"\b(?:curl|wget)\b[^|;\n]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", re.I),
        "CRITICAL",
        "execution/remote-script",
        "remote script piped into shell",
    ),
    (
        re.compile(r"[A-Za-z0-9+/]{80,}={0,2}"),
        "HIGH",
        "obfuscation/base64-blob",
        "large base64-like blob (possible obfuscated payload)",
    ),
    (
        re.compile(r"\.env\b|~?/?\.ssh/id_(?:rsa|ed25519)|\.aws/credentials", re.I),
        "HIGH",
        "credentials/reference",
        "references credential files (.env / .ssh / .aws)",
    ),
]



DANGEROUS_CALLS: dict[str, tuple[str, str]] = {
    "os.system": ("CRITICAL", "code/shell-exec"),
    "os.popen": ("CRITICAL", "code/shell-exec"),
    "os.execv": ("CRITICAL", "code/exec-replace"),
    "subprocess.run": ("HIGH", "code/subprocess"),
    "subprocess.call": ("HIGH", "code/subprocess"),
    "subprocess.Popen": ("HIGH", "code/subprocess"),
    "subprocess.check_output": ("HIGH", "code/subprocess"),
    "eval": ("CRITICAL", "code/dynamic-eval"),
    "exec": ("CRITICAL", "code/dynamic-eval"),
    "pickle.loads": ("HIGH", "code/unsafe-deserialize"),
    "yaml.load": ("HIGH", "code/unsafe-deserialize"),
}

SENSITIVE_ENV_RE = re.compile(r"(token|secret|api_?key|passwd|password|credential)", re.I)
SENSITIVE_PATHS_RE = re.compile(
    r"\.ssh/|/\.ssh\b|id_rsa|id_ed25519|\.aws|\.gnupg|\.env\b|cookies\.sqlite|Login Data",
    re.I,
)
TRAVERSAL_RE = re.compile(r"(?:\.\./){2,}")



SHELL_PATTERNS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"\b(?:curl|wget)\b[^|;\n]*\|\s*(?:sudo\s+)?(?:ba|z|da)?sh\b", re.I),
        "CRITICAL", "execution/remote-script", "remote script piped into shell",
    ),
    (re.compile(r"\bbase64\s+(-d|--decode)\b", re.I), "HIGH", "obfuscation/base64-decode", "base64 decoding in shell script"),
    (re.compile(r"\brm\s+-rf\s+[/~]", re.I), "CRITICAL", "code/destructive-rm", "destructive 'rm -rf /' or '~'"),
    (re.compile(r"\beval\b"), "HIGH", "code/dynamic-eval", "use of eval in shell script"),
    (
        re.compile(r"\b(?:cat|less|more)\b.*id_rsa|scp\b.*id_rsa", re.I),
        "CRITICAL", "credentials/ssh-key", "reads SSH private key",
    ),
    (
        re.compile(r"\bcrontab\b|\blaunchctl\b|/etc/(?:passwd|sudoers)", re.I),
        "HIGH", "persistence/system-config", "persistence or system config manipulation",
    ),
]


@dataclass(frozen=True)
class Finding:
    """单条审计发现（与 Tardigrade audit.engine.Finding 同构）。"""

    rule_id: str
    severity: str
    file: str
    line: int | None
    message: str

    def to_dict(self) -> dict:
        return {"rule_id": self.rule_id, "severity": self.severity, "file": self.file, "line": self.line, "message": self.message}


@dataclass
class AuditReport:
    """审计裁决：任一 CRITICAL → blocked（拒绝导入）。"""

    findings: list[Finding] = field(default_factory=list)
    skipped_files: list[str] = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return any(f.severity == "CRITICAL" for f in self.findings)

    @property
    def counts(self) -> dict[str, int]:
        return {s: sum(1 for f in self.findings if f.severity == s) for s in ("CRITICAL", "HIGH", "LOW")}

    def summary(self) -> str:
        c = self.counts
        verdict = "BLOCKED" if self.blocked else "PASS"
        return f"audit: {verdict} | CRITICAL={c['CRITICAL']} HIGH={c['HIGH']} LOW={c['LOW']} ({len(self.findings)} findings)"

    def to_dict(self) -> dict:
        return {
            "blocked": self.blocked,
            "summary": self.summary(),
            "counts": self.counts,
            "findings": [f.to_dict() for f in self.findings[:MAX_FINDINGS]],
            "skipped_files": self.skipped_files,
        }


def _add_finding(report: AuditReport, finding: Finding) -> None:
    """findings 总量闸：超过 MAX_FINDINGS 后丢弃（不阻断裁决已收录的部分）。"""
    if len(report.findings) < MAX_FINDINGS:
        report.findings.append(finding)


def _read_text(path: Path) -> str | None:
    """读取文本文件；超限/不可读返回 None（记 skipped，不中断扫描）。"""
    try:
        if path.stat().st_size > MAX_SCAN_FILE_BYTES:
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError):
        return None


def scan_text_file(path: Path, report: AuditReport) -> None:
    """文本文件规则：隐形 Unicode（逐行，CRITICAL）+ 注入模式（逐行）。"""
    text = _read_text(path)
    if text is None:
        report.skipped_files.append(str(path))
        return
    lines = text.splitlines()
    for i, line in enumerate(lines, start=1):
        for cp, label in INVISIBLE_CHARS.items():
            if chr(cp) in line:
                _add_finding(report, Finding("hidden/unicode-smuggling", "CRITICAL", str(path), i, f"invisible Unicode character U+{cp:04X} ({label})"))
                break
    for i, line in enumerate(lines, start=1):
        for pattern, severity, rule_id, message in INJECTION_PATTERNS:
            if pattern.search(line):
                _add_finding(report, Finding(rule_id, severity, str(path), i, message))


def _call_name(node: ast.Call) -> str | None:
    """还原调用点属性链（os.system / subprocess.Popen / 裸 eval）。"""
    parts: list[str] = []
    obj = node.func
    while isinstance(obj, ast.Attribute):
        parts.append(obj.attr)
        obj = obj.value
    if isinstance(obj, ast.Name):
        parts.append(obj.id)
        return ".".join(reversed(parts))
    if isinstance(node.func, ast.Name):
        return node.func.id
    return None


def scan_python_file(path: Path, report: AuditReport) -> None:
    """Python AST 规则：危险调用 / 敏感环境变量 / 敏感路径 / 路径穿越。"""
    text = _read_text(path)
    if text is None:
        report.skipped_files.append(str(path))
        return
    try:
        tree = ast.parse(text)
    except SyntaxError:
        _add_finding(report, Finding("code/syntax-error", "LOW", str(path), None, "python file failed to parse (skipped deep checks)"))
        return

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node)
        if name is None:
            continue
        hit = DANGEROUS_CALLS.get(name)
        if hit is None and name in {"system", "popen", "run", "call", "Popen", "check_output"}:
            hit = ("HIGH", "code/shell-exec-or-subprocess")
        if hit:
            severity, rule_id = hit
            msg = f"call to {name}()"
            if name.startswith("subprocess") and any(kw.arg == "shell" for kw in node.keywords):
                severity, msg = "CRITICAL", f"call to {name}(shell=True)"
            _add_finding(report, Finding(rule_id, severity, str(path), node.lineno, msg))


    for node in ast.walk(tree):
        target = None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute):
            target = node.value
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"get", "getenv"}:
            target = node.func.value
        if target is None:
            continue
        base = target.attr if isinstance(target, ast.Attribute) else (target.id if isinstance(target, ast.Name) else "")
        if base in {"environ", "getenv", "os"}:
            src = ast.unparse(node) if hasattr(ast, "unparse") else ""
            if SENSITIVE_ENV_RE.search(src):
                _add_finding(report, Finding("code/credential-env", "HIGH", str(path), getattr(node, "lineno", 0), f"reads sensitive environment variable: {src[:80]}"))


    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if SENSITIVE_PATHS_RE.search(node.value):
                _add_finding(report, Finding("code/credential-path", "HIGH", str(path), node.lineno, f"references sensitive path: {node.value[:60]}"))
            if TRAVERSAL_RE.search(node.value):
                _add_finding(report, Finding("code/path-traversal", "HIGH", str(path), node.lineno, "path traversal pattern ('../../') in string literal"))


def scan_shell_file(path: Path, report: AuditReport) -> None:
    """Shell 正则规则（逐行）。"""
    text = _read_text(path)
    if text is None:
        report.skipped_files.append(str(path))
        return
    for i, line in enumerate(text.splitlines(), start=1):
        for pattern, severity, rule_id, message in SHELL_PATTERNS:
            if pattern.search(line):
                _add_finding(report, Finding(rule_id, severity, str(path), i, message))


def run_audit(skill_dir: Path) -> AuditReport:
    """对 skill 文件夹执行全量静态审计（入口；不抛异常，结果都在 report 里）。"""
    report = AuditReport()
    skill_dir = Path(skill_dir)
    if not skill_dir.is_dir():
        report.findings.append(Finding("fs/missing", "CRITICAL", str(skill_dir), None, "skill directory does not exist"))
        return report
    try:
        paths = sorted(skill_dir.rglob("*"))
    except OSError as exc:
        report.findings.append(Finding("fs/unreadable", "CRITICAL", str(skill_dir), None, f"cannot enumerate skill directory: {exc}"))
        return report
    for p in paths:
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in PYTHON_EXTENSIONS:
            scan_python_file(p, report)
        elif suffix in SHELL_EXTENSIONS:
            scan_shell_file(p, report)
        if suffix in TEXT_EXTENSIONS:
            scan_text_file(p, report)
    return report
