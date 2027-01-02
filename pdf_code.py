"""Structural + multi-signal code language classifier for PDF code blocks."""

from __future__ import annotations

import ast
import json
import re
import tomllib
import xml.etree.ElementTree as ET
from collections import Counter

import yaml

CODE_RULE_LINE_RE = re.compile(r"^[=\-~_*]{10,}$")

CODE_LANG_ALIASES: dict[str, str] = {
    "yml": "yaml",
    "yaml": "yaml",
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
    "bash": "bash",
    "console": "bash",
    "terminal": "bash",
    "shell-session": "bash",
    "py": "python",
    "py3": "python",
    "python": "python",
    "python3": "python",
    "js": "javascript",
    "jsx": "javascript",
    "node": "javascript",
    "javascript": "javascript",
    "ts": "typescript",
    "tsx": "typescript",
    "typescript": "typescript",
    "c": "c",
    "h": "c",
    "c++": "cpp",
    "cc": "cpp",
    "cxx": "cpp",
    "hpp": "cpp",
    "cpp": "cpp",
    "c#": "csharp",
    "cs": "csharp",
    "csharp": "csharp",
    "java": "java",
    "go": "go",
    "golang": "go",
    "rs": "rust",
    "rust": "rust",
    "rb": "ruby",
    "ruby": "ruby",
    "php": "php",
    "sql": "sql",
    "json": "json",
    "jsonc": "json",
    "html": "html",
    "htm": "html",
    "xml": "xml",
    "svg": "xml",
    "css": "css",
    "scss": "css",
    "toml": "toml",
    "ini": "ini",
    "cfg": "ini",
    "conf": "ini",
    "docker": "dockerfile",
    "dockerfile": "dockerfile",
    "ps": "powershell",
    "ps1": "powershell",
    "pwsh": "powershell",
    "powershell": "powershell",
    "diff": "diff",
    "patch": "diff",
    "make": "makefile",
    "mk": "makefile",
    "makefile": "makefile",
    "tf": "hcl",
    "hcl": "hcl",
    "terraform": "hcl",
    "md": "markdown",
    "markdown": "markdown",
    "text": "",
    "plaintext": "",
    "plain": "",
    "txt": "",
    "none": "",
    "code": "",
    "output": "",
}

YAML_KV_RE = re.compile(r"^\s*(?:-\s+)?[A-Za-z0-9_.-]+:\s*(?:\S|$)")
_YAML_KEY_IDENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_YAML_ACTIONS_RE = re.compile(
    r"(?:^\s*(?:-\s+)?(?:runs-on|uses|steps|jobs|workflow_dispatch|workflow_call|pull_request|permissions|"
    r"strategy|matrix|needs|defaults|concurrency|outputs|inputs|secrets|apiVersion|kind|metadata|spec|"
    r"services|volumes|containers|ports|environment|deploy|replicas):|\$\{\{[^}\n]+\}\})",
    re.MULTILINE,
)
_DOCKERFILE_RE = re.compile(
    r"^\s*(?:FROM|RUN|WORKDIR|COPY|ADD|ENV|ARG|EXPOSE|ENTRYPOINT|CMD|LABEL|USER|VOLUME|HEALTHCHECK|SHELL|STOPSIGNAL)\s+\S",
    re.MULTILINE,
)
_DIFF_RE = re.compile(r"^(?:diff --git |--- a/|\+\+\+ b/|@@ -\d+)", re.MULTILINE)
_JSON_KV_RE = re.compile(r'"[^"\n]+"\s*:')
_JSON_PAIR_RE = re.compile(r'^\s*"[^"\n]+"\s*:\s*(?:"|\{|\[|-?\d|true\b|false\b|null\b)', re.MULTILINE)
_JSON_STRUCT_LINE_RE = re.compile(
    r'^\s*(?:"[^"\n]+"\s*:\s*(?:"|\{|\[|-?\d|true\b|false\b|null\b).*|"[^"\n]*"\s*,?|\{|\[|[\}\]],?|-?\d+(?:\.\d+)?\s*,?|(?:true|false|null)\s*,?)\s*$'
)
_PY_DEF_RE = re.compile(r"(?:^|\n)\s*(?:async\s+def\s+\w+\s*\(|def\s+\w+\s*\(|class\s+\w+(?:\([^)]*\))?\s*:)")
_PY_IMPORT_RE = re.compile(
    r"(?:^|\n)\s*(?:from\s+[A-Za-z_][\w.]*\s+import\s+\w|import\s+[A-Za-z_][\w.]*(?:\s+as\s+\w+)?\s*(?:#|$))",
    re.MULTILINE,
)
_PY_ASSIGN_RE = re.compile(
    r"^\s*(?:self\.)?[A-Za-z_]\w*\s*=\s*(?:\{|\[|True\b|False\b|None\b|f[\"']|[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*\()[^;]*$",
    re.MULTILINE,
)
_PY_FSTRING_RE = re.compile(r"\bf[\"'][^\"'\n]*\{[^}\n]+\}")
_PY_DICT_IDENT_VAL_RE = re.compile(
    r'^\s*"[^"\n]+"\s*:\s*(?!(?:true|false|null)\b)(?:[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*|f["\'])',
    re.MULTILINE,
)
_PY_KW_RE = re.compile(r"\b(?:elif\s+|except\b|__name__\s*==|print\s*\(|lambda\s+\w|self\.\w|None|True|False)\b")
_C_BLOCK_LINE_RE = re.compile(
    r"(?:;\s*$|^\s*(?:if|for|while|switch|else|func|function|class|struct|interface|enum|try|catch|public|private|protected|static|void|int|char|const|let|var|export|package|namespace)\b.*\{\s*$)"
)
_C_INC_RE = re.compile(r"(?:^|\n)\s*#(?:include\s*[<\"]|define\s+\w+)")
_C_KW_RE = re.compile(
    r"\b(?:int\s+main\s*\(|printf\s*\(|fprintf\s*\(|scanf\s*\(|malloc\s*\(|calloc\s*\(|free\s*\(|pthread_\w+|sizeof\s*\()"
)
_CPP_KW_RE = re.compile(
    r"(?:\bstd::|\bcout\b|\bcin\b|\bendl\b|\bnullptr\b|\btemplate\s*<|\bnamespace\s+\w+|"
    r"#include\s*<(?:iostream|vector|string|memory|algorithm)>)"
)
_JAVA_RE = re.compile(
    r"\b(?:public\s+(?:static\s+)?(?:class|interface|void)|System\.out\.print|import\s+java\.|@Override|private\s+final\b)"
)
_CSHARP_RE = re.compile(
    r"\b(?:using\s+System\b|Console\.WriteLine|public\s+static\s+(?:async\s+)?(?:void|Task)\s+Main|IEnumerable<|namespace\s+[\w.]+\s*[{;])"
)
_GO_RE = re.compile(
    r"(?:(?:^|\n)\s*package\s+[a-z]\w*\b|(?:^|\n)\s*func\s+(?:\([^)]+\)\s*)?\w+\s*\(|\bfmt\.Print|:=|"
    r"\berr\s*!=\s*nil\b|(?:^|\n)\s*import\s+(?:\(|\"[^\"]+\"))"
)
_RUST_RE = re.compile(
    r"(?:(?:^|\n)\s*(?:pub\s+)?fn\s+\w+\s*\(|\blet\s+mut\s+|\bprintln!\s*\(|\bformat!\s*\(|\bvec!\[|"
    r"\buse\s+std::|->\s*(?:Result|Option)<|\bimpl\s+\w+)"
)
_JS_RE = re.compile(
    r"(?:\b(?:const|let|var|function)\s+\w+|=>|\bconsole\.log\s*\(|\bexport\s+(?:default|const|function|class)\b|"
    r"\bimport\s+(?:\{[^}]+\}|\*\s+as\s+\w+|\w+)\s+from\s+['\"]|\brequire\s*\(['\"]|\bmodule\.exports\b)"
)
_TS_RE = re.compile(
    r"(?:(?:^|\n)\s*(?:export\s+)?(?:interface|type|enum)\s+[A-Z]\w*|"
    r"(?:^|\n)(?!\s*-\s+)[^\n]*\b:\s*(?:string|number|boolean|void|unknown|never|Promise<)\b|\bas\s+const\b|\breadonly\s+\w+)"
)
_SQL_VERB_RE = re.compile(
    r"\b(?:SELECT|INSERT\s+INTO|CREATE\s+(?:TABLE|INDEX|VIEW)|ALTER\s+TABLE|UPDATE|DELETE\s+FROM|DROP\s+TABLE)\b",
    re.IGNORECASE,
)
_SQL_CLAUSE_RE = re.compile(
    r"\b(?:FROM|SET|VALUES|WHERE|GROUP\s+BY|ORDER\s+BY|INNER\s+JOIN|LEFT\s+JOIN)\b",
    re.IGNORECASE,
)
_HTML_RE = re.compile(
    r"<!DOCTYPE\s+html|<html\b|</(?:div|span|p|body|head|script|style|table|form|ul|li|section)\s*>",
    re.IGNORECASE,
)
_XML_RE = re.compile(r"<\?xml\b|</[A-Za-z][\w:.-]*>")
_CSS_RE = re.compile(
    r"(?:@(?:media|import|keyframes)\b|[.#]?[A-Za-z][\w-]*\s*\{[^}]*(?:color|background|margin|padding|display|font-size|border|width|height)\s*:)",
    re.DOTALL,
)
_TOML_HDR_RE = re.compile(r"^\s*\[\[?[A-Za-z0-9_.-]+\]?\]\s*$", re.MULTILINE)
_TOML_KV_RE = re.compile(r'^\s*[A-Za-z0-9_.-]+\s*=\s*(?:"[^"]*"|\'[^\']*\'|\[|true\b|false\b|\d+)', re.MULTILINE)
_HCL_RE = re.compile(
    r'^\s*(?:resource|data|provider|variable|module|output|locals|terraform)\s+(?:"[^"]+"\s*)*\{',
    re.MULTILINE,
)
_PS_RE = re.compile(
    r"(?:\b(?:Get|Set|New|Remove|Write|Invoke|Start|Stop|Test)-[A-Z][a-zA-Z]+\b|\$env:\w+|\bPS\s+[A-Z]:\\>|\s-(?:eq|ne|gt|lt|match|like)\s)"
)
_RUBY_RE = re.compile(
    r"(?:(?:^|\n)\s*def\s+\w+[^\n]*\n[\s\S]*?(?:^|\n)\s*end\b|\bputs\s+|\battr_(?:accessor|reader|writer)\b|\belsif\b|\.each\s+do\s*\|)"
)
_PHP_RE = re.compile(r"(?:<\?php|\$this->|\bfunction\s+\w+\s*\(\s*\$)")
_MAKE_RE = re.compile(r"(?:^\.PHONY\s*:|\$\([A-Z_][A-Z0-9_]*\)|^[A-Za-z0-9_.-]+:\s*[^\n]*\n\t)", re.MULTILINE)
_BASH_CMD_RE = re.compile(
    r"^\s*(?:\$\s+\S|[a-zA-Z0-9._-]+@[a-zA-Z0-9._-]+:[^\s]*[$#]\s+|"
    r"(?:echo|export|curl|wget|git|gh|pip|pip3|uv|docker|docker-compose|kubectl|helm|terraform|"
    r"aws|az|gcloud|ollama|sudo|apt|apt-get|yum|dnf|brew|npm|npx|yarn|pnpm|python|python3|"
    r"pytest|node|go|cargo|make|cmake|cd|ls|cat|grep|sed|awk|find|chmod|chown|mkdir|rm|cp|mv|"
    r"tar|ssh|scp|jq|systemctl|source|set\s+-[euox]|if\s+\[|for\s+\w+\s+in\b)\b)",
    re.MULTILINE,
)
_PY_BOOL_RE = re.compile(r"\b(?:True|False|None)\b")
_JSON_LIT_VAL_RE = re.compile(r":\s*(?:null|true|false)\b")
_HTTP_URL_RE = re.compile(r"^\s*https?://")
_YAML_LEAD_RE = re.compile(r"^\s*(?:-\s+)?")
_YAML_BLOCK_SCALAR_RE = re.compile(r":\s*[|>][-+]?\s*(?:#.*)?$")
_YAML_LIST_ITEM_RE = re.compile(r"^\s*-\s+\S")
_BRACE_CODE_END_RE = re.compile(r"(?:\{|;\s*$)\s*$")
_YAML_RUN_CMD_RE = re.compile(r"^\s*(?:-\s+)?(?:run|cmd|command|script|echo)\s*:")
_YAML_STRUCT_LINE_RE = re.compile(r"^\s*(?:-\s+\S|#|\-\-\-\s*$|\.\.\.\s*$)")
_PROSE_HEADING_RE = re.compile(r"^[A-Z][a-z]+(?:\s+[A-Za-z0-9]+){3,}:")
_LS_OUT_RE = re.compile(r"^(?:total\s+\d+|[d\-lcbps][rwx\-]{9}\s+\d+\s+\S+)", re.MULTILINE)

_BOOK_TITLE_HINTS: tuple[tuple[re.Pattern[str], tuple[str, ...]], ...] = (
    (re.compile(r"\b(?:github\s+actions|kubernetes|k8s|ansible|helm|docker\s+compose|ci/cd)\b", re.I), ("yaml", "bash")),
    (re.compile(r"\b(?:docker|containers?)\b", re.I), ("dockerfile", "bash", "yaml")),
    (re.compile(r"\b(?:terraform|opentofu)\b", re.I), ("hcl", "bash")),
    (re.compile(r"\b(?:linux|unix|bash|shell)\b", re.I), ("bash",)),
    (re.compile(r"\bpython\b", re.I), ("python",)),
    (re.compile(r"\btypescript\b", re.I), ("typescript", "javascript")),
    (re.compile(r"\bjavascript|node\.?js|react\b", re.I), ("javascript",)),
    (re.compile(r"\brust\b", re.I), ("rust",)),
    (re.compile(r"\bgolang|\bgo\s+programming\b", re.I), ("go",)),
    (re.compile(r"\boperating\s+system|systems?\s+programming|\bc\s+programming\b", re.I), ("c", "java")),
    (re.compile(r"\bc\+\+\b", re.I), ("cpp",)),
    (re.compile(r"\bjava\b(?!script)", re.I), ("java",)),
    (re.compile(r"\bpostgres|mysql|sqlite|\bsql\b", re.I), ("sql",)),
    (re.compile(r"\bpowershell\b", re.I), ("powershell",)),
)


def normalize_lang_alias(tag: str) -> str:
    raw = (tag or "").strip().lower()
    return CODE_LANG_ALIASES.get(raw, raw)


def _is_structurally_valid_python(text: str) -> int:
    """Return a structural confidence boost (0, 5, or 8) via Python's AST parser without mistaking YAML annotations."""
    if len(text) > 12000:
        return 0
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0
    if not tree.body:
        return 0
    strong_nodes = (
        ast.FunctionDef,
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Import,
        ast.ImportFrom,
        ast.With,
        ast.AsyncWith,
        ast.Try,
        ast.For,
        ast.AsyncFor,
        ast.While,
        ast.ListComp,
        ast.DictComp,
        ast.SetComp,
        ast.GeneratorExp,
        ast.Lambda,
    )
    med_nodes = (ast.Assign, ast.AugAssign, ast.Return, ast.Raise, ast.Assert, ast.If, ast.Call)
    has_strong = False
    med_count = 0
    # Reject bare `key: value` (valid Python AnnAssign with value=None) which is almost always YAML.
    only_bare_ann = all(isinstance(stmt, ast.AnnAssign) and stmt.value is None for stmt in tree.body)
    if only_bare_ann:
        return 0
    for node in ast.walk(tree):
        if isinstance(node, strong_nodes):
            has_strong = True
        elif isinstance(node, med_nodes):
            med_count += 1
    if has_strong:
        return 8
    if med_count >= 2:
        return 5
    # Single distinctive Python statement (e.g. `USE_MOCK = True`, `INTERFACE_SCHEMA = {...}`, `res = self.run()`).
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Assign):
        val = tree.body[0].value
        if isinstance(val, (ast.Dict, ast.List, ast.Call, ast.JoinedStr)) or (
            isinstance(val, ast.Constant) and isinstance(val.value, (bool, type(None)))
        ):
            return 5
    return 0


def _is_structurally_valid_yaml(text: str, yaml_kv_count: int) -> bool:
    """Verify non-JSON text structurally parses as a YAML mapping or sequence of mappings with identifier-like keys."""
    if len(text) > 12000 or yaml_kv_count < 1:
        return False
    stripped = text.strip()
    if stripped.startswith(("{", "[")):
        return False
    try:
        loaded = yaml.safe_load(stripped)
    except Exception:
        return False
    if isinstance(loaded, dict) and loaded:
        keys = [str(k) for k in loaded]
        return all(_YAML_KEY_IDENT_RE.match(k) is not None for k in keys)
    if isinstance(loaded, list) and loaded and all(isinstance(item, dict) and item for item in loaded):
        return all(_YAML_KEY_IDENT_RE.match(str(k)) is not None for item in loaded for k in item)
    return False


def _score_code_languages(code_lines: list[str], *, book_langs: tuple[str, ...] = ()) -> tuple[dict[str, int], int, int]:
    """Compute weighted language scores plus (ts_hits, cpp_kw) for superset upgrade decisions."""
    sample = "\n".join(code_lines)
    stripped = sample.strip()
    if not stripped:
        return {}, 0, 0
    non_empty = [ln for ln in code_lines if ln.strip()]
    first = non_empty[0].lstrip() if non_empty else ""

    scores: dict[str, int] = {}

    def _add(lang: str, pts: int) -> None:
        scores[lang] = scores.get(lang, 0) + pts

    # 1. Shebangs
    if first.startswith("#!"):
        fl = first.lower()
        for key, lang in (
            ("python", "python"),
            ("bash", "bash"),
            ("/sh", "bash"),
            ("zsh", "bash"),
            ("node", "javascript"),
            ("deno", "typescript"),
            ("ruby", "ruby"),
            ("pwsh", "powershell"),
            ("php", "php"),
        ):
            if key in fl:
                _add(lang, 20)
                return scores, 0, 0

    # 2. Diff / Patch
    diff_hits = len(_DIFF_RE.findall(sample))
    if diff_hits >= 2 or (
        diff_hits >= 1 and any(ln.startswith(("+", "-")) and not ln.startswith(("---", "+++")) for ln in non_empty)
    ):
        _add("diff", 12)

    # 3. Dockerfile
    docker_hits = len(_DOCKERFILE_RE.findall(sample))
    if docker_hits >= 2 or (docker_hits == 1 and first.startswith(("FROM ", "ENTRYPOINT ", "WORKDIR ", "HEALTHCHECK "))):
        _add("dockerfile", 5 + docker_hits * 2)

    # 4. JSON (exact structural parse first, then truncated head & page-split continuation fragments)
    has_py_bool = bool(_PY_BOOL_RE.search(sample))
    has_py_assign = bool(_PY_ASSIGN_RE.search(sample))
    has_js_kw = bool(_JS_RE.search(sample))
    if stripped[0] in "{[" and stripped[-1] in "}]" and (":" in stripped or "," in stripped) and len(stripped) <= 12000:
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (dict, list)):
                _add("json", 14)
        except Exception:
            pass
    has_ascii_banner = any(CODE_RULE_LINE_RE.match(ln.strip()) for ln in non_empty)
    json_pair_hits = len(_JSON_PAIR_RE.findall(sample))
    if not has_ascii_banner and not has_js_kw and not has_py_bool and not has_py_assign and not _PY_FSTRING_RE.search(sample) and not _PY_DICT_IDENT_VAL_RE.search(sample):
        if stripped[0] in "{[" and len(_JSON_KV_RE.findall(stripped)) >= 2:
            _add("json", 6)
        elif first[:1] in '{["}],' and (json_pair_hits >= 2 or (json_pair_hits >= 1 and _JSON_LIT_VAL_RE.search(sample))):
            struct_lines = sum(1 for ln in non_empty if _JSON_STRUCT_LINE_RE.match(ln))
            if struct_lines / max(1, len(non_empty)) >= 0.60:
                _add("json", 6)

    # 5. YAML (structural PyYAML check + GitHub Actions/Kubernetes/Compose/block-scalar signals)
    yaml_kv_lines: list[str] = []
    yaml_kv_indices: set[int] = set()
    yaml_kv_keys: list[str] = []
    for li, ln in enumerate(non_empty):
        if (
            not YAML_KV_RE.match(ln)
            or _HTTP_URL_RE.match(ln)
            or "::" in ln.split(":", 1)[0]
            or ln.lstrip().startswith(("#", "//", "/*", "*", "$", ">"))
        ):
            continue
        # Bare `KEY:` header with nothing after `:` is only YAML if followed by an indented child or `- ` sequence
        # (prevents mistaking plain-English prompt templates like `ROLE:\nYou are a ...` for YAML).
        key_part, after_colon = ln.split(":", 1)
        key_clean = _YAML_LEAD_RE.sub("", key_part).strip()
        if not after_colon.strip():
            if li + 1 >= len(non_empty):
                continue
            cur_ind = len(ln) - len(ln.lstrip())
            nxt_ln = non_empty[li + 1]
            nxt_ind = len(nxt_ln) - len(nxt_ln.lstrip())
            if nxt_ind <= cur_ind and not nxt_ln.lstrip().startswith("- "):
                continue
        yaml_kv_lines.append(ln)
        yaml_kv_indices.add(li)
        yaml_kv_keys.append(key_clean)
    yaml_actions_hits = len(_YAML_ACTIONS_RE.findall(sample))
    yaml_block_scalars = sum(1 for ln in non_empty if _YAML_BLOCK_SCALAR_RE.search(ln))
    yaml_list_items = sum(1 for ln in non_empty if _YAML_LIST_ITEM_RE.match(ln))
    brace_code_lines = sum(
        1
        for ln in non_empty
        if _BRACE_CODE_END_RE.search(ln)
        and not _YAML_RUN_CMD_RE.match(ln)
        and "${{" not in ln
    )
    c_brace_lines = sum(1 for ln in non_empty if _C_BLOCK_LINE_RE.search(ln))
    has_lower_yaml_key = any(k and k[0].islower() for k in yaml_kv_keys)
    valid_yaml_struct = (
        not has_ascii_banner
        and brace_code_lines == 0
        and (has_lower_yaml_key or yaml_actions_hits > 0)
        and (len(yaml_kv_lines) >= 2 or yaml_actions_hits > 0 or yaml_block_scalars > 0)
        and _is_structurally_valid_yaml(sample, len(yaml_kv_lines))
    )
    yaml_struct_lines = sum(
        1
        for li, ln in enumerate(non_empty)
        if li in yaml_kv_indices
        or _YAML_STRUCT_LINE_RE.match(ln)
        or (yaml_block_scalars > 0 and ln[:1].isspace())
    )
    yaml_density = yaml_struct_lines / max(1, len(non_empty))
    has_prose_heading = bool(_PROSE_HEADING_RE.match(first))
    if not has_ascii_banner and (has_lower_yaml_key or yaml_actions_hits > 0) and (valid_yaml_struct or not has_prose_heading):
        if yaml_actions_hits > 0:
            _add("yaml", 6 + min(9, yaml_actions_hits * 3))
        if len(yaml_kv_lines) >= 2 and brace_code_lines <= 1 and (valid_yaml_struct or yaml_density >= 0.65):
            _add("yaml", 4 + min(6, len(yaml_kv_lines)))
        elif (
            len(yaml_kv_lines) == 1
            and (yaml_block_scalars > 0 or yaml_list_items >= 1 or first == "---")
            and brace_code_lines == 0
            and (valid_yaml_struct or yaml_density >= 0.65)
        ):
            _add("yaml", 5)
        if first == "---" and (yaml_kv_lines or yaml_list_items):
            _add("yaml", 4)
        if yaml_block_scalars > 0 and yaml_kv_lines:
            _add("yaml", 5)
        if valid_yaml_struct:
            _add("yaml", 5)

    # 6. HTML / XML / CSS
    html_hits = len(_HTML_RE.findall(sample))
    if html_hits:
        _add("html", 5 + min(6, html_hits * 2))
    xml_hits = len(_XML_RE.findall(sample))
    if xml_hits and not html_hits:
        _add("xml", 6 + min(4, xml_hits))
        if stripped.startswith("<") and stripped.endswith(">") and len(stripped) <= 12000:
            try:
                ET.fromstring(stripped)
                _add("xml", 4)
            except Exception:
                pass
    if _CSS_RE.search(sample) and not html_hits:
        _add("css", 7)

    # 7. SQL
    if _SQL_VERB_RE.search(sample) and _SQL_CLAUSE_RE.search(sample) and docker_hits < 2:
        _add("sql", 8)

    # 8. TOML (stdlib tomllib check) / INI / HCL / Makefile
    toml_hdrs = len(_TOML_HDR_RE.findall(sample))
    toml_kvs = len(_TOML_KV_RE.findall(sample))
    if toml_hdrs and toml_kvs >= 1:
        _add("toml", 7)
        if len(stripped) <= 12000:
            try:
                if tomllib.loads(stripped):
                    _add("toml", 4)
            except Exception:
                pass
    elif toml_hdrs and any("=" in ln for ln in non_empty):
        _add("ini", 6)
    hcl_hits = len(_HCL_RE.findall(sample))
    if hcl_hits:
        _add("hcl", 6 + min(4, hcl_hits * 2))
    if _MAKE_RE.search(sample):
        _add("makefile", 7)

    # 9. PowerShell / Bash
    ps_hits = len(_PS_RE.findall(sample))
    if ps_hits:
        _add("powershell", 5 + min(6, ps_hits * 2))
    bash_hits = len(_BASH_CMD_RE.findall(sample))
    if bash_hits:
        _add("bash", 3 + min(6, bash_hits * 2))
    if _LS_OUT_RE.search(sample):
        _add("bash", 4)
    if first.startswith("$ "):
        _add("bash", 5)

    # 10. Python (with AST structural verification + dict-literal / assignment / f-string signals)
    if first.startswith(">>> "):
        _add("python", 9)
    py_score = 0
    if _PY_DEF_RE.search(sample):
        py_score += 5
    if _PY_IMPORT_RE.search(sample):
        py_score += 4
    if has_py_assign and not has_js_kw:
        py_score += 4
    if _PY_FSTRING_RE.search(sample):
        py_score += 4
    if _PY_DICT_IDENT_VAL_RE.search(sample) and not has_js_kw and c_brace_lines == 0:
        py_score += 3
    py_kws = len(_PY_KW_RE.findall(sample))
    if py_kws:
        py_score += min(6, py_kws * 2)
    ast_boost = _is_structurally_valid_python(stripped) if c_brace_lines == 0 else 0
    if ast_boost:
        py_score += ast_boost
    if py_score > 0:
        if c_brace_lines >= 2:
            py_score -= 4
        if py_score > 0:
            _add("python", py_score)

    # 11. TypeScript / JavaScript
    js_hits = len(_JS_RE.findall(sample))
    ts_hits = len(_TS_RE.findall(sample))
    if js_hits:
        _add("javascript", 3 + min(6, js_hits * 2))
    if ts_hits:
        _add("typescript", 4 + min(6, ts_hits * 2) + (3 if js_hits else 0))

    # 12. Go / Rust / Java / C# / C++ / C / Ruby / PHP
    go_hits = len(_GO_RE.findall(sample))
    if go_hits >= 2 or (go_hits == 1 and ("package " in sample or "func " in sample or "fmt.Print" in sample)):
        _add("go", 4 + min(6, go_hits * 2))
    rust_hits = len(_RUST_RE.findall(sample))
    if rust_hits:
        _add("rust", 4 + min(6, rust_hits * 2))
    java_hits = len(_JAVA_RE.findall(sample))
    if java_hits:
        _add("java", 5 + min(6, java_hits * 2))
    cs_hits = len(_CSHARP_RE.findall(sample))
    if cs_hits:
        _add("csharp", 5 + min(6, cs_hits * 2))
    c_inc = bool(_C_INC_RE.search(sample))
    c_kw = len(_C_KW_RE.findall(sample))
    cpp_kw = len(_CPP_KW_RE.findall(sample))
    if cpp_kw:
        _add("cpp", 5 + min(6, cpp_kw * 2) + (2 if c_inc else 0))
    if c_inc or c_kw:
        _add("c", (4 if c_inc else 0) + min(6, c_kw * 3))
    if _RUBY_RE.search(sample):
        _add("ruby", 6)
    if _PHP_RE.search(sample):
        _add("php", 7)

    # Apply gentle book-domain prior only as a tie-breaker among candidates that already have real signal.
    if book_langs and scores:
        for rank, blang in enumerate(book_langs[:3]):
            if scores.get(blang, 0) >= 3:
                scores[blang] += 2 if rank == 0 else 1

    return scores, ts_hits, cpp_kw


def detect_code_language(
    code_lines: list[str],
    *,
    hint: str = "",
    book_langs: tuple[str, ...] = (),
) -> str:
    """Classify a code block into a canonical Pygments language name using structural parsers, signals, and book prior."""
    norm_hint = normalize_lang_alias(hint)
    scores, ts_hits, cpp_kw = _score_code_languages(code_lines, book_langs=book_langs)
    if not scores:
        return norm_hint

    best_lang = ""
    best_score = 0
    for lang, sc in scores.items():
        if sc > best_score:
            best_score = sc
            best_lang = lang

    if norm_hint:
        if norm_hint == "javascript" and best_lang == "typescript" and ts_hits > 0:
            return "typescript"
        if norm_hint == "c" and best_lang == "cpp" and cpp_kw > 0:
            return "cpp"
        hint_score = scores.get(norm_hint, 0)
        if best_lang and best_lang != norm_hint and (
            (best_score >= 7 and hint_score <= 1) or best_score >= max(10, hint_score * 3)
        ):
            return best_lang
        return norm_hint
    return best_lang if best_score >= 4 else ""


def infer_book_code_languages(
    code_samples: list[list[str]],
    *,
    title: str = "",
    toc_titles: list[str] = (),  # type: ignore[assignment]
) -> list[str]:
    """Infer a book's top 1-3 dominant code languages from sampled code blocks plus title/TOC hints."""
    tally: Counter[str] = Counter()
    for lines in code_samples:
        scores, _ts, _cpp = _score_code_languages(lines)
        if not scores:
            continue
        best_lang, best_sc = max(scores.items(), key=lambda kv: kv[1])
        if best_sc >= 5:
            tally[best_lang] += 2
    context = " ".join([title, *toc_titles])
    if context.strip():
        for pat, langs in _BOOK_TITLE_HINTS:
            if pat.search(context):
                for idx, lang in enumerate(langs):
                    tally[lang] += 2 if idx == 0 else 1
    return [lang for lang, _cnt in tally.most_common(3)]
