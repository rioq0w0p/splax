"""Fast context-aware Japanese output guard using Splash's TokenMask interface.

Runs overlapped with GPU target verification via ConstraintMode.TOKEN_MASK.
Precomputes ~31 KB uint32 vocabulary bitmasks once at server startup (<0.2s)
and evaluates per-verify-row bitmasks in microseconds with zero C++/Metal changes.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass

import numpy as np

from .protocol import NO_PARENT

# Environment toggle: SPLASH_JA_GUARD=1 enables automatic Japanese anti-bleed.
def enabled_by_env() -> bool:
    return os.environ.get("SPLASH_JA_GUARD", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
_FOREIGN_SCRIPT_REQ_RE = re.compile(
    r"中国語|簡体字|繁体字|中文|北京語|広東語|ピンイン|拼音|"
    r"韓国語|ハングル|朝鮮語|ロシア語|キリル|アラビア語|タイ語|"
    r"ベトナム語|ギリシャ語|ヘブライ語|ヒンディー語|"
    r"in\s+Chinese|to\s+Chinese|in\s+Korean|in\s+Russian",
    re.IGNORECASE,
)
_ENGLISH_OUT_REQ_RE = re.compile(
    r"英語で|英訳|英文|英語に訳|英語にして|英語のメール|英語表現|"
    r"英語の文|英語で書|英語で答|英語で説明|translate.*english|in\s+English",
    re.IGNORECASE,
)
_ASCII_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{1,31}")

# Common lowercase 2-3+ letter units, math functions, CLI tools, formats, tech words
# that legitimately appear in Japanese prose without backticks.
_EN_PROSE_WHITELIST: frozenset[str] = frozenset(
    {
        # 2-letter units, tech, abbreviations
        "mm", "cm", "km", "mg", "kg", "ml", "dl", "cc", "px", "em", "vw", "vh",
        "ms", "ns", "us", "hz", "kb", "mb", "gb", "tb", "pb", "vs", "am", "pm",
        "st", "nd", "rd", "th", "id", "ok", "no", "js", "ts", "py", "rs", "go",
        "sh", "md", "db", "ui", "ux", "os", "ip", "io", "ai", "ml", "vr", "ar",
        "xr", "ci", "cd", "pr", "qa", "hr", "ec", "jp", "uk", "eu", "cn", "kr",
        "co", "ne", "or", "ac", "dc", "bc", "ad", "ph", "dx", "dy", "dt", "dz",
        "ln", "lg", "eg", "ie", "et", "al", "kv", "fp", "bf", "qe", "nv", "v2",
        "v3", "v4", "x2", "x3", "2d", "3d", "4k", "8k", "5g", "4g", "tv", "pc",
        # 3+ letter units, math, CLI, formats, tech terms
        "rem", "fps", "bps", "rpm", "ppm", "kpa", "hpa", "mpa", "gpa", "mol",
        "cal", "kcal", "deg", "rad", "sin", "cos", "tan", "cot", "sec", "csc",
        "log", "exp", "lim", "mod", "max", "min", "avg", "sum", "std", "var",
        "abs", "gcd", "lcm", "bit", "tok", "tps", "ttft", "lat", "mhz", "ghz",
        "khz", "kwh", "mah", "mib", "gib", "tib", "kib",
        "http", "https", "www", "com", "org", "net", "edu", "gov", "dev", "app",
        "git", "ssh", "scp", "ftp", "sftp", "npm", "npx", "pip", "pipx", "uvx",
        "sql", "css", "html", "json", "jsonl", "yaml", "yml", "toml", "xml",
        "csv", "tsv", "pdf", "png", "jpg", "jpeg", "gif", "webp", "svg", "mp3",
        "mp4", "wav", "ogg", "zip", "tar", "gzip", "zstd", "lz4", "utf", "ascii",
        "url", "uri", "urn", "dns", "tcp", "udp", "tls", "ssl", "vpn", "lan",
        "wan", "nat", "mac", "ios", "ipad", "ipados", "macos", "linux", "unix",
        "ubuntu", "debian", "alpine", "windows", "android", "chrome", "safari",
        "firefox", "vscode", "xcode", "api", "sdk", "cli", "gui", "tui", "ide",
        "cpu", "gpu", "npu", "tpu", "ram", "rom", "ssd", "hdd", "nvme", "pcie",
        "usb", "hdmi", "wifi", "ble", "nfc", "gps", "led", "oled", "lcd",
        "sudo", "curl", "wget", "grep", "sed", "awk", "find", "chmod", "chown",
        "rsync", "tmux", "vim", "nvim", "nano", "bash", "zsh", "fish", "make",
        "cmake", "ninja", "cargo", "rustc", "clang", "gcc", "llvm", "python",
        "python3", "node", "nodejs", "deno", "bun", "ruby", "perl", "java",
        "kotlin", "swift", "rust", "zig", "lua", "php", "dart", "elixir",
        "scala", "ocaml", "haskell", "brew", "apt", "yum", "dnf", "pacman",
        "nix", "docker", "podman", "kubectl", "helm", "terraform", "ansible",
        "nginx", "caddy", "apache", "redis", "postgres", "postgresql", "mysql",
        "sqlite", "mongo", "mongodb", "kafka", "react", "vue", "svelte", "next",
        "nextjs", "nuxt", "astro", "vite", "webpack", "esbuild", "tailwind",
        "fastapi", "flask", "django", "express", "pytorch", "torch", "numpy",
        "scipy", "pandas", "mlx", "cuda", "rocm", "metal", "vulkan", "opencl",
        "onnx", "gguf", "safetensors", "lora", "qlora", "sft", "rlhf", "dpo",
        "grpo", "llm", "vlm", "rag", "mcp", "ocr", "asr", "tts", "stt", "vad",
        "moe", "mha", "gqa", "mla", "rope", "kvcache", "fp16", "bf16", "fp8",
        "fp4", "int8", "int4", "mxfp4", "nvfp4", "oauth", "jwt", "cors", "csrf",
        "xss", "grpc", "rest", "graphql", "websocket", "sse", "crud", "acid",
        "wasm", "simd", "avx", "neon", "arm", "arm64", "x86", "amd64", "riscv",
        "github", "gitlab", "bitbucket", "huggingface", "openai", "anthropic",
        "claude", "gemini", "qwen", "gemma", "llama", "mistral", "deepseek",
        "whisper", "splash", "studypal", "cloudflare", "vercel", "netlify",
        "aws", "gcp", "azure", "slack", "discord", "notion", "figma", "jira",
        "line", "gmail", "google", "apple", "meta", "nvidia", "amd", "intel",
        "true", "false", "null", "none", "nan", "inf", "eof", "eol", "crlf",
        "stdout", "stderr", "stdin", "localhost", "root", "admin", "user",
        "src", "bin", "lib", "etc", "usr", "tmp", "opt", "mnt", "proc", "sys",
        "env", "cfg", "conf", "config", "init", "main", "test", "spec", "mock",
        "prod", "dev", "stage", "beta", "alpha", "rc", "lts", "eos", "bos",
        "pad", "unk", "cls", "sep", "todo", "fixme", "note", "tel", "fax",
        "email", "mail", "web", "blog", "sns", "seo", "kpi", "roi", "b2b",
        "b2c", "saas", "paas", "iaas", "nda", "sla", "slo", "sli", "sre",
        "devops", "mlops", "llmops", "async", "await", "const", "let", "def",
        "class", "struct", "enum", "impl", "trait", "pub", "mut", "ref",
        "import", "export", "from", "return", "yield", "break", "continue",
        "try", "catch", "except", "finally", "throw", "raise", "assert",
        "typeof", "sizeof", "alignof", "nullptr", "self", "this", "super",
        # LaTeX commands commonly emitted in math explanations
        "frac", "dfrac", "tfrac", "times", "cdot", "div", "pm", "mp", "sqrt",
        "left", "right", "lfloor", "rfloor", "lceil", "rceil", "quad", "qquad",
        "text", "textbf", "textit", "mathrm", "mathbf", "mathbb", "mathcal",
        "boxed", "neq", "leq", "geq", "approx", "equiv", "sim", "propto",
        "infty", "partial", "nabla", "sum", "prod", "int", "oint", "lim",
        "to", "rightarrow", "leftarrow", "Rightarrow", "Leftarrow", "iff",
        "forall", "exists", "in", "notin", "subset", "subseteq", "cup", "cap",
        "alpha", "beta", "gamma", "delta", "epsilon", "theta", "lambda", "mu",
        "pi", "rho", "sigma", "tau", "phi", "psi", "omega", "Delta", "Sigma",
        "Omega", "begin", "end", "aligned", "align", "cases", "matrix", "pmatrix",
        "bmatrix", "vdots", "cdots", "ldots", "dots", "overline", "underline",
        "hat", "bar", "vec", "dot", "ddot", "binom", "choose", "not", "land",
        "lor", "neg", "angle", "triangle", "perp", "parallel", "circ", "degree",
    }
)

# CP932-valid multi-character tokens that are purely Chinese (never Japanese prose).
# CP932 JIS-Level-2 characters that are Chinese particles/simplified forms
# virtually never used in modern Japanese (Japanese uses 個/ヶ, 従, etc.).
_ZH_EXTRA_BANNED_CHARS: frozenset[str] = frozenset("个呀哦嘛們从")

_ZH_ONLY_CP932_TOKENS: frozenset[str] = frozenset(
    {
        "而且", "但是", "或者", "其实", "并且", "虽然", "因为", "所以",
        "如果", "您好", "非常感谢", "没有", "怎么", "为什么", "不是",
        "可以", "应该", "已经", "我们", "你们", "他们", "她们", "它们",
        "这个", "那个", "什么", "哪里", "这里", "那里", "增多", "不同", "保密",
    }
)

# Character category constants for state transitions
CAT_START = 0
CAT_JA = 1
CAT_EN = 2
CAT_OTHER = 3


def _is_non_cp932_kanji(ch: str) -> bool:
    if ch in _ZH_EXTRA_BANNED_CHARS:
        return True
    o = ord(ch)
    if (
        (0x4E00 <= o <= 0x9FFF)
        or (0x3400 <= o <= 0x4DBF)
        or (0xF900 <= o <= 0xFAFF)
        or (0x20000 <= o <= 0x2FFFF)
    ):
        try:
            ch.encode("cp932")
            return False
        except UnicodeEncodeError:
            return True
    return False


def _is_banned_script(ch: str) -> bool:
    o = ord(ch)
    if (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF) or (0x3130 <= o <= 0x318F):
        return True  # Hangul
    if 0x0400 <= o <= 0x052F:
        return True  # Cyrillic
    if (0x0600 <= o <= 0x06FF) or (0x0750 <= o <= 0x077F):
        return True  # Arabic
    if 0x0E00 <= o <= 0x0E7F:
        return True  # Thai
    if 0x0900 <= o <= 0x097F:
        return True  # Devanagari
    if 0x0590 <= o <= 0x05FF:
        return True  # Hebrew
    if 0x3100 <= o <= 0x312F:
        return True  # Bopomofo
    return False


def _is_ja_char(ch: str) -> bool:
    o = ord(ch)
    if (0x3040 <= o <= 0x309F) or (0x30A0 <= o <= 0x30FF) or (0xFF66 <= o <= 0xFF9F):
        return True
    if (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF):
        return True
    if ch in "、。！？：；・ー〜「」『』【】《》〈〉":
        return True
    return False


def _is_hiragana(ch: str) -> bool:
    o = ord(ch)
    return 0x3040 <= o <= 0x309F


def _utf8_pending_tail(b: bytes) -> bytes:
    """Return trailing incomplete UTF-8 byte sequence (0..3 bytes), or b''."""
    n = len(b)
    if n == 0:
        return b""
    # Inspect up to the last 3 bytes for an incomplete lead byte
    for k in range(1, min(4, n) + 1):
        lead = b[n - k]
        if lead < 0x80:
            return b""
        if (lead & 0xC0) == 0x80:
            continue
        # Found lead byte at n - k
        if (lead & 0xE0) == 0xC0:
            expected = 2
        elif (lead & 0xF0) == 0xE0:
            expected = 3
        elif (lead & 0xF8) == 0xF0:
            expected = 4
        else:
            return b""
        if k < expected:
            return b[n - k :]
        return b""
    return b""


def _partial_lead_can_yield_allowed_char(prefix: bytes) -> bool:
    """Check if an incomplete UTF-8 prefix (1..3 bytes) can complete to any allowed char."""
    if not prefix:
        return True
    lead = prefix[0]
    if (lead & 0xE0) == 0xC0:
        expected = 2
    elif (lead & 0xF0) == 0xE0:
        expected = 3
    elif (lead & 0xF8) == 0xF0:
        expected = 4
    else:
        return False
    rem = expected - len(prefix)
    if rem <= 0:
        return True
    # Quick range check: compute min/max Unicode codepoint reachable from prefix
    if expected == 2:
        cp_min = ((lead & 0x1F) << 6) | 0x00
        cp_max = ((lead & 0x1F) << 6) | 0x3F
    elif expected == 3:
        if len(prefix) == 1:
            cp_min = (lead & 0x0F) << 12
            cp_max = ((lead & 0x0F) << 12) | 0xFFF
        else:
            cp_min = ((lead & 0x0F) << 12) | ((prefix[1] & 0x3F) << 6)
            cp_max = cp_min | 0x3F
    else:
        return True  # 4-byte (emoji etc.) - allow prefix, check on completion

    # Purely inside Hangul/Cyrillic/Arabic/Hebrew/Thai/Devanagari/Bopomofo?
    if cp_min >= 0xAC00 and cp_max <= 0xD7AF:
        return False
    if cp_min >= 0x0400 and cp_max <= 0x052F:
        return False
    if cp_min >= 0x0590 and cp_max <= 0x06FF:
        return False
    if cp_min >= 0x0900 and cp_max <= 0x097F:
        return False
    if cp_min >= 0x0E00 and cp_max <= 0x0E7F:
        return False
    # For 2-byte prefix of 3-byte CJK (only 64 possible final bytes), check exact!
    if expected == 3 and len(prefix) == 2:
        for b2 in range(0x80, 0xC0):
            try:
                ch = (prefix + bytes([b2])).decode("utf-8")
            except UnicodeDecodeError:
                continue
            if not _is_non_cp932_kanji(ch) and not _is_banned_script(ch):
                return True
        return False
    return True


def _build_gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@dataclass(frozen=True, slots=True)
class _GuardState:
    in_think: bool
    in_tool_call: bool
    in_fence: bool
    just_opened_fence: bool
    is_board_fence: bool
    in_inline: bool
    paren_depth: int
    in_url: bool
    in_latex: bool
    seen_ja: bool
    last_cat: int
    last_was_hiragana: bool
    pending_utf8: bytes


class JapaneseGuardTable:
    """Precomputed vocabulary bitmasks and per-token metadata shared by all requests."""

    def __init__(self, tokenizer, ready, think_end_id: int | None = None):
        t0 = time.perf_counter()
        self.vocabulary = ready.vocabulary_size
        self.mask_words = (self.vocabulary + 31) // 32
        self.eos_tokens = frozenset(ready.stop_token_ids)
        self.rows = ready.mask_rows
        self.think_end_id = think_end_id
        self.tool_call_open_id = tokenizer.backend_tokenizer.token_to_id('<tool_call>')
        self.tool_call_close_id = tokenizer.backend_tokenizer.token_to_id('</tool_call>')

        backend = tokenizer.backend_tokenizer
        vocab = backend.get_vocab()
        added = backend.get_added_tokens_decoder()
        byte_decoder = _build_gpt2_byte_decoder()

        # Per-token metadata indexed by tid
        self.token_bytes: list[bytes] = [b""] * self.vocabulary
        self.token_text: list[str] = [""] * self.vocabulary
        self.is_special: bytearray = bytearray(self.vocabulary)
        # Precomputed word-to-token-ids index for instant prompt whitelisting
        self.lower_en_word_to_tids: dict[str, list[int]] = {}
        # Continuation tokens (start with UTF-8 0x80..0xBF) for partial UTF-8 validation
        self.utf8_cont_tokens: list[tuple[int, bytes]] = []
        # Tokens that start with '而' (banned right after Hiragana)
        self.ar_after_hira_tids: list[int] = []

        # Base bitmasks (uint32 arrays, bit=1 means ALLOWED)
        mask_all = np.full(self.mask_words, 0xFFFFFFFF, dtype=np.uint32)
        # Clear padding bits beyond vocabulary
        rem = self.vocabulary % 32
        if rem:
            mask_all[-1] = np.uint32((1 << rem) - 1)

        mask_no_cjk_bad = mask_all.copy()
        mask_ja_prose = mask_all.copy()
        mask_ja_after_nl = mask_all.copy()

        def ban(mask: np.ndarray, tid: int) -> None:
            mask[tid >> 5] &= np.uint32(~(1 << (tid & 31)) & 0xFFFFFFFF)

        en_space_re = re.compile(r"^ [a-z]{3,}$")
        en_glued_re = re.compile(r"^[a-z]{2,}$")
        en_under_re = re.compile(r"^_[a-z]{3,}_?$")
        en_nl_re = re.compile(r"^ ?[a-z]{4,}$")

        banned_cjk_cnt = 0
        banned_en_cnt = 0

        for tstr, tid in vocab.items():
            if not (0 <= tid < self.vocabulary):
                continue
            if tid in added or tid in self.eos_tokens or tid == think_end_id:
                self.is_special[tid] = 1
                self.token_bytes[tid] = tstr.encode("utf-8")
                self.token_text[tid] = tstr
                continue
            try:
                b = bytes(byte_decoder[ch] for ch in tstr)
            except KeyError:
                b = tstr.encode("utf-8")
            self.token_bytes[tid] = b

            if b and (b[0] & 0xC0) == 0x80:
                self.utf8_cont_tokens.append((tid, b))

            # Try strict UTF-8 decode; handle partial UTF-8 carefully
            try:
                s = b.decode("utf-8")
                self.token_text[tid] = s
            except UnicodeDecodeError:
                # Could be a lead-byte fragment or mid-char continuation
                self.token_text[tid] = ""
                if b and (b[0] & 0xC0) != 0x80:
                    # Starts a char (possibly preceded by ASCII): check trailing incomplete bytes
                    tail = _utf8_pending_tail(b)
                    head = b[: len(b) - len(tail)] if tail else b
                    head_bad = False
                    if head:
                        try:
                            hs = head.decode("utf-8")
                            if any(_is_non_cp932_kanji(c) or _is_banned_script(c) for c in hs):
                                head_bad = True
                        except UnicodeDecodeError:
                            head_bad = True
                    if head_bad or (tail and not _partial_lead_can_yield_allowed_char(tail)):
                        ban(mask_no_cjk_bad, tid)
                        ban(mask_ja_prose, tid)
                        ban(mask_ja_after_nl, tid)
                        banned_cjk_cnt += 1
                continue

            # Complete valid UTF-8 token
            if any(_is_non_cp932_kanji(c) or _is_banned_script(c) for c in s) or (
                s in _ZH_ONLY_CP932_TOKENS
            ):
                ban(mask_no_cjk_bad, tid)
                ban(mask_ja_prose, tid)
                ban(mask_ja_after_nl, tid)
                banned_cjk_cnt += 1
                continue

            if s.startswith("而"):
                self.ar_after_hira_tids.append(tid)

            # Check stray English prose tokens (Roo-Oshiba filter)
            stripped = s.lstrip(" _").rstrip("_")
            if stripped and stripped not in _EN_PROSE_WHITELIST:
                is_space_en = bool(en_space_re.match(s))
                is_glued_en = bool(en_glued_re.match(s))
                is_under_en = bool(en_under_re.match(s))
                if is_space_en or is_glued_en or is_under_en:
                    ban(mask_ja_prose, tid)
                    banned_en_cnt += 1
                    self.lower_en_word_to_tids.setdefault(stripped, []).append(tid)
                if en_nl_re.match(s) or is_under_en:
                    ban(mask_ja_after_nl, tid)
                    self.lower_en_word_to_tids.setdefault(stripped, []).append(tid)

        # Store as int32 views matching llguidance's allocate_token_bitmask dtype
        self.mask_all = mask_all.view(np.int32)
        self.mask_no_cjk_bad = mask_no_cjk_bad.view(np.int32)
        self.mask_ja_prose = mask_ja_prose.view(np.int32)
        self.mask_ja_after_nl = mask_ja_after_nl.view(np.int32)
        self.build_ms = (time.perf_counter() - t0) * 1000.0
        self.banned_cjk_cnt = banned_cjk_cnt
        self.banned_en_cnt = banned_en_cnt

    def inspect_messages(self, messages) -> tuple[bool, bool, set[str]]:
        """Decide (activate_guard, allow_en_prose, prompt_whitelist_words)."""
        all_text_parts: list[str] = []
        last_user_text = ""
        for msg in messages:
            role = msg.get("role", "") if isinstance(msg, dict) else ""
            content = msg.get("content", "") if isinstance(msg, dict) else ""
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                text = " ".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and isinstance(part.get("text"), str)
                )
            else:
                text = ""
            if text:
                all_text_parts.append(text)
                if role == "user":
                    last_user_text = text

        full_text = "\n".join(all_text_parts)
        # Must be a Japanese conversation (kana present in latest user turn or conversation)
        if not _KANA_RE.search(last_user_text or full_text):
            return False, True, set()

        # If user explicitly asks for Chinese/Korean/Russian/etc., disable guard completely
        if _FOREIGN_SCRIPT_REQ_RE.search(last_user_text):
            return False, True, set()

        # If user explicitly asks for English output, keep CJK ban ON but disable EN prose filter
        allow_en_prose = bool(_ENGLISH_OUT_REQ_RE.search(last_user_text))

        # Auto-whitelist all lowercase ASCII words & prefixes appearing in the prompt
        wl: set[str] = set()
        for m in _ASCII_WORD_RE.finditer(full_text):
            w = m.group(0).lower()
            wl.add(w)
            # Also whitelist 2..len prefixes if short, or split on _/-
            for part in re.split(r"[_-]", w):
                if len(part) >= 2:
                    wl.add(part)
        return True, allow_en_prose, wl

    def create(
        self,
        messages,
        *,
        thinking: bool = False,
        inner_constraint=None,
    ):
        active, allow_en_prose, prompt_wl = self.inspect_messages(messages)
        if not active:
            return inner_constraint
        guard = JapaneseGuardConstraint(
            self,
            thinking=thinking,
            allow_en_prose=allow_en_prose,
            prompt_whitelist=prompt_wl,
            inner=inner_constraint,
        )
        return guard


class JapaneseGuardConstraint:
    """Per-request state machine compatible with Splash's TokenConstraint protocol."""

    def __init__(
        self,
        table: JapaneseGuardTable,
        *,
        thinking: bool,
        allow_en_prose: bool,
        prompt_whitelist: set[str],
        inner=None,
    ):
        self.table = table
        self.inner = inner
        self.allow_en_prose = allow_en_prose
        self.rows = table.rows
        self.mask_words = table.mask_words
        self.bitmask = np.empty((self.rows, self.mask_words), dtype=np.int32)

        # Build request-specific prose masks with prompt words whitelisted
        if allow_en_prose:
            self._mask_ja_prose = table.mask_no_cjk_bad
            self._mask_ja_after_nl = table.mask_no_cjk_bad
        elif prompt_whitelist:
            ja_prose = table.mask_ja_prose.view(np.uint32).copy()
            ja_nl = table.mask_ja_after_nl.view(np.uint32).copy()
            for w in prompt_whitelist:
                tids = table.lower_en_word_to_tids.get(w)
                if tids:
                    for tid in tids:
                        bit = np.uint32(1 << (tid & 31))
                        idx = tid >> 5
                        ja_prose[idx] |= bit
                        ja_nl[idx] |= bit
            self._mask_ja_prose = ja_prose.view(np.int32)
            self._mask_ja_after_nl = ja_nl.view(np.int32)
        else:
            self._mask_ja_prose = table.mask_ja_prose
            self._mask_ja_after_nl = table.mask_ja_after_nl

        self._lock = threading.Lock()
        self._committed: list[tuple[int, ...]] = []
        self._state = _GuardState(
            in_think=thinking,
            in_tool_call=False,
            in_fence=False,
            just_opened_fence=False,
            is_board_fence=False,
            in_inline=False,
            paren_depth=0,
            in_url=False,
            in_latex=False,
            seen_ja=False,
            last_cat=CAT_START,
            last_was_hiragana=False,
            pending_utf8=b"",
        )

    def commit(self, token_ids) -> None:
        if self.inner is not None:
            self.inner.commit(token_ids)
        with self._lock:
            self._committed.append(tuple(token_ids))

    def finish(self) -> None:
        if self.inner is not None:
            self.inner.finish()
        self._consume_committed()

    def _consume_committed(self) -> None:
        with self._lock:
            batches, self._committed = self._committed, []
        st = self._state
        for batch in batches:
            for tid in batch:
                st = self._advance(st, tid)
        self._state = st

    def _advance(self, st: _GuardState, tid: int) -> _GuardState:
        tbl = self.table
        if not (0 <= tid < tbl.vocabulary):
            return st
        if tbl.is_special[tid]:
            if tid == tbl.think_end_id and st.in_think:
                return _GuardState(
                    in_think=False,
                    in_tool_call=False,
                    in_fence=False,
                    just_opened_fence=False,
                    is_board_fence=False,
                    in_inline=False,
                    paren_depth=0,
                    in_url=False,
                    in_latex=False,
                    seen_ja=st.seen_ja,
                    last_cat=CAT_START,
                    last_was_hiragana=False,
                    pending_utf8=b"",
                )
            if tid == tbl.tool_call_open_id:
                return _GuardState(
                    st.in_think, True, st.in_fence, st.just_opened_fence, st.is_board_fence,
                    st.in_inline, st.paren_depth, st.in_url, st.in_latex, st.seen_ja,
                    CAT_OTHER, False, b"",
                )
            if tid == tbl.tool_call_close_id:
                return _GuardState(
                    st.in_think, False, st.in_fence, st.just_opened_fence, st.is_board_fence,
                    st.in_inline, st.paren_depth, st.in_url, st.in_latex, st.seen_ja,
                    CAT_START, False, b"",
                )
            return st

        raw = tbl.token_bytes[tid]
        if not raw:
            return st

        in_think = st.in_think
        if in_think:
            # Fast path while thinking: just wait for think_end_id
            return st

        if st.pending_utf8:
            buf = st.pending_utf8 + raw
            tail = _utf8_pending_tail(buf)
            head = buf[: len(buf) - len(tail)] if tail else buf
            try:
                s = head.decode("utf-8")
            except UnicodeDecodeError:
                s = head.decode("utf-8", errors="ignore")
                tail = b""
        else:
            s = tbl.token_text[tid]
            if s:
                tail = b""
            else:
                tail = _utf8_pending_tail(raw)
                head = raw[: len(raw) - len(tail)] if tail else raw
                s = head.decode("utf-8", errors="ignore")

        in_fence = st.in_fence
        just_opened_fence = st.just_opened_fence
        is_board_fence = st.is_board_fence
        in_inline = st.in_inline
        paren_depth = st.paren_depth
        in_url = st.in_url
        in_latex = st.in_latex
        seen_ja = st.seen_ja
        last_cat = st.last_cat
        last_was_hiragana = st.last_was_hiragana

        if not s:
            return _GuardState(
                in_think, st.in_tool_call, in_fence, just_opened_fence, is_board_fence, in_inline, paren_depth,
                in_url, in_latex, seen_ja, last_cat, last_was_hiragana, tail,
            )

        # Track code fences (```)
        if "```" in s:
            cnt = s.count("```")
            if cnt & 1:
                in_fence = not in_fence
                if in_fence:
                    after = s.rsplit("```", 1)[-1].strip().lower()
                    is_board_fence = after.startswith("board")
                    just_opened_fence = (after == "")
                    in_inline = False
                else:
                    is_board_fence = False
                    just_opened_fence = False
        elif just_opened_fence:
            just_opened_fence = False
            if s.strip().lower().startswith("board"):
                is_board_fence = True

        # Track inline code (`) outside fences
        if not in_fence and "`" in s and "```" not in s:
            if s.count("`") & 1:
                in_inline = not in_inline

        # Track URLs
        if "http://" in s or "https://" in s or "://" in s or "www." in s:
            in_url = True

        # Scan characters for parens, latex, JA/EN category
        for ch in s:
            if ch == "\n":
                in_url = False
                in_latex = False
                last_cat = CAT_START
                last_was_hiragana = False
            elif ch == "\\":
                in_latex = True
                last_cat = CAT_OTHER
                last_was_hiragana = False
            elif in_latex:
                if not ch.isalpha():
                    in_latex = False
                last_cat = CAT_OTHER
                last_was_hiragana = False
            elif ch in "(（":
                paren_depth += 1
                last_cat = CAT_OTHER
                last_was_hiragana = False
            elif ch in ")）":
                if paren_depth > 0:
                    paren_depth -= 1
                in_url = False
                last_cat = CAT_OTHER
                last_was_hiragana = False
            elif _is_ja_char(ch):
                in_url = False
                seen_ja = True
                last_cat = CAT_JA
                last_was_hiragana = _is_hiragana(ch)
            elif ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
                last_cat = CAT_EN
                last_was_hiragana = False
            elif ch in " \t":
                in_url = False
                # Keep last_cat == CAT_JA across a single space? No: tokens like ' feeling'
                # already include the leading space! If model emitted standalone ' ', preserve CAT_JA.
                if last_cat != CAT_JA:
                    last_cat = CAT_OTHER
                last_was_hiragana = False
            else:
                last_cat = CAT_OTHER
                last_was_hiragana = False

        return _GuardState(
            in_think, st.in_tool_call, in_fence, just_opened_fence, is_board_fence, in_inline, paren_depth,
            in_url, in_latex, seen_ja, last_cat, last_was_hiragana, tail,
        )

    def _fill_row(self, row: int, st: _GuardState) -> None:
        tbl = self.table
        if st.in_think:
            self.bitmask[row] = tbl.mask_all
            return

        # Choose base mask
        if (
            self.allow_en_prose
            or st.in_tool_call
            or (st.in_fence and not st.is_board_fence)
            or st.in_inline
            or st.in_url
            or st.in_latex
            or st.paren_depth > 0
        ):
            self.bitmask[row] = tbl.mask_no_cjk_bad
        elif st.last_cat == CAT_JA:
            self.bitmask[row] = self._mask_ja_prose
        elif st.last_cat == CAT_START and st.seen_ja and not st.in_fence:
            self.bitmask[row] = self._mask_ja_after_nl
        else:
            self.bitmask[row] = tbl.mask_no_cjk_bad

        # Context-specific 1-step bans
        if st.last_was_hiragana and tbl.ar_after_hira_tids:
            row_u = self.bitmask[row].view(np.uint32)
            for tid in tbl.ar_after_hira_tids:
                row_u[tid >> 5] &= np.uint32(~(1 << (tid & 31)) & 0xFFFFFFFF)

        # Incomplete UTF-8 byte sequence guard: block continuation bytes that complete a banned char
        if st.pending_utf8:
            row_u = self.bitmask[row].view(np.uint32)
            pend = st.pending_utf8
            for tid, cb in tbl.utf8_cont_tokens:
                comb = pend + cb
                tail = _utf8_pending_tail(comb)
                head = comb[: len(comb) - len(tail)] if tail else comb
                bad = False
                if head:
                    try:
                        hs = head.decode("utf-8")
                        if any(_is_non_cp932_kanji(c) or _is_banned_script(c) for c in hs):
                            bad = True
                    except UnicodeDecodeError:
                        bad = True
                if not bad and tail and not _partial_lead_can_yield_allowed_char(tail):
                    bad = True
                if bad:
                    row_u[tid >> 5] &= np.uint32(~(1 << (tid & 31)) & 0xFFFFFFFF)

    def masks(self, simulation_tokens, parents):
        self._consume_committed()
        rows = len(simulation_tokens) + 1
        states: list[_GuardState] = [self._state] * rows
        self._fill_row(0, self._state)
        for i, tid in enumerate(simulation_tokens):
            p = parents[i]
            parent_row = 0 if p == NO_PARENT else p + 1
            st = self._advance(states[parent_row], tid)
            states[i + 1] = st
            self._fill_row(i + 1, st)

        if self.inner is not None:
            inner_bytes, forced_pairs = self.inner.masks(simulation_tokens, parents)
            inner_arr = np.frombuffer(inner_bytes, dtype=np.int32).reshape(rows, self.mask_words)
            combined = np.bitwise_and(inner_arr, self.bitmask[:rows])
            # Safety fallback: never produce an all-zero row if grammar strictly requires a token
            empty = ~combined.any(axis=1)
            if empty.any():
                combined[empty] = inner_arr[empty]
            return combined.tobytes(), forced_pairs

        return self.bitmask[:rows].tobytes(), ()
