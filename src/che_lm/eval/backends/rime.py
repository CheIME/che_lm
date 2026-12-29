"""librime ctypes 后端：在隔离目录内加载 rime.dll，逐句回放取 top-1。

隔离约束（由调用方保证路径，本模块只做校验）：
- rime_dll、shared_dir、user_dir 都必须是显式传入的绝对路径，不扫描系统目录。
- 每句新建 session；句间不共享输入状态，避免上文/学习效应串扰。
- 用户词库由 user_dir 下的 {schema}.custom.yaml 禁用（见 setup_rime_runtime.py）。

RimeApi 结构体按 rime_api.h 的成员顺序解析函数指针；data_size 用于校验槽数。
"""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Sequence
from pathlib import Path

from ..datasets import EvalCase
from ..metrics import SentenceResult
from .base import Backend, BackendInfo

# rime_api.h 中 data_size 之后的函数指针顺序（librime 1.x 稳定）。
_API_MEMBERS: tuple[str, ...] = (
    "setup",
    "set_notification_handler",
    "initialize",
    "finalize",
    "start_maintenance",
    "is_maintenance_mode",
    "join_maintenance_thread",
    "deployer_initialize",
    "prebuild",
    "deploy",
    "deploy_schema",
    "deploy_config_file",
    "sync_user_data",
    "create_session",
    "find_session",
    "destroy_session",
    "cleanup_stale_sessions",
    "cleanup_all_sessions",
    "process_key",
    "commit_composition",
    "clear_composition",
    "get_commit",
    "free_commit",
    "get_context",
    "free_context",
    "get_status",
    "free_status",
    "set_option",
    "get_option",
    "set_property",
    "get_property",
    "get_schema_list",
    "free_schema_list",
    "get_current_schema",
    "select_schema",
    "schema_open",
    "config_open",
    "config_close",
    "config_get_bool",
    "config_get_int",
    "config_get_double",
    "config_get_string",
    "config_get_cstring",
    "config_update_signature",
    "config_begin_map",
    "config_next",
    "config_end",
    "simulate_key_sequence",
    "register_module",
    "find_module",
    "run_task",
    "get_shared_data_dir",
    "get_user_data_dir",
    "get_sync_dir",
    "get_user_id",
    "get_user_data_sync_dir",
    "config_init",
    "config_load_string",
    "config_set_bool",
    "config_set_int",
    "config_set_double",
    "config_set_string",
    "config_get_item",
    "config_set_item",
    "config_clear",
    "config_create_list",
    "config_create_map",
    "config_list_size",
    "config_begin_list",
    "get_input",
    "get_caret_pos",
    "select_candidate",
    "get_version",
    "set_caret_pos",
    "select_candidate_on_current_page",
    "candidate_list_begin",
    "candidate_list_next",
    "candidate_list_end",
    "user_config_open",
    "candidate_list_from_index",
    "get_prebuilt_data_dir",
    "get_staging_dir",
    "commit_proto",
    "context_proto",
    "status_proto",
    "get_state_label",
    "delete_candidate",
    "delete_candidate_on_current_page",
    "get_state_label_abbreviated",
    "set_input",
    "get_shared_data_dir_s",
    "get_user_data_dir_s",
    "get_prebuilt_data_dir_s",
    "get_staging_dir_s",
    "get_sync_dir_s",
    "highlight_candidate",
    "highlight_candidate_on_current_page",
    "change_page",
    "get_candidate_preview",
    "free_candidate_preview",
    "set_log_handler",
)

_BOOL = ctypes.c_int
_SESSION = ctypes.c_uint64


class RimeCandidate(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_char_p),
        ("comment", ctypes.c_char_p),
        ("reserved", ctypes.c_void_p),
    ]


class RimeMenu(ctypes.Structure):
    _fields_ = [
        ("page_size", ctypes.c_int),
        ("page_no", ctypes.c_int),
        ("is_last_page", _BOOL),
        ("highlighted_candidate_index", ctypes.c_int),
        ("num_candidates", ctypes.c_int),
        ("candidates", ctypes.POINTER(RimeCandidate)),
        ("select_keys", ctypes.c_char_p),
    ]


class RimeComposition(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_int),
        ("cursor_pos", ctypes.c_int),
        ("sel_start", ctypes.c_int),
        ("sel_end", ctypes.c_int),
        ("preedit", ctypes.c_char_p),
    ]


class RimeContext(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_int),
        ("composition", RimeComposition),
        ("menu", RimeMenu),
        ("commit_text_preview", ctypes.c_char_p),
        ("select_labels", ctypes.POINTER(ctypes.c_char_p)),
    ]


class RimeCommit(ctypes.Structure):
    _fields_ = [("data_size", ctypes.c_int), ("text", ctypes.c_char_p)]


class RimeSchemaListItem(ctypes.Structure):
    _fields_ = [
        ("schema_id", ctypes.c_char_p),
        ("name", ctypes.c_char_p),
        ("reserved", ctypes.c_void_p),
    ]


class RimeSchemaList(ctypes.Structure):
    _fields_ = [("size", ctypes.c_size_t), ("list", ctypes.POINTER(RimeSchemaListItem))]


class RimeTraits(ctypes.Structure):
    _fields_ = [
        ("data_size", ctypes.c_int),
        ("shared_data_dir", ctypes.c_char_p),
        ("user_data_dir", ctypes.c_char_p),
        ("distribution_name", ctypes.c_char_p),
        ("distribution_code_name", ctypes.c_char_p),
        ("distribution_version", ctypes.c_char_p),
        ("app_name", ctypes.c_char_p),
        ("modules", ctypes.POINTER(ctypes.c_char_p)),
        ("min_log_level", ctypes.c_int),
        ("log_dir", ctypes.c_char_p),
        ("prebuilt_data_dir", ctypes.c_char_p),
        ("staging_dir", ctypes.c_char_p),
    ]


class RimeApi:
    """从 rime_get_api() 返回的结构体中按偏移取函数指针。"""

    def __init__(self, lib: ctypes.CDLL):
        lib.rime_get_api.restype = ctypes.c_void_p
        lib.rime_get_api.argtypes = []
        ptr = lib.rime_get_api()
        if not ptr:
            raise RuntimeError("rime_get_api() returned NULL")
        self.ptr = ptr
        self.data_size = ctypes.c_int.from_address(ptr).value
        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        self.n_slots = self.data_size // ptr_size
        self.version = self._call_get_version(ptr, ptr_size)

    def _call_get_version(self, ptr: int, ptr_size: int) -> str:
        idx = _API_MEMBERS.index("get_version")
        if idx >= self.n_slots:
            return "unknown"
        fn_ptr = ctypes.c_void_p.from_address(ptr + ptr_size + ptr_size * idx).value
        if not fn_ptr:
            return "unknown"
        fn = ctypes.CFUNCTYPE(ctypes.c_char_p)(fn_ptr)
        return fn().decode("utf-8")

    def fn(self, name: str, restype, *argtypes):
        idx = _API_MEMBERS.index(name)
        ptr_size = ctypes.sizeof(ctypes.c_void_p)
        if idx >= self.n_slots:
            raise RuntimeError(
                f"RimeApi.{name} unavailable: librime {self.version} has "
                f"{self.n_slots} slots, member index {idx}"
            )
        fn_ptr = ctypes.c_void_p.from_address(self.ptr + ptr_size + ptr_size * idx).value
        if not fn_ptr:
            raise RuntimeError(f"RimeApi.{name} is NULL (librime too old?)")
        return ctypes.CFUNCTYPE(restype, *argtypes)(fn_ptr)


class RimeBackend(Backend):
    """在隔离目录内加载 rime.dll 并回放用例。"""

    name = "rime"

    def __init__(
        self,
        *,
        rime_dll: Path,
        shared_dir: Path,
        user_dir: Path,
        schema_id: str,
        input_mode: str = "set_input",
        final: str = "menu",
        sep: str = "contiguous",
        max_candidates: int = 5,
        deploy: bool = True,
        use_context: bool = False,
    ) -> None:
        if input_mode not in {"set_input", "keypress"}:
            raise ValueError(f"input_mode must be set_input|keypress, got {input_mode}")
        if final not in {"menu", "commit"}:
            raise ValueError(f"final must be menu|commit, got {final}")
        self.rime_dll = Path(rime_dll).resolve()
        self.shared_dir = Path(shared_dir).resolve()
        self.user_dir = Path(user_dir).resolve()
        self.schema_id = schema_id
        self.input_mode = input_mode
        self.final = final
        self.sep = sep
        self.max_candidates = max_candidates
        self.use_context = use_context
        self._ctx_pinyin_cache: dict[str, str] = {}

        for p, label in (
            (self.rime_dll, "rime_dll"),
            (self.shared_dir, "shared_dir"),
            (self.user_dir, "user_dir"),
        ):
            if not p.exists():
                raise FileNotFoundError(f"{label} not found: {p}")

        self._dll_dir_handle = None
        if hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(str(self.rime_dll.parent))
        self.lib = ctypes.CDLL(str(self.rime_dll))
        self.api = RimeApi(self.lib)
        self._initialized = False
        self._deploy = deploy

        self._setup = self.api.fn("setup", None, ctypes.POINTER(RimeTraits))
        self._initialize = self.api.fn("initialize", None, ctypes.POINTER(RimeTraits))
        self._finalize = self.api.fn("finalize", None)
        self._start_maintenance = self.api.fn("start_maintenance", _BOOL, _BOOL)
        self._join_maintenance = self.api.fn("join_maintenance_thread", None)
        self._create_session = self.api.fn("create_session", _SESSION)
        self._destroy_session = self.api.fn("destroy_session", _BOOL, _SESSION)
        self._select_schema = self.api.fn("select_schema", _BOOL, _SESSION, ctypes.c_char_p)
        self._process_key = self.api.fn("process_key", _BOOL, _SESSION, ctypes.c_int, ctypes.c_int)
        self._set_input = self.api.fn("set_input", _BOOL, _SESSION, ctypes.c_char_p)
        self._clear_composition = self.api.fn("clear_composition", None, _SESSION)
        self._commit_composition = self.api.fn("commit_composition", _BOOL, _SESSION)
        self._get_commit = self.api.fn("get_commit", _BOOL, _SESSION, ctypes.POINTER(RimeCommit))
        self._free_commit = self.api.fn("free_commit", _BOOL, ctypes.POINTER(RimeCommit))
        self._get_context = self.api.fn("get_context", _BOOL, _SESSION, ctypes.POINTER(RimeContext))
        self._free_context = self.api.fn("free_context", _BOOL, ctypes.POINTER(RimeContext))
        self._get_schema_list = self.api.fn(
            "get_schema_list", _BOOL, ctypes.POINTER(RimeSchemaList)
        )
        self._free_schema_list = self.api.fn(
            "free_schema_list", None, ctypes.POINTER(RimeSchemaList)
        )

    # ---- 生命周期 ----

    def initialize(self) -> None:
        if self._initialized:
            return
        traits = RimeTraits()
        traits.data_size = ctypes.sizeof(RimeTraits) - ctypes.sizeof(ctypes.c_int)
        traits.shared_data_dir = str(self.shared_dir).encode("utf-8")
        traits.user_data_dir = str(self.user_dir).encode("utf-8")
        traits.app_name = b"rime.che_lm.eval"
        traits.min_log_level = 2  # ERROR
        traits.log_dir = b""  # 只写 stderr
        self._setup(ctypes.byref(traits))
        self._initialize(ctypes.byref(traits))
        if self._deploy:
            if self._start_maintenance(1):
                self._join_maintenance()
        deployed = self.deployed_schemas()
        if deployed and self.schema_id not in deployed:
            raise RuntimeError(
                f"schema {self.schema_id!r} is not deployed; available: {sorted(deployed)}"
            )
        self._initialized = True

    def deployed_schemas(self) -> set[str]:
        """列出 user_dir 里实际编译好的 schema_id（部署后才有）。"""
        lst = RimeSchemaList()
        if not self._get_schema_list(ctypes.byref(lst)):
            return set()
        try:
            out: set[str] = set()
            for i in range(lst.size):
                item = lst.list[i]
                if item.schema_id:
                    out.add(item.schema_id.decode("utf-8", errors="replace"))
            return out
        finally:
            self._free_schema_list(ctypes.byref(lst))

    def close(self) -> None:
        if self._initialized:
            self._finalize()
            self._initialized = False
        if self._dll_dir_handle is not None:
            self._dll_dir_handle.close()
            self._dll_dir_handle = None

    def info(self) -> BackendInfo:
        return BackendInfo(
            name=self.name,
            version=self.api.version,
            detail={
                "schema_id": self.schema_id,
                "input_mode": self.input_mode,
                "final": self.final,
                "sep": self.sep,
                "use_context": self.use_context,
                "rime_dll": str(self.rime_dll),
                "shared_dir": str(self.shared_dir),
                "user_dir": str(self.user_dir),
            },
        )

    # ---- 单句回放 ----

    def _context_pinyin(self, context: str) -> str:
        """上文汉字 → 连续全拼。只用于构造 Rime 的 commit_history，不参与评分。"""
        from pypinyin import Style, lazy_pinyin  # noqa: PLC0415 - 延迟导入，不用时不加载

        cached = self._ctx_pinyin_cache.get(context)
        if cached is not None:
            return cached
        hz = "".join(ch for ch in context if "\u4e00" <= ch <= "\u9fff")
        py = "".join(lazy_pinyin(hz, style=Style.NORMAL, errors="ignore")).lower() if hz else ""
        if len(self._ctx_pinyin_cache) < 100_000:
            self._ctx_pinyin_cache[context] = py
        return py

    def _commit_context(self, session: int, context: str) -> None:
        """把上文拼音输进去让 Rime 自己解码并 commit，形成真实的 commit_history。

        Rime 的 contextual_suggestions 读的是 session 里已 commit 的文字，C API 没有直接注入
        文字的入口；走一遍 输入→commit 是最接近真实使用的做法。提交的是 Rime 解出的字，
        不是原文，可能有个别偏差，但这是 Rime 在产品里的真实上文。
        """
        py = self._context_pinyin(context)
        if not py:
            return
        if self.input_mode == "set_input":
            self._set_input(session, py.encode("utf-8"))
        else:
            for ch in py:
                self._process_key(session, ord(ch), 0)
        self._read_commit(session)

    def _read_menu_top(self, session: int) -> tuple[str, list[str]]:
        ctx = RimeContext()
        ctx.data_size = ctypes.sizeof(RimeContext) - ctypes.sizeof(ctypes.c_int)
        if not self._get_context(session, ctypes.byref(ctx)):
            return "", []
        try:
            texts: list[str] = []
            n = ctx.menu.num_candidates
            if ctx.menu.candidates and n > 0:
                for i in range(min(n, self.max_candidates)):
                    c = ctx.menu.candidates[i]
                    if c.text:
                        texts.append(c.text.decode("utf-8", errors="replace"))
            return (texts[0] if texts else ""), texts
        finally:
            self._free_context(ctypes.byref(ctx))

    def _read_commit(self, session: int) -> str:
        if not self._commit_composition(session):
            return ""
        commit = RimeCommit()
        commit.data_size = ctypes.sizeof(RimeCommit) - ctypes.sizeof(ctypes.c_int)
        if not self._get_commit(session, ctypes.byref(commit)):
            return ""
        try:
            return commit.text.decode("utf-8", errors="replace") if commit.text else ""
        finally:
            self._free_commit(ctypes.byref(commit))

    def predict_one(self, case: EvalCase) -> SentenceResult:
        self.initialize()
        raw = case.input_string(self.sep)
        t0 = time.perf_counter()
        session = self._create_session()
        if not session:
            return SentenceResult(
                case.case_id, case.domain, case.sentence, "", False, "create_session_failed"
            )
        try:
            if not self._select_schema(session, self.schema_id.encode("utf-8")):
                return SentenceResult(
                    case.case_id, case.domain, case.sentence, "", False, "select_schema_failed"
                )

            # 上文：先提交 context 形成 commit_history，计时从目标句输入开始
            if self.use_context and case.context:
                self._commit_context(session, case.context)
                t0 = time.perf_counter()

            if self.input_mode == "set_input":
                if not self._set_input(session, raw.encode("utf-8")):
                    return SentenceResult(
                        case.case_id, case.domain, case.sentence, "", False, "set_input_failed"
                    )
            else:
                for ch in raw:
                    self._process_key(session, ord(ch), 0)

            if self.final == "commit":
                text = self._read_commit(session)
                reason = "" if text else "empty_commit"
            else:
                text, _cands = self._read_menu_top(session)
                reason = "" if text else "empty_candidate"
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SentenceResult(
                case.case_id, case.domain, case.sentence, text, bool(text), reason, elapsed
            )
        finally:
            self._clear_composition(session)
            self._destroy_session(session)

    def predict(self, cases: Sequence[EvalCase]) -> list[SentenceResult]:
        return [self.predict_one(c) for c in cases]
