"""RimeBackend 单测：需要隔离运行时就位，否则整文件 skip。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from che_lm.eval.backends.rime import RimeBackend
from che_lm.eval.datasets import EvalCase

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "evals" / "rime"
READY = (RT / "bin" / "rime.dll").is_file() and (RT / "user" / "rime_frost.schema.yaml").is_file()

pytestmark = pytest.mark.skipif(not READY, reason="isolated rime runtime not set up")


@pytest.fixture(scope="module")
def backend() -> RimeBackend:
    be = RimeBackend(
        rime_dll=RT / "bin" / "rime.dll",
        shared_dir=RT / "shared",
        user_dir=RT / "user",
        schema_id="rime_frost",
        input_mode="set_input",
        final="menu",
    )
    be.initialize()
    yield be
    be.close()


def test_info_reports_version_and_isolation_paths(backend: RimeBackend):
    info = backend.info()
    assert info.name == "rime"
    assert info.version.startswith("1.")
    d = info.detail
    assert Path(d["rime_dll"]).resolve() == (RT / "bin" / "rime.dll").resolve()
    assert Path(d["user_dir"]).resolve() == (RT / "user").resolve()
    assert "%APPDATA%" not in d["user_dir"]
    assert "AppData" not in d["user_dir"]


def test_predict_simple_sentence(backend: RimeBackend):
    c = EvalCase("t1", "t", "今天天气不错", ["jin", "tian", "tian", "qi", "bu", "cuo"], "")
    r = backend.predict_one(c)
    assert r.ok and r.pred == "今天天气不错" and r.reason == ""
    assert r.latency_ms is not None and r.latency_ms > 0


def test_sessions_are_isolated_between_sentences(backend: RimeBackend):
    # 第一句故意解错（xian 歧义），第二句不应受其影响
    c1 = EvalCase("t2", "t", "西安是个好地方", ["xi", "an", "shi", "ge", "hao", "di", "fang"], "")
    c2 = EvalCase(
        "t3", "t", "我们一起去吃饭吧", ["wo", "men", "yi", "qi", "qu", "chi", "fan", "ba"], ""
    )
    r1 = backend.predict_one(c1)
    r2 = backend.predict_one(c2)
    assert r1.ok and r2.ok
    assert r2.pred == "我们一起去吃饭吧"


def test_apostrophe_separator_disambiguates_xian(backend: RimeBackend):
    backend.sep = "apostrophe"
    try:
        c = EvalCase(
            "t4", "t", "西安是个好地方", ["xi", "an", "shi", "ge", "hao", "di", "fang"], ""
        )
        r = backend.predict_one(c)
        assert r.pred == "西安是个好地方"
    finally:
        backend.sep = "contiguous"


def test_invalid_schema_fails_explicitly():
    # librime 对不存在的 schema_id 会静默回退到 .default 并返回 True，
    # get_current_schema 也照样回显请求的 id，所以只能在部署后用 get_schema_list 校验。
    be = RimeBackend(
        rime_dll=RT / "bin" / "rime.dll",
        shared_dir=RT / "shared",
        user_dir=RT / "user",
        schema_id="no_such_schema_xyz",
    )
    try:
        with pytest.raises(RuntimeError, match="not deployed"):
            be.initialize()
    finally:
        be.close()


def test_deployed_schemas_includes_frost(backend: RimeBackend):
    deployed = backend.deployed_schemas()
    assert "rime_frost" in deployed
    assert all(isinstance(s, str) and s for s in deployed)


def test_constructor_rejects_bad_args():
    with pytest.raises(ValueError, match="input_mode"):
        RimeBackend(
            rime_dll=RT / "bin" / "rime.dll",
            shared_dir=RT / "shared",
            user_dir=RT / "user",
            schema_id="rime_frost",
            input_mode="bogus",
        )
    with pytest.raises(ValueError, match="final"):
        RimeBackend(
            rime_dll=RT / "bin" / "rime.dll",
            shared_dir=RT / "shared",
            user_dir=RT / "user",
            schema_id="rime_frost",
            final="bogus",
        )
    with pytest.raises(FileNotFoundError):
        RimeBackend(
            rime_dll=RT / "bin" / "nope.dll",
            shared_dir=RT / "shared",
            user_dir=RT / "user",
            schema_id="rime_frost",
        )


def test_git_available_for_setup():
    # setup_rime_runtime 依赖 git；仅提示，不影响评测
    assert shutil.which("git") is not None
