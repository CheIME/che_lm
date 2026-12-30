import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让 scripts/ 可导入

from scripts.annotate_g2pw import parse_shard_spec  # noqa: E402


def test_parse_shard_spec_ranges_and_singles() -> None:
    assert parse_shard_spec(None) is None
    assert parse_shard_spec([]) is None
    assert parse_shard_spec(["3"]) == {3}
    assert parse_shard_spec(["0-2", "5"]) == {0, 1, 2, 5}
    assert parse_shard_spec(["10-12", "12-13", " 7 "]) == {7, 10, 11, 12, 13}


def test_parse_shard_spec_rejects_reversed_range() -> None:
    with pytest.raises(ValueError):
        parse_shard_spec(["5-3"])
