"""Test fixtures. The synthetic corpus below is ONLY for exercising code paths;
it is not Vietnamese news and no result computed on it is reported anywhere."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TOPICS = {
    "bóng đá": ["trận đấu", "bàn thắng", "huấn luyện viên", "đội tuyển", "cầu thủ"],
    "giá vàng": ["thị trường", "ngân hàng", "lãi suất", "nhà đầu tư", "đồng usd"],
    "bão": ["mưa lớn", "gió giật", "sơ tán", "khí tượng", "lũ quét"],
    "giáo dục": ["học sinh", "điểm chuẩn", "xét tuyển", "giáo viên", "đại học"],
}


def make_corpus(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(TOPICS)
    rows = []
    for i in range(n):
        main = names[rng.integers(len(names))]
        words = TOPICS[main]
        body = " ".join(rng.choice(words, size=25)) + f". Bài viết số {i} về {main}. Tin tức hôm nay."
        tags = [main] + list(rng.choice(words, size=3, replace=False))
        rows.append({"content": body, "tags": ",".join(t.title() for t in tags)})
    df = pd.DataFrame(rows)
    # inject duplicates with conflicting tags and a boiler-plate stub
    dup = df.iloc[[0]].copy()
    dup["tags"] = "Tag Khác"
    stub = pd.DataFrame([{"content": "Mời quý vị và các bạn đón xem video dưới đây:", "tags": "video"}])
    return pd.concat([df, df.iloc[[1]], dup, stub], ignore_index=True)


@pytest.fixture
def corpus():
    return make_corpus()
