"""Write a small SYNTHETIC dataset in the original TSV format for smoke tests / CI.

The output is clearly not real news; it only exercises the notebook code path.
Usage: python scripts/make_synthetic_data.py <out_dir> [n_docs]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

TOPICS = {
    "bóng đá": ["trận đấu", "bàn thắng", "huấn luyện viên", "đội tuyển", "cầu thủ", "v league", "sân vận động"],
    "giá vàng": ["thị trường", "ngân hàng", "lãi suất", "nhà đầu tư", "đồng usd", "vàng miếng", "sjc"],
    "bão": ["mưa lớn", "gió giật", "sơ tán", "khí tượng", "lũ quét", "miền trung", "sạt lở"],
    "giáo dục": ["học sinh", "điểm chuẩn", "xét tuyển", "giáo viên", "đại học", "thi tốt nghiệp", "học phí"],
    "thế giới": ["liên bang nga", "ukraine", "israel", "hezbollah", "lệnh ngừng bắn", "đàm phán", "liên hợp quốc"],
}
FILLER = "theo thông tin mới nhất hôm nay các chuyên gia cho biết tình hình đang được theo dõi chặt chẽ".split()


def main(out_dir: str, n: int = 3000, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    names = list(TOPICS)
    rows = []
    for i in range(n):
        main_t = names[rng.integers(len(names))]
        words = TOPICS[main_t]
        body = []
        for _ in range(rng.integers(4, 12)):
            sent = list(rng.choice(words, size=4)) + list(rng.choice(FILLER, size=8))
            rng.shuffle(sent)
            body.append(" ".join(sent).capitalize() + ".")
        tags = [main_t] + list(rng.choice(words, size=rng.integers(3, 6), replace=False))
        rows.append({"content": " ".join(body), "tags": ",".join(t.title() for t in tags)})
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "articles_training.tsv", sep="\t", index=False)
    df[["content"]].head(300).to_csv(out / "articles_testing.tsv", sep="\t", index=False)
    print(f"wrote synthetic data ({n} rows) to {out}")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 3000)
