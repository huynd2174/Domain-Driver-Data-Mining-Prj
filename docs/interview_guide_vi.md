# Hướng dẫn hiểu dự án và chuẩn bị phỏng vấn

Dự án: **Vietnamese News Analytics and Multi-label Tag Classification**
Repo: https://github.com/huynd2174/Domain-Driver-Data-Mining-Prj

> Mọi con số trong tài liệu này lấy từ lần chạy notebook trên Kaggle (xem `reports/metrics/`). Nếu bạn
> chạy lại với cấu hình khác thì phải cập nhật lại số trước khi nói trong phỏng vấn.

## 1. Giải thích dự án cho người mới bắt đầu

Mỗi bài báo điện tử tiếng Việt được biên tập viên gắn khoảng 20 **tag** (từ khoá), ví dụ "giá vàng",
"liên bang nga", "điểm chuẩn". Tag dùng để tạo trang chủ đề, gợi ý bài liên quan và tìm kiếm.

Bài toán: đọc nội dung bài báo và **đoán ra tập tag**. Một bài có nhiều tag cùng lúc nên đây là
**phân loại đa nhãn (multi-label)**, không phải chọn 1 trong N lớp. Vì số tag khác nhau rất lớn (hơn
160 nghìn tag thô) nên người ta gọi là **extreme multi-label classification**.

Dự án gốc (12/2024, nhóm 3 người) đã có tiền xử lý, Logistic Regression, SGD và CNN. Bản nâng cấp
(12/2026) do mình làm lại giao thức đánh giá cho đúng, thêm phân tích dữ liệu, thêm mô hình mới và viết
lại toàn bộ thành một notebook chạy được trên Kaggle.

## 2. Bài toán kinh doanh

* Người dùng: biên tập viên của toà soạn.
* Đầu ra hữu ích: danh sách tag **gợi ý** đã xếp hạng, biên tập viên chọn hoặc bỏ.
* Đo lường: precision (bao nhiêu gợi ý đúng) và recall (lấy lại được bao nhiêu tag của biên tập viên).
  F1 cân bằng hai thứ này.
* Không chỉ đúng với tag phổ biến: macro-F1 và F1 theo nhóm tần suất cho biết mô hình có học được tag
  hiếm hay không.

## 3. Kiến trúc và luồng xử lý dữ liệu

```
articles_training.tsv
  → làm sạch văn bản (chữ thường, chuẩn hoá Unicode NFC, chuẩn hoá vị trí dấu "hòa"→"hoà", bỏ URL, dấu câu)
  → tạo fingerprint, gộp bài trùng (hợp nhất tag), bỏ bài < 20 từ
  → chia train/val/test 80/10/10 (seed 42)
  → từ điển tag = top-K tag phổ biến nhất CỦA TẬP TRAIN
  → TF-IDF âm tiết 1-2 gram (fit trên train)
  → các mô hình chấm điểm từng (bài, tag)
  → chọn ngưỡng hoặc top-k trên VALIDATION
  → đánh giá một lần trên TEST, phân tích lỗi
```

Code nằm trong `src/vnnews/`:

| File | Vai trò |
|---|---|
| `text.py` | chuẩn hoá và làm sạch tiếng Việt, fingerprint |
| `dataset.py` | báo cáo chất lượng dữ liệu, gộp trùng, chia tập |
| `labels.py` | tách tag, xây từ điển tag, ma trận nhãn |
| `models.py` | các mô hình chấm điểm |
| `evaluation.py` | ngưỡng, top-k, metrics, báo cáo theo nhãn |
| `viz.py` | style biểu đồ thống nhất |

## 4. Giải thích từng thuật toán

**Tách từ + TF-IDF (giữ từ code gốc).** Tiếng Việt viết cách nhau theo âm tiết, nên trước hết phải
ghép âm tiết thành từ ("liên_bang", "giá_vàng"). Năm 2024 nhóm dùng VnCoreNLP, dự phòng bằng underthesea;
bản nâng cấp giữ đúng pipeline đó (VnCoreNLP cần Java nên dùng underthesea), bỏ stopword theo danh sách
tự soạn của nhóm, rồi TF-IDF 100.000 đặc trưng như notebook gốc. TF-IDF cho trọng số cao với từ xuất
hiện nhiều trong bài nhưng ít trong toàn bộ tập. Mình có thêm thí nghiệm so sánh với TF-IDF âm tiết
1-2 gram không tách từ để xem bước tách từ có đáng tiền không.

**One-vs-Rest.** Huấn luyện một bộ phân loại nhị phân riêng cho mỗi tag ("bài này có tag X không?").
6.704 tag thì 6.704 bộ phân loại. Bản đầu tiên chạy trên Kaggle bị hết RAM vì `OneVsRestClassifier`
giữ toàn bộ 6.704 mô hình; mình sửa bằng cách huấn luyện theo từng khối tag và chỉ giữ lại cột điểm số.

**Multinomial Naive Bayes.** Mô hình xác suất đếm từ, rất nhanh, là baseline cổ điển cho văn bản.

**Logistic Regression.** Mô hình tuyến tính cho ra xác suất. Đây là mô hình của nhóm năm 2024, được chạy
lại công bằng (cùng chia tập, cùng cách chọn ngưỡng).

**Linear SVM.** Mô hình tuyến tính tối đa hoá khoảng cách lề; thường mạnh nhất trong nhóm tuyến tính cho
văn bản. Điểm số không phải xác suất nên chỉ so sánh trong cùng mô hình.

**kNN tag voting.** Tìm 30 bài train giống nhất (cosine trên TF-IDF), mỗi bài láng giềng "bỏ phiếu" cho
tag của nó với trọng số bằng bình phương độ giống. Không cần huấn luyện, dự đoán được mọi tag xuất hiện
ở láng giềng. Là baseline mạnh kinh điển cho extreme multi-label.

**Lexical match.** Quan sát từ EDA: phần lớn tag là tên riêng hoặc cụm từ chép nguyên văn từ bài. Mô
hình tìm các tag trong từ điển xuất hiện nguyên văn trong bài, rồi chấm điểm bằng xác suất "tag được gắn
khi cụm từ đó xuất hiện", học trên train (có làm mượt cộng 1).

**Hybrid.** Cộng có trọng số điểm của kNN, lexical và Logistic Regression. Trọng số chọn bằng grid search
trên validation.

**Chọn ngưỡng.** Mô hình cho điểm, cần quy tắc biến điểm thành quyết định: (a) một ngưỡng chung, hoặc
(b) lấy k tag điểm cao nhất mỗi bài. Cả hai được dò trên validation, chọn cái tốt hơn rồi mới áp dụng
cho test.

## 5. Lý do lựa chọn công nghệ

* **scikit-learn, numpy, scipy, pandas, matplotlib**: có sẵn trên Kaggle, chạy CPU, không cần API key.
* **Không dùng deep learning trong notebook chính**: mục tiêu là đánh giá công bằng và tái lập được;
  CNN/PhoBERT được tách sang notebook GPU tuỳ chọn.
* **Ma trận thưa (sparse)**: 6.704 nhãn × ~80 nghìn bài, ma trận dày sẽ tốn bộ nhớ.

## 6. Cách đọc các metrics

| Metric | Đọc thế nào |
|---|---|
| micro-F1 | Gộp toàn bộ cặp (bài, tag) rồi tính F1; bị chi phối bởi tag phổ biến. Metric chính. |
| macro-F1 | Trung bình F1 của từng tag; tag hiếm có trọng số như tag phổ biến. |
| samples-F1 | Trung bình F1 của từng bài; trải nghiệm của biên tập viên trên một bài. |
| Hamming loss | Tỉ lệ ô sai trong ma trận bài × tag. Gần 0 với mọi mô hình vì nhãn rất thưa, nên không dùng để xếp hạng. |
| Subset accuracy | Đoán đúng hoàn toàn cả tập tag. Gần 0 với ~20 tag/bài, nên không có ý nghĩa ở đây (đây là lý do Keras "accuracy" ~0 trong bản 2024). |
| P@5 | Trong 5 gợi ý đầu, bao nhiêu phần đúng. |
| recall vs all gold | Tỉ lệ tag thật (kể cả tag ngoài từ điển) được đoán đúng; đây là con số người dùng thực sự thấy. |

## 7. Kết quả thực nghiệm

__RESULTS__

## 8. Những lỗi thường gặp (và dự án đã sửa)

1. **Bài trùng nằm ở cả train và test** → điểm ảo. Sửa: gộp trùng trước khi chia.
2. **Xây từ điển tag trên toàn bộ dữ liệu** → rò rỉ thông tin test. Sửa: chỉ dùng train.
3. **Dò ngưỡng trên tập test** (CNN 2024) → điểm lạc quan. Sửa: dò trên validation.
4. **So sánh không công bằng**: LR dùng ngưỡng 0.5, CNN dùng ngưỡng đã dò. Sửa: mọi mô hình dùng cùng
   quy trình.
5. **Dùng accuracy cho multi-label** → luôn ~0, không nói lên gì.
6. **Nhầm Hamming loss thấp là tốt**: với nhãn thưa, đoán "không có tag nào" cũng có Hamming loss rất thấp.

## 9. Hạn chế

* Tag là từ khoá tự do, không phải danh mục chuẩn: "tp hcm" và "thành phố hồ chí minh" bị tính là hai
  nhãn khác nhau, nên một số "lỗi" thực ra là gợi ý chấp nhận được.
* Chỉ mô hình hoá top-K tag; recall so với toàn bộ tag thật bị chặn trên bởi độ phủ của từ điển.
* Chỉ một lần chia ngẫu nhiên, chưa có khoảng tin cậy.
* Tập `articles_testing.tsv` của môn học không có nhãn, nên không so sánh trực tiếp với bảng xếp hạng cũ.
* Dữ liệu không có ngày đăng, nên không chia theo thời gian được; trong thực tế tag mới xuất hiện liên tục.

## 10. Có thể cải tiến

* Fine-tune PhoBERT với đầu ra sigmoid (notebook GPU có sẵn khung).
* Chuẩn hoá tag (gộp từ đồng nghĩa, viết tắt) trước khi huấn luyện.
* Mô hình trích xuất cụm từ (keyphrase extraction) để đoán được tag ngoài từ điển.
* Ngưỡng riêng cho từng tag phổ biến, hiệu chỉnh xác suất trước khi trộn.
* Chia theo thời gian nếu có ngày đăng.

## 11. Câu hỏi phỏng vấn và câu trả lời mẫu

__QA__

## 12. Giới thiệu dự án trong 60 giây

__PITCH60__

## 13. Giới thiệu dự án trong 3 phút

__PITCH180__

## 14. Trình bày đóng góp cá nhân trung thực

* Bản gốc (12/2024) là bài tập nhóm 3 người: Phùng Khôi Nguyên, Nguyễn Đức Mạnh và bạn. Đừng nói một mình
  làm toàn bộ bản gốc. Nếu không nhớ rõ ai làm phần nào, hãy nói "nhóm đã xây dựng tiền xử lý và các mô
  hình CNN, LR".
* Bản nâng cấp (12/2026) là phần bạn có thể nhận là của mình: phát hiện và sửa lỗi đánh giá, viết lại
  pipeline, thêm EDA, thêm kNN, lexical, hybrid, phân tích lỗi, notebook Kaggle, test và tài liệu. Nên
  nói rõ là có dùng trợ lý AI để hỗ trợ viết code, và bạn đã đọc, chạy và hiểu từng phần.
* Câu mẫu: "Đây là project nhóm trong môn Khai phá dữ liệu hướng lĩnh vực. Sau đó em tự review lại, thấy
  cách đánh giá cũ bị rò rỉ dữ liệu, nên em làm lại toàn bộ giao thức đánh giá và benchmark."
