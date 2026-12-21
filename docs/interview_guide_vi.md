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

Dự án gốc (12/2024, nhóm 3 người) đã có tiền xử lý (tách từ, stopword), phân tích tag, TF-IDF +
SGDClassifier / Logistic Regression và CNN. Bản nâng cấp (12/2026) **giữ nguyên code gốc làm nền**: chạy
lại đúng pipeline cũ trên dữ liệu đầy đủ (Part A), rồi mới sửa giao thức đánh giá (gộp bài trùng, từ điển
tag chỉ từ train, chọn ngưỡng trên validation), thêm phân tích dữ liệu, thêm mô hình mới và đóng gói thành
một notebook chạy Run All trên Kaggle.

## 2. Bài toán kinh doanh

* Người dùng: biên tập viên của toà soạn.
* Đầu ra hữu ích: danh sách tag **gợi ý** đã xếp hạng, biên tập viên chọn hoặc bỏ.
* Đo lường: precision (bao nhiêu gợi ý đúng) và recall (lấy lại được bao nhiêu tag của biên tập viên).
  F1 cân bằng hai thứ này.
* Không chỉ đúng với tag phổ biến: macro-F1 và F1 theo nhóm tần suất cho biết mô hình có học được tag
  hiếm hay không.

## 3. Kiến trúc và luồng xử lý dữ liệu

```
articles_training.tsv (99.850 bài)
  PART A – chạy lại code gốc
  → bỏ dòng trùng y hệt, bỏ bài chỉ có 1 câu            (train_data_preprocessed.ipynb)
  → regex giữ chữ tiếng Việt, tách từ (underthesea), bỏ stopword của nhóm, chữ thường
  → top 6.704 tag, chia 90/10 seed 23, TF-IDF 100k, OvR SGD / LR, predict()   (sol_with_ml.ipynb)
  PART B – audit: tìm bài trùng sau chuẩn hoá (khác hoa/thường, dấu câu, tag) và đo rò rỉ
  PART D – giao thức đã sửa, CÙNG văn bản đã tiền xử lý
  → gộp bài trùng (hợp nhất tag), bỏ bài < 20 từ
  → chia train/val/test 80/10/10 (seed 42)
  → từ điển 6.704 tag CỦA TẬP TRAIN, TF-IDF 100k fit trên train
  → các mô hình chấm điểm từng (bài, tag)
  → chọn ngưỡng hoặc top-k trên VALIDATION
  → đánh giá một lần trên TEST, khoảng tin cậy bootstrap, phân tích lỗi
```

Code nằm trong `src/vnnews/`:

| File | Vai trò |
|---|---|
| `legacy.py` | tiền xử lý gốc của nhóm (regex, tách từ, stopword, tag), port nguyên văn |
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

**Hybrid.** Cộng có trọng số điểm của kNN, lexical và Linear SVM (điểm SVM được đưa về xác suất bằng
Platt scaling học trên train). Trọng số chọn bằng grid search trên validation: kNN 0, lexical 0,2,
SVM 0,8.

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

Số liệu từ các lần chạy đầy đủ trên Kaggle ngày 18/12/2026 (notebook Private): notebook CPU Version 4
(toàn bộ 99.850 bài, tách từ bằng VnCoreNLP như năm 2024, 9,4 giờ) và notebook GPU Version 1 (T4, 3,6 giờ). Bảng gốc nằm trong `reports/metrics/`.

**Chạy lại code gốc (chia 90/10 seed 23, `predict()`):**

| Mô hình | Năm 2024 báo cáo | Chạy lại |
|---|---|---|
| SGDClassifier | micro-F1 0,214 | 0,220 |
| Logistic Regression | micro-F1 0,334 | 0,338 |
| CNN ver1 (ngưỡng dò trên test như năm 2024) | micro-F1 0,448 | 0,448 |
| CNN ver2 (mẫu theo cụm K-Means, 10.214 tag) | micro-F1 0,423 | 0,413 |

→ Code gốc tái lập được: SGD/LR lệch dưới 0,006, CNN ver1 khớp, CNN ver2 thấp hơn 0,01 (huấn luyện mạng
nơ-ron trên GPU không hoàn toàn tất định).

**Giao thức đã sửa (6.704 tag, 9.779 bài test, quy tắc quyết định chọn trên validation):**

| Mô hình | micro-F1 | macro-F1 | P@1 | P@5 |
|---|---|---|---|---|
| **Hybrid (kNN + lexical + SVM đã hiệu chỉnh)** | **0,599** | **0,526** | 0,90 | 0,74 |
| Linear SVM | 0,588 | 0,519 | 0,90 | 0,73 |
| SGDClassifier | 0,556 | 0,469 | 0,86 | 0,68 |
| kNN tag voting | 0,475 | 0,383 | 0,83 | 0,60 |
| Logistic Regression | 0,460 | 0,331 | 0,82 | 0,63 |
| Lexical match | 0,425 | 0,358 | 0,70 | 0,54 |
| TextCNN (kiến trúc 2024, GPU) | 0,421 | 0,317 | 0,71 | 0,53 |
| Multinomial NB | 0,308 | 0,176 | 0,54 | 0,41 |
| Popularity (dummy) | 0,025 | 0,000 | 0,08 | 0,04 |
| LR theo cách quyết định 2024 (p ≥ 0,5) | 0,324 | 0,174 | | |

Cách đọc nhanh:
* Cùng một mô hình SGD, chỉ đổi cách chọn ngưỡng (dò trên validation thay vì `predict()`) đã tăng
  micro-F1 từ 0,220 lên 0,556. `predict()` chỉ giữ 1,4–2,6 tag mỗi bài nên precision cao (0,81–0,90)
  nhưng recall rất thấp (0,12–0,20).
* Linear SVM tốt nhất ở mọi nhóm tần suất tag (F1 0,48 với tag có 26–50 ví dụ, 0,76 với tag > 1.000 ví dụ).
* Chỉ 52,8 % tag của tập test nằm trong 6.704 tag phổ biến, nên recall so với toàn bộ tag thật tối đa
  cũng thấp (mô hình tốt nhất: 0,32).
* Rò rỉ do bài trùng y hệt trong cách chia cũ nhỏ (26 bài, 0,27 % tập test). Bài gần trùng (cosine ≥ 0,9)
  chiếm 16,3 %; bỏ chúng đi thì hybrid còn 0,578.
* Hybrid 0,599 [0,596; 0,602] cao hơn SVM 0,588 [0,585; 0,592], hai khoảng tin cậy bootstrap không
  chồng nhau. Phần lợi đến từ việc thêm lexical vào SVM (trọng số kNN được chọn là 0).
* Ablation cùng 100k đặc trưng, mỗi lần đổi một thứ: TF-IDF sublinear tăng 0,588 → 0,602 gần như không tốn
  thêm thời gian; bỏ tách từ, dùng âm tiết 1-2 gram chỉ thêm 0,003 (0,606) nhưng lâu gấp 3,5 lần.
* CNN 0,448 năm 2024 là lạc quan vì ngưỡng dò trên tập test. Cùng kiến trúc, dừng sớm và chọn ngưỡng
  trên validation, chỉ còn 0,421 [0,416; 0,424], thấp hơn cả SGD, và tốn 51 phút GPU.
* "Knowledge mining" năm 2024 báo 0 % bài có tên người trùng tag, vì code so từng ký tự với tag. Sửa
  lại thì 67 % bài có nhắc tên người có tên đó trong tag.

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
* Chỉ một lần chia ngẫu nhiên; có khoảng tin cậy bootstrap trên tập test nhưng chưa có cross-validation.
* Tập `articles_testing.tsv` của môn học không có nhãn, nên không so sánh trực tiếp với bảng xếp hạng cũ.
* Dữ liệu không có ngày đăng, nên không chia theo thời gian được; trong thực tế tag mới xuất hiện liên tục.

## 10. Có thể cải tiến

* Fine-tune PhoBERT với đầu ra sigmoid (notebook GPU có sẵn khung).
* Chuẩn hoá tag (gộp từ đồng nghĩa, viết tắt) trước khi huấn luyện.
* Mô hình trích xuất cụm từ (keyphrase extraction) để đoán được tag ngoài từ điển.
* Ngưỡng riêng cho từng tag phổ biến, hiệu chỉnh xác suất trước khi trộn.
* Chia theo thời gian nếu có ngày đăng.

## 11. Câu hỏi phỏng vấn và câu trả lời mẫu

**1. Bài toán này khác phân loại văn bản thông thường ở đâu?**
Mỗi bài có nhiều nhãn cùng lúc (~20 tag) và không gian nhãn rất lớn (6.704 tag được mô hình hoá, hơn
160 nghìn tag thô). Vì vậy không dùng softmax chọn một lớp mà chấm điểm từng tag rồi quyết định giữ bao
nhiêu tag, và phải dùng metric đa nhãn (micro/macro/samples F1) thay cho accuracy.

**2. Bản nâng cấp có bỏ code cũ không?**
Không. Notebook chạy lại đúng pipeline gốc trước (cùng regex, tách từ, stopword, 6.704 tag, chia 90/10
seed 23, TF-IDF 100k, OvR SGD/LR, `predict()`), so số với kết quả 2024, rồi mới sửa từng điểm và đo
xem mỗi điểm sửa thay đổi kết quả bao nhiêu. Code gốc vẫn nằm nguyên trong `model/`.

**3. Rò rỉ dữ liệu (data leakage) trong bản cũ nằm ở đâu?**
(a) Bản cũ chỉ bỏ dòng trùng y hệt; bài đăng lại khác chữ hoa, dấu câu hoặc khác tag vẫn còn và có thể
rơi vào cả train lẫn test. (b) Danh sách 6.704 tag đếm trên toàn bộ dữ liệu, kể cả test. (c) Ngưỡng của
CNN được dò trên tập test, nên F1 0,448 báo cáo năm 2024 là lạc quan.

**4. Vì sao cần tập validation?**
Mọi lựa chọn (ngưỡng, số tag k, trọng số trộn) đều là "huấn luyện". Nếu chọn trên test thì test không còn
là dữ liệu chưa thấy. Validation dùng để chọn, test chỉ chạm một lần.

**5. Chọn ngưỡng hay top-k?**
Cả hai được dò trên validation và lấy cách cho micro-F1 cao hơn. Ngưỡng chung cho phép bài dài nhận
nhiều tag hơn; top-k đơn giản và ổn định khi điểm số giữa các bài không cùng thang đo (kNN, lexical).

**6. Tại sao micro-F1 là metric chính mà vẫn báo macro-F1?**
Micro-F1 phản ánh tổng số gợi ý đúng, gần với trải nghiệm thực tế nhưng bị tag phổ biến chi phối.
Macro-F1 cho tag hiếm trọng số ngang tag phổ biến, cho biết mô hình có học được đuôi dài hay không.

**7. Vì sao accuracy của Keras gần 0 trong bản 2024?**
Subset accuracy yêu cầu đoán đúng hoàn toàn cả ~20 tag; gần như không bao giờ xảy ra. Metric này
không có ý nghĩa cho bài toán này.

**8. Hamming loss thấp có phải là tốt không?**
Không nhất thiết. Ma trận nhãn rất thưa, đoán "không có tag nào" cũng có Hamming loss gần 0. Vì vậy
mình báo cáo nhưng không dùng để xếp hạng mô hình.

**9. One-vs-Rest là gì và có vấn đề gì?**
Huấn luyện một bộ phân loại nhị phân cho mỗi tag. Ưu điểm: đơn giản, song song được. Nhược điểm: bỏ qua
tương quan giữa các tag, và tốn bộ nhớ: lần chạy đầu trên Kaggle bị hết RAM vì `OneVsRestClassifier` giữ
6.704 mô hình. Mình sửa bằng cách huấn luyện theo khối tag và chỉ giữ lại cột điểm số.

**10. kNN tag voting hoạt động thế nào và vì sao hợp với bài toán?**
Tìm 30 bài train giống nhất (cosine trên TF-IDF), cộng tag của chúng với trọng số độ giống bình phương.
Không cần huấn luyện, tự nhiên xử lý được tag hiếm (chỉ cần một bài hàng xóm có tag đó), và bài báo
thường có các bài cùng sự kiện rất giống nhau.

**11. Mô hình lexical là gì?**
Rất nhiều tag xuất hiện nguyên văn trong bài ("giá vàng"). Mô hình tìm tag có trong văn bản và chấm điểm
bằng xác suất "tag được gán khi cụm từ đó xuất hiện", ước lượng trên train. Đơn giản, dễ giải thích, và
cho biết tag nào chỉ cần khớp chuỗi.

**12. Hybrid được trộn như thế nào? Có overfit không?**
Tổng có trọng số của điểm kNN, lexical và SVM (SVM được Platt scaling về thang [0, 1]). Trọng số chọn
bằng grid search trên validation, không nhìn test. Chỉ 3 tham số nên rủi ro overfit thấp. Bootstrap
trên test: hybrid 0,599 [0,596; 0,602] so với SVM 0,588 [0,585; 0,592], không chồng nhau. Bản trước
trộn LR thay vì SVM thì thua SVM đơn lẻ (0,527), nên mình đổi sang SVM.

**13. Làm sao biết mô hình A tốt hơn B thật sự hay do may mắn?**
Bootstrap theo bài trên tập test: lấy mẫu lại bài 300 lần, mọi mô hình dùng cùng các mẫu, tính khoảng
tin cậy 95% cho micro-F1 và cho hiệu số so với LR theo cách quyết định năm 2024. Nếu khoảng của hiệu số
không chứa 0 thì chênh lệch đáng tin.

**14. Tách từ tiếng Việt có cần không?**
Nhóm dùng VnCoreNLP/underthesea vì tiếng Việt viết cách theo âm tiết. Mình giữ bước này và thêm thí
nghiệm ablation: so với TF-IDF âm tiết 1-2 gram không tách từ, xem tách từ (bước tốn thời gian nhất) có
cải thiện kết quả không. Kết quả: âm tiết chỉ hơn 0,003 (0,606 so với 0,602) nhưng lâu gấp 3,5 lần, nên
tách từ không phải chỗ còn lỗi. Đây là kiểu câu hỏi "chi phí có xứng với lợi ích" mà doanh nghiệp quan tâm.

**15. Vì sao không dùng PhoBERT ngay?**
Cần GPU và thời gian huấn luyện dài cho 6.704 đầu ra; mục tiêu trước hết là giao thức đánh giá đúng và
baseline mạnh. TextCNN của nhóm đã chạy trên GPU: 0,421, thấp hơn SVM 0,588, nên mạng nơ-ron đơn giản
không tự động tốt hơn. PhoBERT có sẵn trong notebook GPU nhưng chưa chạy nên mình không báo cáo số.

**16. Mô hình sai ở đâu nhiều nhất?**
Tag hiếm (ít ví dụ train), tag trừu tượng không xuất hiện trong văn bản, bài ngắn, và tag gần nghĩa
("tp hcm" với "thành phố hồ chí minh") bị tính là sai dù về nghiệp vụ có thể chấp nhận. Notebook có
F1 theo nhóm tần suất, theo độ dài bài và danh sách false positive / false negative phổ biến.

**17. Nếu đưa vào sản phẩm thật thì làm gì tiếp?**
Dùng như công cụ gợi ý (biên tập viên duyệt), chuẩn hoá tag trước, chia theo thời gian để mô phỏng tag
mới, theo dõi tỉ lệ gợi ý được chấp nhận, huấn luyện lại định kỳ, và thêm trích xuất cụm từ cho tag mới.

**18. Bạn kiểm tra code thế nào?**
Unit test trên dữ liệu tổng hợp (chuẩn hoá, gộp trùng, chia tập, mô hình, metric), và GitHub Actions
chạy toàn bộ notebook ở chế độ nhanh trên dữ liệu tổng hợp mỗi lần push. Dữ liệu tổng hợp chỉ để kiểm
tra code, không dùng làm kết quả.

**19. Phần nào là của bạn?**
Xem mục 14: bản gốc là của nhóm; phần nâng cấp (audit, sửa giao thức, mô hình mới, đánh giá, đóng gói)
là phần mình làm, có dùng trợ lý AI hỗ trợ code và mình đã chạy, đọc và kiểm tra lại.

## 12. Giới thiệu dự án trong 60 giây

"Đây là project nhóm năm 2024 về gợi ý tag cho bài báo tiếng Việt: mỗi bài có khoảng 20 tag và có
6.704 tag phổ biến cần dự đoán. Năm 2026 em nâng cấp lại từ chính code của nhóm. Bước đầu em chạy lại
pipeline gốc trên toàn bộ 99.850 bài và ra đúng số cũ, Logistic Regression micro-F1 khoảng 0,33. Sau đó
em sửa giao thức đánh giá: gộp bài trùng trước khi chia, từ điển tag chỉ lấy từ tập train, chọn ngưỡng
trên tập validation thay vì dùng `predict()`. Riêng việc chọn ngưỡng đúng cách đã đưa SGD từ 0,22 lên
0,56. Mô hình tốt nhất là Linear SVM với micro-F1 0,588 và macro-F1 0,519, gợi ý đầu tiên đúng 90 %.
Toàn bộ chạy lại được bằng một notebook Run All trên Kaggle, có test và CI." 

## 13. Giới thiệu dự án trong 3 phút

1. **Bối cảnh (20 giây).** Báo điện tử gắn khoảng 20 tag cho mỗi bài để tạo trang chủ đề và gợi ý bài
   liên quan. Bài toán là đọc nội dung và gợi ý tag: phân loại đa nhãn với 6.704 tag, phân bố đuôi dài
   (160 nghìn tag thô, 39 % tag chỉ dùng một lần).
2. **Dự án gốc (30 giây).** Nhóm 3 người làm năm 2024: tách từ bằng VnCoreNLP/underthesea, bỏ stopword,
   TF-IDF 100k, One-vs-Rest SGD và Logistic Regression, thêm CNN. Kết quả báo cáo: LR micro-F1 0,334,
   CNN 0,448.
3. **Em làm gì (60 giây).** Em không viết lại từ đầu mà chạy lại đúng code gốc trước, ra 0,338 (CNN 0,448), khớp số
   cũ. Rồi em kiểm tra từng bước: (a) bài trùng sau khi chuẩn hoá có thể nằm cả ở train và test; (b) danh
   sách tag đếm trên toàn bộ dữ liệu; (c) ngưỡng CNN dò trên tập test; (d) LR dùng ngưỡng 0,5 mặc định nên
   chỉ đoán 2–3 tag mỗi bài. Em sửa bằng cách gộp bài trùng, chia train/val/test, mọi quyết định chọn trên
   validation, test chỉ chạm một lần. Em thêm Linear SVM, kNN, mô hình khớp cụm từ và mô hình trộn, cùng
   khoảng tin cậy bootstrap.
4. **Kết quả (40 giây).** Chọn ngưỡng đúng cách là thay đổi lớn nhất: SGD từ 0,220 lên 0,556. Mô hình
   tốt nhất (SVM trộn khớp cụm từ): micro-F1 0,599, gợi ý đầu tiên đúng 90 %, top 5 đúng 74 %. CNN của nhóm
   khi đánh giá đúng chỉ còn 0,421. Rò rỉ do trùng lặp
   hoá ra nhỏ (0,27 % tập test), em báo cáo trung thực chứ không phóng đại.
5. **Bài học và hướng tiếp (30 giây).** Đánh giá đúng quan trọng hơn đổi mô hình. Giới hạn lớn nhất là
   một nửa tag thật nằm ngoài 6.704 tag, nên bước tiếp theo là chuẩn hoá tag và trích xuất cụm từ; PhoBERT có
   notebook GPU nhưng em chưa chạy nên chưa nói số.

## 14. Trình bày đóng góp cá nhân trung thực

* Bản gốc (12/2024) là bài tập nhóm 3 người: Phùng Khôi Nguyên, Nguyễn Đức Mạnh và bạn. Đừng nói một mình
  làm toàn bộ bản gốc. Nếu không nhớ rõ ai làm phần nào, hãy nói "nhóm đã xây dựng tiền xử lý và các mô
  hình CNN, LR".
* Bản nâng cấp (12/2026) là phần bạn có thể nhận là của mình: phát hiện và sửa lỗi đánh giá, viết lại
  pipeline, thêm EDA, thêm kNN, lexical, hybrid, phân tích lỗi, notebook Kaggle, test và tài liệu. Nên
  nói rõ là có dùng trợ lý AI để hỗ trợ viết code, và bạn đã đọc, chạy và hiểu từng phần.
* Câu mẫu: "Đây là project nhóm trong môn Khai phá dữ liệu hướng lĩnh vực. Sau đó em tự review lại, thấy
  cách đánh giá cũ bị rò rỉ dữ liệu, nên em làm lại toàn bộ giao thức đánh giá và benchmark."
