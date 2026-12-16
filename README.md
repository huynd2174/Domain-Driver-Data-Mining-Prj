# Vietnamese news tagging

[Full experiment](notebooks/01_original_framework.ipynb) · [Results](reports/kaggle_benchmark.csv) · [Interview notes in Vietnamese](docs/interview_guide_vi.md)

Which approach can recover more of an article's tags? Logistic regression led this experiment on a held-out set of 14,795 articles. Its full-vocabulary micro-F1 was 0.29791, just above hinge SGD at 0.29662. A broader CNN label set improved vocabulary coverage but predicted fewer correct tags. These short CNN experiments do not establish a general ranking of model architectures.

## Run on Kaggle

1. Import **01_original_framework.ipynb**. Attach [DDDM_dataset_public](https://www.kaggle.com/datasets/phngkhinguyn/dddm-dataset-public) with `articles_training.tsv` and the original stopword file `vietnamese-stopwords-dash.txt` from the project or the matching Kaggle input. Verify the logged row count and 1,942 stopwords. The smaller training TSV is ignored when the main file is present. No API keys are needed.
2. Leave `RUN = 'cpu'` for the two linear models. For a separate run select GPU T4 and set `RUN = 'gpu'`. Choose `'both'` for a combined GPU session. Use Save Version → Save & Run All. The code writes only aggregate reports by default. Optional unlabelled external articles are used for inference only.
3. Inspect `news_benchmark/<run>/comparison.csv`, per-label results, cutoff grids, coverage plots and `report.json`. The [checked-in comparison](reports/kaggle_benchmark.csv) records the displayed numbers rounded to five decimal places. On 16 December 2026 the CPU and GPU jobs took 315.9 and 307.7 seconds, respectively. Runtime depends on available compute.

## How the seven original notebooks carry over

| Original files in model/ | Treatment in this experiment |
| --- | --- |
| train_data_preprocessed, test_data_preprocessed | Keep phrase boundaries and normalize duplicate text. Accept the original VnCoreNLP exports. The measured run used raw TSV, Unicode tokens and stopwords, without Java. |
| dataset_analysis | Plot frequency ranks and compare article coverage with assignment coverage at 20, 6,704 and 10,214 tags. |
| sol_with_ml | Fit TF-IDF and separate binary SGD and logistic models for 6,704 tags. Bound work with sampled negatives, 30,000 features and the strongest 128 coefficients per tag. |
| sol_with_cnn_ver1 | Keep the embedding, dropout, convolution, global pooling and sigmoid architecture on the full training partition. |
| sol-with-cnn-ver2 | Use a proportional 75% sample of training articles across six MiniBatchKMeans clusters and 10,214 outputs. Both CNNs use 384 tokens and four epochs here. |
| solution_compare | Replace fixed scores with measured holdout metrics. Select each cutoff on validation only. |

## Results on the same test articles

From 99,850 records, cleaning retained 98,631 unique articles. With seed 42, training had 69,041 rows, validation 14,795 and testing 14,795. The model vocabulary was chosen on the training split. CNN2 fitted 51,780 sampled rows. None of these metrics use external test labels.

| Model | Tags | Gold tag coverage | In-scope micro-F1 | Macro-F1 | Full micro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SGD | 6,704 | 52.67% | 0.40099 | 0.37570 | 0.29662 |
| Logistic regression | 6,704 | 52.67% | 0.41405 | 0.35463 | 0.29791 |
| CNN1 | 6,704 | 52.67% | 0.11574 | 0.01612 | 0.07434 |
| CNN2 | 10,214 | 61.25% | 0.05433 | 0.00474 | 0.04151 |

Full micro-F1 counts all omitted gold tags as false negatives. The first 6,704 labels cover 99.845% of articles at least once but only about half of all tag assignments. Choose a model based on the cost of missing tags and false suggestions. Evaluate on later publication dates before making production claims. Hyperparameters and training budgets differ from the original notebooks.

## Local test suite

Use Python 3.11+ with NumPy, pandas, SciPy, scikit-learn, Matplotlib, IPython, threadpoolctl and nbformat. The CNN paths additionally require TensorFlow and a visible GPU. Run `python -m unittest discover -s tests` from the repository root. The ten tests use small artificial fixtures for regression checks. The measured scores above are from Kaggle.

## Earlier 20-tag pilot

[Open the pilot](notebooks/00_complete_analysis.ipynb) · [Interview guide in Vietnamese](docs/interview_guide_vi.md)

Can article text improve on suggesting the same popular tag to every editor? The standalone notebook measures frequent-tag coverage, compares a fixed suggestion to sparse TF-IDF with one linear classifier per tag, then ranks missed and extra suggestions. The historical group project and contributor credits follow below.

### Run on Kaggle

1. Import `notebooks/00_complete_analysis.ipynb` into a Python notebook. CPU is sufficient for the default run. No internet, Java server, external tokenizer, model download or API key is needed.
2. Attach a labelled UTF-8 training file that you may use. The repository does not include the original training corpus. AUTO scans nested paths under `/kaggle/input` for training files and skips test inputs including `test-cnn-data`. It prefers `articles_training.tsv`, then `train_data_preprocessed*.csv`, then other CSV/TSV filenames containing “train”. For equivalent options it prefers `dddm-dataset-public`, then `dataset`, then `dataset-preprocessed`, then lexical order. Verify the printed path or set `INPUT` explicitly.
3. Use **Run All** or **Save Version → Save & Run All**. Check `outputs/news/data/run.json`, the train-only frequency and co-occurrence tables, `training.png`, the validation sweep, held-out metrics and per-tag errors under the working directory. A missing Kaggle input raises an error. For a deliberate synthetic smoke check alone choose `MODE = "demo"`.
4. Optionally enable a GPU and change `RUN_CNN` to `True` before running for a TensorFlow Conv1D comparison in `outputs/news/data_cnn`. This extension is unverified on GPU. Its shorter text window and vocabulary differ from the original CNN design.

| Training format | Text field | Comma-separated tag field |
| --- | --- | --- |
| Original TSV | `content` | `tags` |
| Preprocessed CSV | `preprocessed_content` | `preprocessed_tags` |

Use one row per article with quoted CSV fields where needed. Multiword tags remain intact. If both pairs exist, the preprocessed fields take priority. No external test labels are required.

### Local verification

For this notebook alone use Python 3.10+ with NumPy, pandas, Matplotlib, scikit-learn 1.2+, IPython and nbformat 5.7+. The historical notebooks have separate dependencies. Place the file under `data/` or `dataset/` and start from the repository or notebook directory. Local AUTO without a matching file runs a clearly marked synthetic demonstration. Set `MODE = "data"` to make a missing file an error.

```bash
python -m unittest discover -s tests -p test_news.py -v
```

The tests run Python cells sequentially on artificial fixtures and validate the notebook format, Unicode normalization, conflicting annotations, data paths and split separation. The pilot ran on Kaggle in 129.6 seconds. Its 20 tags covered 1.9% of held-out assignments, so its micro-F1 is not comparable with the larger experiments.

### How to interpret a run

A seeded 70/15/15 split follows normalized exact deduplication. Training alone determines up to 20 nonconstant tags with at least five examples each. Validation selects a shared cutoff for micro-F1. Held-out scores include articles that have no selected tags. Check assignment coverage and per-tag support before interpreting macro-F1. Neither future news drift nor near-duplicate syndication is controlled by this random split. Historical CNN results used a different protocol, so keep the comparisons separate.

---

## Original project notes


## Giới thiệu

Domain-Driver-Data-Mining-Prj là một dự án phân loại đa nhãn cho các bài báo tiếng Việt sử dụng các phương pháp khai phá dữ liệu hướng lĩnh vực. Dự án này tập trung vào việc phân tích và phân loại nội dung các bài báo tiếng Việt vào các danh mục khác nhau dựa trên nội dung của chúng, sử dụng kết hợp các kỹ thuật xử lý ngôn ngữ tự nhiên (NLP) và học máy.

Dự án được phát triển như một phần của môn học Khai phá dữ liệu hướng lĩnh vực, với mục tiêu xây dựng một hệ thống có khả năng tự động phân loại các bài báo tiếng Việt một cách chính xác, giúp tổ chức và quản lý thông tin hiệu quả hơn.

## Cấu trúc dự án

Dự án được tổ chức thành các thành phần chính sau:

```
Domain-Driver-Data-Mining-Prj/
├── model/                          # Thư mục chứa các notebook phân tích và mô hình
│   ├── dataset_analysis.ipynb      # Phân tích dữ liệu
│   ├── sol-with-cnn-ver2.ipynb     # Giải pháp sử dụng CNN phiên bản 2
│   ├── sol_with_cnn_ver1.ipynb     # Giải pháp sử dụng CNN phiên bản 1
│   ├── sol_with_ml.ipynb           # Giải pháp sử dụng các thuật toán học máy truyền thống
│   ├── solution_compare.ipynb      # So sánh các giải pháp
│   ├── test_data_preprocessed.ipynb # Tiền xử lý dữ liệu kiểm tra
│   └── train_data_preprocessed.ipynb # Tiền xử lý dữ liệu huấn luyện
├── notebook_html_view/             # Phiên bản HTML của các notebook để dễ dàng xem trực tuyến
├── vietnamese-stopwords/           # Thư mục chứa các tệp stopwords tiếng Việt
│   ├── vietnamese-stopwords.txt
│   ├── vietnamese-stopwords-dash.txt
│   └── vietnamese-stopwords-dash-custom.txt
├── requirements.txt                # Các thư viện và phụ thuộc cần thiết
└── README.md                       # Tài liệu hướng dẫn (file này)
```

## Tính năng chính

### 1. Phân tích dữ liệu

Dự án cung cấp các công cụ phân tích chi tiết về bộ dữ liệu bài báo tiếng Việt, bao gồm:
- Phân tích phân bố các nhãn và danh mục
- Thống kê độ dài văn bản
- Phân tích từ khóa và tần suất xuất hiện
- Trực quan hóa dữ liệu để hiểu rõ hơn về đặc điểm của bộ dữ liệu

### 2. Tiền xử lý dữ liệu

Hệ thống tiền xử lý dữ liệu tiếng Việt toàn diện với các bước:
- Chuẩn hóa văn bản (loại bỏ dấu câu, chuyển đổi chữ thường)
- Loại bỏ stopwords sử dụng danh sách tùy chỉnh cho tiếng Việt
- Tokenization và phân đoạn văn bản
- Tạo các đặc trưng cho mô hình học máy

### 3. Mô hình phân loại đa nhãn

Dự án triển khai và so sánh nhiều phương pháp phân loại đa nhãn:
- Mô hình CNN (Convolutional Neural Network) với hai phiên bản khác nhau
- Các thuật toán học máy truyền thống (Random Forest, SVM, Logistic Regression)
- Phân tích và đánh giá hiệu suất của từng phương pháp

### 4. So sánh giải pháp

Công cụ so sánh toàn diện giữa các phương pháp phân loại:
- Đánh giá các chỉ số như độ chính xác, độ thu hồi, F1-score
- So sánh thời gian huấn luyện và dự đoán
- Phân tích ưu nhược điểm của từng phương pháp

### 5. Hỗ trợ tiếng Việt

Dự án được tối ưu hóa đặc biệt cho ngôn ngữ tiếng Việt:
- Sử dụng các danh sách stopwords tiếng Việt tùy chỉnh
- Xử lý các đặc thù của ngôn ngữ tiếng Việt
- Tích hợp với thư viện VnCoreNLP để xử lý ngôn ngữ tự nhiên tiếng Việt

## Cài đặt và sử dụng

### Yêu cầu hệ thống

- Python 3.6+
- Các thư viện được liệt kê trong `requirements.txt`

### Cài đặt

1. Clone repository về máy:
```bash
git clone https://github.com/huynd2174/Domain-Driver-Data-Mining-Prj.git
cd Domain-Driver-Data-Mining-Prj
```

2. Cài đặt các thư viện cần thiết:
```bash
pip install -r requirements.txt
```

3. Tải và cài đặt VnCoreNLP (nếu chưa có):
```bash
# Tải VnCoreNLP từ trang chủ hoặc GitHub
# Đặt đường dẫn đến VnCoreNLP trong các notebook
```

### Sử dụng

1. Phân tích dữ liệu:
   - Mở notebook `model/dataset_analysis.ipynb` để phân tích và hiểu về bộ dữ liệu

2. Tiền xử lý dữ liệu:
   - Sử dụng `model/train_data_preprocessed.ipynb` và `model/test_data_preprocessed.ipynb` để tiền xử lý dữ liệu

3. Huấn luyện và đánh giá mô hình:
   - Mô hình CNN: `model/sol_with_cnn_ver1.ipynb` hoặc `model/sol-with-cnn-ver2.ipynb`
   - Mô hình học máy truyền thống: `model/sol_with_ml.ipynb`

4. So sánh các giải pháp:
   - Sử dụng `model/solution_compare.ipynb` để so sánh hiệu suất của các phương pháp

## Phương pháp và quy trình

### Thu thập dữ liệu

Dự án sử dụng bộ dữ liệu bài báo tiếng Việt đã được thu thập và gán nhãn. Mỗi bài báo có thể thuộc một hoặc nhiều danh mục (phân loại đa nhãn).

### Tiền xử lý dữ liệu

1. **Chuẩn hóa văn bản**:
   - Loại bỏ HTML tags, dấu câu
   - Chuyển đổi về chữ thường
   - Loại bỏ số và ký tự đặc biệt

2. **Xử lý ngôn ngữ**:
   - Loại bỏ stopwords tiếng Việt
   - Tokenization sử dụng VnCoreNLP
   - Tạo các n-grams để nắm bắt ngữ cảnh

3. **Tạo đặc trưng**:
   - Chuyển đổi văn bản thành vector sử dụng TF-IDF hoặc CountVectorizer
   - Tạo embedding cho các mô hình deep learning

### Mô hình phân loại

1. **Mô hình CNN**:
   - Sử dụng các lớp Embedding, Conv1D, MaxPooling1D
   - Tối ưu hóa với Adam optimizer
   - Sử dụng binary cross-entropy loss cho bài toán đa nhãn

2. **Mô hình học máy truyền thống**:
   - Random Forest với tối ưu hóa siêu tham số
   - SVM với kernel khác nhau
   - Logistic Regression với regularization

3. **Đánh giá**:
   - Sử dụng các chỉ số: accuracy, precision, recall, F1-score
   - Phân tích confusion matrix
   - So sánh thời gian huấn luyện và dự đoán

## Kết quả và đánh giá

Dự án đã thực hiện so sánh các phương pháp khác nhau cho bài toán phân loại đa nhãn bài báo tiếng Việt. Kết quả cho thấy:

- Mô hình CNN phiên bản 2 đạt hiệu suất tốt nhất với F1-score cao nhất
- Các mô hình học máy truyền thống có thời gian huấn luyện nhanh hơn nhưng độ chính xác thấp hơn
- Việc sử dụng danh sách stopwords tùy chỉnh giúp cải thiện hiệu suất của các mô hình

Chi tiết về kết quả đánh giá có thể được tìm thấy trong notebook `solution_compare.ipynb`.

## Hướng phát triển tương lai

- Thử nghiệm với các kiến trúc mạng neural phức tạp hơn như LSTM, Transformer
- Tích hợp các kỹ thuật augmentation dữ liệu cho tiếng Việt
- Xây dựng API để triển khai mô hình trong thực tế
- Mở rộng hỗ trợ cho các ngôn ngữ khác trong khu vực

## Tác giả

- **Giảng viên hướng dẫn**: TS. Trần Mai Vũ
- **Nhóm thực hiện**:
  - Phùng Khôi Nguyên
  - Nguyễn Đức Mạnh
  - Nguyễn Đức Huy
  
Sinh viên ngành Hệ thống thông tin, khoa Công nghệ thông tin, trường Đại học Công nghệ, Đại học Quốc gia Hà Nội (UET - VNU)

## Tài liệu tham khảo

1. VnCoreNLP: A Vietnamese Natural Language Processing Toolkit
2. Convolutional Neural Networks for Sentence Classification
3. Multi-Label Text Classification: An Overview
4. Natural Language Processing for Vietnamese: Challenges and Perspectives
