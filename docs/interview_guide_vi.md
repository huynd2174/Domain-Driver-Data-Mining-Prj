# Phân loại đa nhãn ở quy mô gốc

Bản chính nằm ở `01_original_framework.ipynb`. Bảng `reports/kaggle_benchmark.csv` tổng hợp hai lần chạy Kaggle. Các câu hỏi bên dưới phần thử nghiệm 20 nhãn chỉ áp dụng cho bản thử nghiệm đó.

**Vì sao cần hai cách đo F1?** Khi mỗi bài có nhiều nhãn, chỉ cần một nhãn khớp từ điển là bài đã được tính vào độ bao phủ theo bài. Bộ 6.704 nhãn bao phủ 99,845% bài nhưng chỉ khoảng 52,67% lượt gán nhãn. Micro-F1 toàn bộ tính các nhãn thật ngoài từ điển là dự đoán bỏ sót.

**Mô hình nào tốt hơn?** Logistic Regression có micro-F1 toàn bộ cao nhất trong bốn lần đo, đạt 0,29791. SGD đạt 0,29662 và có macro-F1 cao hơn. Chênh lệch nhỏ cần được kiểm tra ở nhiều lần chia dữ liệu.

**Vì sao CNN có điểm thấp?** Mỗi mô hình chạy bốn epoch với 384 token đầu. CNN2 còn đổi số nhãn và số bài huấn luyện. Muốn xác định nguyên nhân cần giữ cố định các yếu tố còn lại rồi thay từng yếu tố.

**Điểm nào khác bản gốc?** Phiên này dùng văn bản gốc, chuẩn hóa Unicode và danh sách từ dừng. VnCoreNLP chỉ được dùng gián tiếp nếu nạp lại tệp đã tách từ. Hai mô hình tuyến tính lấy mẫu âm theo từng nhãn và giới hạn 128 hệ số để giảm chi phí tính toán.

**Có dùng dữ liệu test để chọn ngưỡng không?** Ngưỡng được chọn bằng micro-F1 trên 14.795 bài validation. Tập kiểm tra nội bộ riêng có 14.795 bài. Tệp kiểm thử CNN bên ngoài chưa được sử dụng.

## Bản thử nghiệm 20 nhãn

# Gợi ý nhãn cho tin tức tiếng Việt

## Giới thiệu trong một phút

“Em muốn biết liệu nội dung bài báo có giúp biên tập viên chọn nhãn tốt hơn cách luôn đề xuất nhãn phổ biến nhất hay không. Em chuẩn hóa văn bản, loại bài trùng và kiểm tra các bài có nhãn mâu thuẫn. Em dùng tập huấn luyện để chọn nhóm nhãn phổ biến và xây dựng đặc trưng TF-IDF. Mỗi nhãn có một bộ phân loại riêng. Tập validation giúp chọn ngưỡng gợi ý. Cuối cùng, em kiểm tra số nhãn bị bỏ sót và gợi ý thừa trên tập test. Em luôn trình bày thêm độ bao phủ vì mô hình chỉ học một phần bộ nhãn.”

Chỉ nói về những bước bạn đã thực sự làm và hiểu. Phân biệt đóng góp của bạn với phần nhóm thực hiện trước đây. Khi chưa chạy trên dữ liệu thật, hãy giải thích thiết kế và phạm vi kiểm thử.

## Đọc kết quả theo thứ tự nào?

1. Mở `run.json`, kiểm tra nguồn, chế độ chạy, số dòng hợp lệ và tỷ lệ nhãn nằm trong phạm vi dự đoán. Chế độ demo chỉ kiểm thử mã.
2. Đọc `train_frequency.csv` và `train_cooccurrence.csv`. Một cặp nhãn xuất hiện chung nhiều lần có thể đơn giản vì cả hai đều phổ biến.
3. Đọc `validation.csv` để giải thích cách chọn ngưỡng. Không chọn lại ngưỡng sau khi xem kết quả test.
4. So sánh hai dòng trong `test_metrics.csv`. Kiểm tra F1 cùng số gợi ý trung bình mỗi bài. Gợi ý nhiều hơn có thể tăng gánh nặng duyệt.
5. Xem `per_tag.csv`. Ưu tiên đọc các trường hợp bỏ sót nhiều hoặc gợi ý thừa nhiều. Cần kiểm tra lại tiêu chuẩn gán nhãn trước khi quy lỗi cho mô hình.

## Câu hỏi thường gặp

**Vì sao đây là bài toán đa nhãn?** Một bài có thể đồng thời được gắn “bóng đá” và “Hà Nội”. Tách nhãn theo dấu phẩy giữ nguyên các cụm nhiều từ.

**TF-IDF có vai trò gì?** Từ xuất hiện nhiều trong bài nhưng hiếm trên toàn tập thường mang nhiều thông tin hơn. Từ điển và tần suất tài liệu chỉ được học từ tập huấn luyện.

**Tại sao vẫn giữ bài không có nhãn được chọn?** Những bài này giúp kiểm tra xem mô hình có đề xuất nhãn thừa khi cần im lặng hay không. Nếu loại chúng đi, kết quả có thể quá lạc quan.

**Tại sao giới hạn 20 nhãn?** Đây là giới hạn chi phí và phạm vi thử nghiệm. Cần báo cáo tỷ lệ nhãn gốc được bao phủ. Nếu bao phủ thấp, hãy mở rộng tập nhãn trong thí nghiệm tiếp theo.

**Micro-F1 và macro-F1 khác nhau thế nào?** Micro gộp số dự đoán đúng, sai và bỏ sót của mọi nhãn. Macro cho mỗi nhãn trọng số ngang nhau. Chênh lệch lớn là lý do để xem số mẫu từng nhãn.

**Vì sao tránh dùng accuracy đơn lẻ?** Một bài đúng ba trên bốn nhãn vẫn có thể bị tính sai hoàn toàn khi đo khớp chính xác. Ngược lại, tỷ lệ đúng từng ô có thể cao chỉ vì nhiều nhãn âm.

**Hạn chế lớn nhất là gì?** Bài đăng lại có thể khác vài từ nên lọt qua bước loại trùng. Cách chia ngẫu nhiên cũng chưa đánh giá tin mới theo thời gian. Nếu có ngày đăng, nên kiểm tra trên giai đoạn sau và nhóm các bài cùng sự kiện.

**CNN có tốt hơn không?** Phải chạy cùng cách chia dữ liệu và cùng bộ nhãn mới có cơ sở so sánh. Mô hình tùy chọn chỉ đọc 256 đơn vị đầu, có thể bỏ lỡ bối cảnh phía sau. Không dùng số liệu từ notebook nhóm cũ để kết luận.
