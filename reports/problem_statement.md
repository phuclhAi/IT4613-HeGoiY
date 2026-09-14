# Problem Statement — Hệ gợi ý sản phẩm thương mại điện tử

**Môn học:** IT4613 - Hệ gợi ý
**Loại:** Đồ án môn học (nhóm)

## 1. Bối cảnh & Động lực

Kịch bản thực tế: một doanh nghiệp thương mại điện tử (tương tự Amazon) cần
xây dựng chức năng gợi ý sản phẩm cho người dùng, phải demo cho khách hàng
trước khi bàn giao. Bài toán đặt ra yêu cầu vừa đảm bảo chất lượng gợi ý cho
người dùng/sản phẩm đã có nhiều dữ liệu tương tác, vừa xử lý được các trường
hợp **cold-start** (sản phẩm mới ra mắt, người dùng mới đăng ký) — vốn là hạn
chế lớn của lọc cộng tác thuần túy.

## 2. Phát biểu bài toán

**Input:**
- Lịch sử tương tác ẩn (implicit feedback) giữa user và item: view, add-to-cart, purchase
- Metadata sản phẩm: tên, mô tả, category, giá, ảnh (nếu có)

**Output:**
- Danh sách top-K sản phẩm được xếp hạng (ranked) cho mỗi user, có khả năng
  áp dụng cho cả user/item mới xuất hiện trong hệ thống
- Giải thích ngắn gọn lý do gợi ý (explainability ở mức demo)

**Ràng buộc:**
- Đánh giá phải phản ánh đúng bài toán ranking thực tế (không dùng RMSE trên
  rating dự đoán như cuộc thi Netflix), mà dùng các độ đo ranking: Recall@K,
  NDCG@K, Hit Ratio@K
- Chia tập train/test phải theo **thời gian** (leave-last-N-out), tránh
  data leakage từ tương lai vào quá khứ

## 3. Dataset

**Đã chốt:** Amazon Reviews 2023 (McAuley Lab, HuggingFace) — category
**Video_Games**. Có đủ rating, review text, metadata sản phẩm (mô tả, ảnh,
category, giá).

Đã thử category `All_Beauty` trước nhưng quá thưa (sau k-core filtering
min_interactions=5 chỉ còn 262 user/368 item) nên không phù hợp để train
deep model. `Video_Games` sau tiền xử lý cho: 828,932 tương tác, 95,899
user, 25,708 item (sparsity 99.97%) — kích thước tương đương các benchmark
phổ biến trong literature RecSys.

## 4. Phương pháp tiếp cận

So sánh tăng dần độ phức tạp để làm rõ đóng góp của từng thành phần:

1. **Baseline:** Popularity-based, Matrix Factorization (ALS/BPR)
2. **Deep Collaborative:** Neural Collaborative Filtering (NCF/NeuMF)
3. **Hybrid (đề xuất chính):** Two-Tower Network kết hợp ID-embedding
   (collaborative signal) với content embedding (Sentence-BERT cho text,
   CLIP cho ảnh nếu dùng) ở tower sản phẩm
4. **Ablation study:** loại bỏ content feature để chứng minh hiệu quả xử lý
   cold-start của phần hybrid

## 5. Tiêu chí đánh giá thành công

- Hybrid model vượt trội baseline ở các độ đo Recall@K, NDCG@K, Hit Ratio@K,
  đặc biệt trên tập con user/item cold-start
- Có demo trực quan hoạt động được (không chỉ notebook)
- Báo cáo có phân tích ablation, so sánh với lý thuyết đã học (CF vs
  content-based vs knowledge-based vs session-based; RMSE vs ranking metrics)

## 6. Phạm vi ngoài đề tài (out of scope)

- Không triển khai production/real-time serving đầy đủ
- Không tối ưu sâu về hạ tầng (chỉ chạy offline trên tập dữ liệu tải sẵn)
- Session-based recommendation (BERT4Rec, NAML,...) chỉ đề cập ở phần thảo
  luận/so sánh lý thuyết trong báo cáo, không bắt buộc cài đặt
