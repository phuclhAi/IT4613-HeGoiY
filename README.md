# Hệ gợi ý sản phẩm thương mại điện tử (Hybrid Deep Learning)

Đồ án môn Hệ gợi ý (IT4613) — Xây dựng hệ thống gợi ý sản phẩm dạng hybrid
(collaborative + content-based) sử dụng deep learning, có khả năng xử lý
cold-start cho sản phẩm/người dùng mới.

## Cấu trúc thư mục

```
btl/
├── data/
│   ├── raw/            # Dữ liệu gốc tải về (không commit lên git)
│   └── processed/      # Dữ liệu đã tiền xử lý
├── notebooks/          # Notebook EDA, thử nghiệm
├── src/
│   ├── data/            # Script tải, làm sạch, split dữ liệu
│   ├── models/          # Định nghĩa các model: MF, NCF, Two-Tower/Hybrid
│   ├── evaluation/      # Metrics: Recall@K, NDCG@K, Hit Ratio@K
│   └── utils/           # Hàm dùng chung
├── reports/             # Problem statement, báo cáo, hình vẽ kết quả
├── demo/                # App demo (Streamlit/Gradio)
├── requirements.txt
└── README.md
```

## Setup môi trường

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## Pipeline dữ liệu (Giai đoạn 1)

Category đã chọn: **Video_Games** (đã thử `All_Beauty` trước nhưng quá thưa —
sau k-core chỉ còn 262 user/368 item, không đủ để train deep model).

```bash
# 1. Tải dữ liệu thô (mặc định category Video_Games, có thể đổi --category)
python src/data/download_data.py --category Video_Games

# 2. Tiền xử lý: k-core filtering + map user/item -> chỉ số nguyên
python src/data/preprocess.py --category Video_Games --min_interactions 5

# 3. Chia train/val/test theo thời gian (leave-last-N-out)
python src/data/split.py --category Video_Games

# 4. Sinh negative samples cho đánh giá (leave-one-out, 99 negatives/positive)
python src/data/negative_sampling.py --category Video_Games --num_negatives 99
```

Sau đó mở `notebooks/01_eda.ipynb` để khám phá dữ liệu (phân bố rating,
sparsity, tỉ lệ cold-start user/item, độ đầy đủ metadata).

**Kết quả thực tế sau pipeline (đã chạy thử):**
- Dữ liệu thô: 4,570,962 reviews, 2,766,656 user, 137,249 item
- Sau k-core (min_interactions=5): 828,932 tương tác, 95,899 user, 25,708 item
  (sparsity 99.97%)
- Train/Val/Test (leave-last-2-out theo thời gian): 637,134 / 95,899 / 95,899

Category khác có thể thử nếu cần: `Musical_Instruments`, `Software`
(lưu ý: `All_Beauty` trong bộ 2023 là category demo rất nhỏ/thưa, tránh dùng).

## Baseline models (Giai đoạn 2)

```bash
# Chạy từ thư mục btl/, dùng -m để import package src.* đúng cách
python -m src.train_baselines --category Video_Games
```

So sánh 3 baseline: Popularity, ALS (Weighted Matrix Factorization), BPR
(Bayesian Personalized Ranking) — đánh giá bằng Hit Ratio@K / NDCG@K trên
giao thức leave-one-out (1 positive + 99 negatives/user).

**Kết quả trên tập test** (xem đầy đủ tại `reports/baseline_results_Video_Games.md`):

|            |   HR@5 |   NDCG@5 |   HR@10 |   NDCG@10 |   HR@20 |   NDCG@20 |
|:-----------|-------:|---------:|--------:|----------:|--------:|----------:|
| Popularity | 0.3615 |   0.2552 |  0.4970 |    0.2989 |  0.6407 |    0.3352 |
| ALS (WMF)  | 0.3775 |   0.2821 |  0.4766 |    0.3142 |  0.5873 |    0.3421 |
| BPR        | 0.3263 |   0.2368 |  0.4287 |    0.2699 |  0.5433 |    0.2988 |

Lưu ý: Popularity cạnh tranh bất ngờ tốt ở HR@20 — hiện tượng "popularity
bias" quen thuộc trong giao thức sampled-negative evaluation (negative ngẫu
nhiên hiếm khi trùng sản phẩm hot). Đây là điểm phân tích tốt cho báo cáo khi
so sánh WMF vs BPR về mặt lý thuyết lẫn thực nghiệm. BPR có thể cần tune thêm
learning_rate/regularization/iterations ở bước sau.

## Deep Collaborative model — NeuMF (Giai đoạn 3)

```bash
python -m src.train_ncf --category Video_Games --epochs 15
```

NeuMF (Neural Matrix Factorization, He et al. 2017) kết hợp nhánh GMF
(Generalized Matrix Factorization) và nhánh MLP, huấn luyện bằng negative
sampling (4 negative/positive, resample mỗi epoch) với BCE loss. Chọn model
tốt nhất theo NDCG@10 trên tập validation (early stopping, patience=3).

**Kết quả thực tế:** best epoch 3/6 (early stopped), val NDCG@10=0.4120.

## So sánh tổng hợp trên tập test (Giai đoạn 2 + 3)

|            |   HR@5 |   NDCG@5 |   HR@10 |   NDCG@10 |   HR@20 |   NDCG@20 |
|:-----------|-------:|---------:|--------:|----------:|--------:|----------:|
| Popularity | 0.3615 |   0.2552 |  0.4970 |    0.2989 |  0.6407 |    0.3352 |
| ALS (WMF)  | 0.3775 |   0.2821 |  0.4766 |    0.3142 |  0.5873 |    0.3421 |
| BPR        | 0.3263 |   0.2368 |  0.4287 |    0.2699 |  0.5433 |    0.2988 |
| **NeuMF**  | **0.4120** | **0.3049** | **0.5300** | **0.3430** | **0.6549** | **0.3746** |

NeuMF vượt cả 3 baseline ở mọi độ đo — đúng như kỳ vọng lý thuyết (deep model
học được tương tác phi tuyến giữa user/item mà MF tuyến tính không nắm bắt
được), đồng thời khắc phục tốt hơn vấn đề popularity bias so với baseline
Popularity thuần túy (NDCG cao hơn rõ rệt dù HR@20 gần tương đương). Đây là
mốc so sánh (baseline mạnh nhất hiện có) để đánh giá mô hình Hybrid ở Giai
đoạn 4 có thực sự cải thiện thêm nhờ content feature hay không.

## Hybrid model — NeuMF + Content embedding (Giai đoạn 4, trọng tâm đồ án)

```bash
# 1. Trích xuất content embedding sản phẩm (Sentence-BERT, all-MiniLM-L6-v2)
python -m src.data.extract_content_embeddings --category Video_Games

# 2. Huấn luyện Hybrid NeuMF + đánh giá (so sánh với NeuMF, ablation, cold-start)
python -m src.train_hybrid --category Video_Games --epochs 15
```

`HybridNeuMF` ([src/models/hybrid_ncf.py](src/models/hybrid_ncf.py)) giữ nguyên
nhánh GMF thuần ID-embedding, bổ sung content embedding (title + features +
description, encode bằng Sentence-BERT) vào nhánh MLP qua 1 lớp projection có
thể học được. Nhờ vậy nhánh MLP vẫn có tín hiệu hợp lý ngay cả khi ID-embedding
của item gần như chưa được huấn luyện (item mới / cold-start).

**Kết quả trên toàn bộ tập test:**

|                          |   HR@5 | NDCG@5 |  HR@10 | NDCG@10 |  HR@20 | NDCG@20 |
|:-------------------------|-------:|-------:|-------:|--------:|-------:|--------:|
| **Hybrid (+content)**    | **0.4243** | **0.3109** | **0.5471** | **0.3506** | **0.6765** | **0.3833** |
| Hybrid (content masked)  | 0.3896 | 0.2824 | 0.5116 | 0.3218 | 0.6415 | 0.3546 |
| NeuMF (Giai đoạn 3)      | 0.4120 | 0.3049 | 0.5300 | 0.3430 | 0.6549 | 0.3746 |

Hybrid (+content) vượt NeuMF ở mọi độ đo. Biến thể ablation "content masked"
(cùng model, mask content=0 lúc inference) tệ hơn cả NeuMF gốc — cho thấy mô
hình thực sự học cách dựa vào tín hiệu content trong quá trình huấn luyện,
không phải chỉ là do tăng thêm capacity của mạng.

**Cold-start case study** (86 item hoàn toàn chưa có lượt tương tác nào
trong train, 348 lượt test tương ứng — cold-start *thật*, không giả lập):

|                          |   HR@5 | NDCG@5 |  HR@10 | NDCG@10 |  HR@20 | NDCG@20 |
|:-------------------------|-------:|-------:|-------:|--------:|-------:|--------:|
| **Hybrid (+content)**    | **0.0029** | **0.0011** | **0.0172** | **0.0055** | **0.0517** | **0.0143** |
| Hybrid (content masked)  | 0.0000 | 0.0000 | 0.0086 | 0.0028 | 0.0259 | 0.0072 |
| NeuMF (Giai đoạn 3)      | 0.0000 | 0.0000 | **0.0000** | 0.0000 | 0.0144 | 0.0036 |

Đây là điểm nhấn quan trọng nhất của đồ án: NeuMF thuần collaborative **hoàn
toàn thất bại** trên item cold-start (HR@10 = 0 — dễ hiểu vì ID-embedding của
item chưa từng xuất hiện trong train chỉ là khởi tạo ngẫu nhiên, chưa được
học). Hybrid nhờ content embedding vẫn xếp hạng được ở mức khiêm tốn nhưng
khác 0 rõ rệt (HR@20 tăng từ 1.44% lên 5.17%, gấp ~3.6 lần so với NeuMF).
Con số tuyệt đối còn thấp (đúng bản chất bài toán cold-start vốn rất khó),
nhưng mức cải thiện tương đối là bằng chứng thực nghiệm rõ ràng cho luận điểm
"content-based giúp giải quyết cold-start mà thuần collaborative không làm
được" — đúng trọng tâm đề tài đã đặt ra ở `problem_statement.md`.

## Diversity / Catalog Coverage (Giai đoạn 5)

```bash
python -m src.evaluate_diversity --category Video_Games --n_sample_users 1000
```

Đo mức độ mô hình có rơi vào "popularity bias" / filter bubble hay không:
với top-10 gợi ý (loại trừ item user đã tương tác) trên 1000 user mẫu, tính
catalog coverage@10 (tỉ lệ item khác nhau từng được gợi ý / tổng catalog) và
popularity percentile trung bình của item được gợi ý (0 = phổ biến nhất).

|                    | catalog_coverage@10 | avg_popularity_percentile | số item khác nhau đã gợi ý |
|:-------------------|---------------------:|---------------------------:|---------------------------:|
| Popularity         | 0.0005 | 0.0002 | 14 |
| ALS (WMF)          | 0.0165 | 0.0053 | 423 |
| NeuMF              | 0.0603 | 0.0205 | 1,551 |
| Hybrid (+content)  | 0.0600 | 0.0218 | 1,542 |

Kết quả nối tiếp đúng phát hiện "popularity bias" ở Giai đoạn 2: Popularity
gần như chỉ lặp lại 14 sản phẩm hot cho toàn bộ 1000 user (coverage ~0.05%!),
ALS khá hơn nhưng vẫn thiên lệch mạnh. NeuMF và Hybrid đều mở rộng coverage
gấp hơn 100 lần so với Popularity — đây là điểm khác biệt có ý nghĩa.

Lưu ý: giữa NeuMF và Hybrid, chênh lệch coverage (1,551 so với 1,542 item,
~0.6%) nằm trong khoảng nhiễu thống kê với mẫu 1000 user, **không phải** một
xu hướng đáng tin cậy — không nên kết luận model nào "vượt trội" hơn ở khía
cạnh này. Hybrid chỉ nhỉnh hơn ở popularity percentile trung bình (0.0218 so
với 0.0205), tức trung bình đào hơi sâu hơn vào long-tail cho mỗi user, dù
tổng số item khác nhau chạm tới gần như ngang nhau — hai đại lượng đo độ
rộng (coverage) và độ sâu (percentile) khác nhau nên không mâu thuẫn. Điểm
mạnh thực sự của Hybrid so với NeuMF nằm ở khả năng xử lý cold-start (Giai
đoạn 4), không phải ở diversity tổng thể — nên trình bày trong báo cáo là
"NeuMF và Hybrid diversity tương đương nhau, cả hai đều vượt trội so với
Popularity/ALS", tránh phóng đại khác biệt nhỏ giữa 2 model.

## Demo trực quan (Giai đoạn 6)

```bash
streamlit run demo/app.py
```

App gồm 2 tab ([demo/app.py](demo/app.py)):
1. **Gợi ý cá nhân hóa** — chọn 1 user (hoặc bấm "chọn ngẫu nhiên"), xem lịch
   sử mua gần nhất và top-K gợi ý từ Hybrid NeuMF, mỗi gợi ý kèm giải thích
   ngắn ("Tương tự sản phẩm bạn từng mua: ...") dựa trên độ tương đồng cosine
   giữa content embedding.
2. **Demo Cold-start** — chọn 1 trong 86 sản phẩm hoàn toàn chưa có tương tác
   nào trong train, so sánh trực tiếp vị trí xếp hạng giữa NeuMF và Hybrid
   trên cùng 1 tập ứng viên (1 positive + 99 negative) — minh họa trực quan
   đúng kịch bản "demo hệ gợi ý cho khách hàng trước khi bàn giao sản phẩm".

## Đóng gói Docker

```bash
docker compose up --build
# hoặc:
docker build -t recsys-demo .
docker run -p 8501:8501 recsys-demo
```

Mở `http://localhost:8501`. Image chỉ đóng gói đúng thứ cần cho demo (code,
data đã xử lý, content embedding, checkpoint model, torch bản CPU-only) —
không kèm dữ liệu review thô (1.2GB) hay các thư viện chỉ dùng lúc training
(datasets, sentence-transformers). Đã build và chạy thử thành công (image
~2.7GB, container pass health check tại `/_stcore/health`).

Nếu muốn thêm category khác vào image, sửa các dòng `COPY` trong `Dockerfile`
tương ứng với category đó (hiện đang hardcode `Video_Games`).

## Lộ trình

Xem chi tiết tại `reports/problem_statement.md`.
