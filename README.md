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

## Lộ trình

Xem chi tiết tại `reports/problem_statement.md`.
