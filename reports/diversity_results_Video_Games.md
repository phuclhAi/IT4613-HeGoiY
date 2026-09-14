# Diversity / Catalog Coverage — Video_Games

n_sample_users=1000, k=10, n_items=25,708

| model             |   catalog_coverage@10 |   avg_popularity_percentile |   n_distinct_items_recommended |
|:------------------|----------------------:|----------------------------:|-------------------------------:|
| Popularity        |                0.0005 |                      0.0002 |                             14 |
| ALS (WMF)         |                0.0165 |                      0.0053 |                            423 |
| NeuMF             |                0.0603 |                      0.0205 |                           1551 |
| Hybrid (+content) |                0.06   |                      0.0218 |                           1542 |

`avg_popularity_percentile` = vị trí trung bình (0=phổ biến nhất, 1=ít phổ biến nhất) của các item được gợi ý theo độ phổ biến trong train — càng cao nghĩa là mô hình khai thác long-tail tốt hơn, càng thấp nghĩa là thiên về gợi ý sản phẩm hot (popularity bias).
