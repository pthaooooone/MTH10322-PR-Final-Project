# Nhận dạng khuôn mặt bằng LBP, PCA, LDA và phân cụm

**Đồ án 2 (cuối kỳ) – Môn Nhận dạng**  
Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM  
**Giảng viên:** TS. Trương Phước Hưng

| Thành viên | MSSV | Họ Tên |
|---|---|
| TV1 | 24110242 | Trần Phương Thảo |
| TV2 | 24110022 | Lê Huy |
| TV3 | 24280020 | Trương Hoàng Phúc |

## 1. Tổng quan

TODO: mô tả pipeline (tiền xử lý, LBP, PCA, LDA, phân lớp k-NN và classifier 2, phân cụm K-Means và GMM) và dataset đã chọn.

## 2. Cấu trúc dự án

```text
MTH10322-PR-Final-Project/
├── data/                          # dữ liệu (xem README từng thư mục con)
│   ├── sample/                    # dữ liệu mẫu đủ để tái lặp (được commit)
│   └── raw/                       # dataset đầy đủ (không commit)
├── artifacts/                     # đặc trưng và model đã lưu
├── results/                       # chỉ số đánh giá, kết quả khảo sát, cấu hình
├── figures/                       # biểu đồ, Eigenfaces, Fisherfaces, ma trận nhầm lẫn
├── docs/                          # báo cáo PDF và slide
├── notebooks/
│   └── face_experiments.ipynb     # notebook cuối, chạy lại toàn pipeline (TV3 chốt)
├── src/
│   ├── __init__.py
│   ├── config.py                  # hằng số dùng chung (seed, dataset, số fold)
│   ├── dataset.py                 # TV1: tải dataset, chia tập
│   ├── preprocessing.py           # TV1: grayscale, cân bằng sáng, resize, căn chỉnh
│   ├── evaluation.py              # TV1: độ đo phân lớp và phân cụm
│   ├── features/
│   │   ├── __init__.py
│   │   ├── lbp.py                 # TV2: LBP cơ bản, Uniform LBP, histogram lưới ô
│   │   ├── pca.py                 # TV2: PCA, Eigenfaces
│   │   └── lda.py                 # TV2: LDA, Fisherfaces
│   └── models/
│       ├── __init__.py
│       ├── knn.py                 # TV2: k-NN
│       ├── softmax_regression.py  # TV2: classifier 2 (tái sử dụng đồ án 1)
│       ├── kmeans.py              # TV3: K-Means
│       └── gmm.py                 # TV3: GMM
├── tests/
│   ├── test_evaluation.py         # TV1
│   ├── test_features.py           # TV2
│   └── test_models.py             # TV2, TV3
├── .gitignore
├── requirements.txt
└── README.md
```

## 3. Kết quả đã chạy sẵn

TODO: bảng các file kết quả chính sau khi chạy notebook.

## 4. Chạy notebook

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Linux/macOS:  source .venv/bin/activate

pip install -r requirements.txt
jupyter lab notebooks/face_experiments.ipynb
```

## 5. Kiểm thử và tái lập

```bash
python -m pytest tests/ -v
```

## 6. Tài nguyên

- **GitHub:** TODO
