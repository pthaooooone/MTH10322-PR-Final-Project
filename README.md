# Nhận dạng khuôn mặt bằng LBP, PCA, LDA và phân cụm

**Đồ án 2 (cuối kỳ) – Môn Nhận dạng**  
Trường Đại học Khoa học Tự nhiên, ĐHQG-HCM  
**Giảng viên:** TS. Trương Phước Hưng

| Vai trò | Thành viên | MSSV |
|---|---|---|
| TV1 | Trần Phương Thảo | 24110242 |
| TV2 | Lê Huy | 24110022 |
| TV3 | Trương Hoàng Phúc | 24280020 |

## 1. Tổng quan

TODO: mô tả pipeline (tiền xử lý, LBP, PCA, LDA, phân lớp k-NN và classifier 2, phân cụm K-Means và GMM) và dataset đã chọn.

## 2. Cấu trúc dự án

```text
MTH10322-PR-Final-Project/
├── data/                          # dữ liệu (chỉ commit data/sample/)
│   ├── sample/                    # dữ liệu mẫu đủ để tái lặp (5 người × 10 ảnh, được commit)
│   └── raw/                       # dataset ORL đầy đủ 400 ảnh (không commit)
├── artifacts/                     # dữ liệu đã tiền xử lý (.npy) và model đã lưu
├── results/                       # chỉ số đánh giá, kết quả khảo sát, cấu hình
├── figures/                       # biểu đồ EDA, Eigenfaces, Fisherfaces, ma trận nhầm lẫn
├── docs/                          # báo cáo PDF và slide
├── notebooks/
│   └── face_experiments.ipynb     # notebook cuối, chạy lại toàn pipeline (TV3 – Phúc chốt)
├── src/
│   ├── __init__.py
│   ├── config.py                  # TV1 (Thảo): hằng số dùng chung (seed, dataset, kích thước, số fold)
│   ├── dataset.py                 # TV1 (Thảo): tải dataset ORL, tạo mẫu, chia tập stratified, lưu .npy
│   ├── preprocessing.py           # TV1 (Thảo): grayscale, resize, căn chỉnh FFT, Histogram Equalization
│   ├── evaluation.py              # TV1 (Thảo): độ đo phân lớp, cross-validation, phân cụm (Silhouette, RI, ARI, Purity)
│   ├── run_eda_tv1.py             # TV1 (Thảo): script chạy pipeline TV1, ablation 2×2 và vẽ biểu đồ EDA
│   ├── pipeline.py                # TV2 (Huy): 4 luồng đặc trưng (LBP, PCA, LDA, LBP+PCA) và PipelineClassifier
│   ├── features/
│   │   ├── __init__.py
│   │   ├── lbp.py                 # TV2 (Huy): LBP cơ bản, Uniform LBP, RI, RIU2, histogram lưới ô
│   │   ├── pca.py                 # TV2 (Huy): PCA (SVD), Eigenfaces
│   │   └── lda.py                 # TV2 (Huy): LDA, Fisherfaces (PCA -> LDA)
│   └── models/
│       ├── __init__.py
│       ├── knn.py                 # TV2 (Huy): k-NN (euclidean, manhattan, cosine, chi2)
│       ├── softmax_regression.py  # TV2 (Huy): Softmax Regression (tái sử dụng đồ án 1)
│       ├── kmeans.py              # TV3 (Phúc): K-Means
│       └── gmm.py                 # TV3 (Phúc): GMM
├── tests/
│   ├── test_data_pipeline.py      # TV1 (Thảo): kiểm thử tải dữ liệu, tiền xử lý, căn chỉnh, chia tập
│   ├── test_evaluation.py         # TV1 (Thảo): kiểm thử CV và đối chiếu độ đo với scikit-learn
│   ├── test_features.py           # TV2 (Huy): kiểm thử LBP, PCA, LDA, 4 luồng đặc trưng
│   ├── test_integration.py        # TV2 (Huy): kiểm thử tích hợp end-to-end TV1 -> TV2
│   └── test_models.py             # TV2 (Huy), TV3 (Phúc): kiểm thử k-NN, Softmax, K-Means, GMM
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

- **GitHub:** https://github.com/pthaooooone/MTH10322-PR-Final-Project
