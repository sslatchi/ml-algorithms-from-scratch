# Results

30% held-out test split, features standardized.

| Dataset | Model | Accuracy (ours) | Accuracy (scikit-learn) | Fit time (ours) |
|---|---|--:|--:|--:|
| Breast cancer | k-NN (k=5) | 0.971 | 0.971 | 0 ms |
| Breast cancer | Decision tree (depth 8) | 0.959 | 0.953 | 43 ms |
| Breast cancer | Logistic regression | 0.977 | 0.977 | 145 ms |
| Breast cancer | Linear SVM | 0.982 | 0.965 | 78 ms |
| Wine | k-NN (k=5) | 0.962 | 0.962 | 0 ms |
| Wine | Decision tree (depth 8) | 0.925 | 0.943 | 3 ms |
| Wine | Logistic regression | 1.000 | 1.000 | 42 ms |
| Wine | Linear SVM | 1.000 | 0.981 | 16 ms |
| Digits | k-NN (k=5) | 0.970 | 0.970 | 0 ms |
| Digits | Decision tree (depth 8) | 0.827 | 0.822 | 205 ms |
| Digits | Logistic regression | 0.961 | 0.965 | 710 ms |
| Digits | Linear SVM | 0.950 | 0.948 | 3558 ms |
