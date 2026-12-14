| model | test_accuracy | test_macro_precision | test_macro_recall | test_macro_f1 | val_macro_f1 | parameters | weights_mib | cpu_median_ms | gpu_median_ms | F1 95% CI |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 56.44% | 0.5982 | 0.5644 | 0.5693 | 0.5987 | 110758 | 0.4314 | 6.2667 | 0.7182 | 0.543-0.595 |
| Tuned CNN | 71.26% | 0.7219 | 0.7126 | 0.7147 | 0.7299 | 110758 | 0.4316 | 5.7614 | 0.7263 | 0.692-0.737 |
| MobileNetV3-Small (scratch) | 94.37% | 0.9443 | 0.9437 | 0.9436 | 0.9503 | 1524006 | 5.9326 | 6.8247 | 6.8105 | 0.932-0.956 |
| MobileNetV3-Small (pretrained) | 99.26% | 0.9928 | 0.9926 | 0.9926 | 0.9963 | 1524006 | 5.9307 | 7.0607 | 6.7454 | 0.988-0.997 |