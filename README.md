# PM2.5 Spatio-Temporal Forecasting with Operator Learning

以 **Neural Operator（DeepONet / FEDONet）** 對台灣多測站 PM2.5 做未來 24 小時 / 72 小時預測,並以 **函數型主成分分析（FPCA）** 處理感測器缺失資料。

> Graduate course project (individual) · 2025
> Author: Ya-Ju Hsieh (謝雅竹), M.S. Statistics, National Chung Hsing University

---

## 這個專案在做什麼（詳細但精簡）

空氣品質感測器常有**缺值**（斷線、故障），而 PM2.5 有很強的**日週期時空結構**。本專案把「一天 24 小時的濃度曲線」視為一條函數,用兩階段流程做預測:

**Stage 1 — FPCA 補值（R / `fpcaimputation.ipynb`）**
把每個測站、每天的 24 小時序列當成稀疏觀測的函數樣本,用 `fdapace` 做 FPCA（保留 99% 變異量 FVE=0.99）,以條件期望（CE）投影重建平滑曲線並補回缺值;失敗時退回線性插值。輸出乾淨、無缺值的訓練資料。

**Stage 2 — Operator Learning 預測（Python / PyTorch, `pm25_forecast.ipynb`）**
以 **DeepONet** 家族學習「過去 24 小時 → 未來 h 小時」的算子映射:
- **Branch net** 吃過去 24 小時的輸入函數;
- **Trunk net** 吃預測時間座標;
- **FEDONet**（本專案主打）在 trunk 前加 **Fourier feature embedding**,更能捕捉高頻的日內變化。
以滑動視窗建樣本、跨 72 個測站共同訓練,並比較 FEDONet 與 baseline DeepONet。

**穩健性設計（亮點）**:模型用 FPCA 平滑值訓練/預測,但評估時**同時對「原始含缺值的真實觀測」計分（自動略過 NaN）**,證明即使真實輸入有缺口,模型仍能輸出完整且準確的預測曲線 —— 模擬「感測器故障」情境。

---

## 主要結果（依實驗 log）
| 預測長度 | MAE | R² |
|---|---|---|
| 1 Day (24h) | ~4.41 | ~0.50 |
| 3 Days (72h) | ~5.64 | ~0.24 |

- 表現最佳測站(MAE):Nanpu、Hualien、Taitung、Hengchun、Yilan（≈2.0–2.7）。
- FEDONet 的訓練收斂 loss 略低於 baseline DeepONet。
- 4 組實驗:FEDONet 24h / 72h、DeepONet(baseline) 24h / 72h。

## 檔案結構
```
pm25-operator-learning/
├── README.md
├── NOTES.md                        # 程式碼審查與優化建議（無致命 bug）
├── .gitignore                      # 已排除大型 CSV / 模型檔
└── notebooks/
    ├── fpca_imputation.ipynb       # Stage 1：R / fdapace FPCA 補值
    └── pm25_forecast.ipynb         # Stage 2：PyTorch DeepONet / FEDONet 預測
```
> 大型資料檔（`*.csv` 約 25MB / 99MB）與模型權重（`*.pth`）**不隨 repo 上傳**（見 `.gitignore`）;請自備或另以雲端連結提供。

## 執行
```bash
# Stage 1 (R): 開 fpca_imputation.ipynb，需要 fdapace, zoo, tidyverse
# Stage 2 (Python):
pip install torch numpy pandas scikit-learn matplotlib tqdm
# 開 pm25_forecast.ipynb，確認資料檔路徑後由上而下執行
```

## 技術
Python · PyTorch (CUDA) · scikit-learn · R (`fdapace`)
關鍵字：Neural Operator, DeepONet, Fourier features (FEDONet), Functional PCA, spatio-temporal forecasting, missing data

## 說明
本實作以 AI 工具輔助開發（Claude Code）完成;方法選擇、實驗設計與結果詮釋為作者本人之課程研究內容。
