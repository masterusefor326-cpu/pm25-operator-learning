# PM2.5 Notebooks — Code Review Notes

我把 `pm25_forecast.ipynb`（Python/PyTorch）與 `fpca_imputation.ipynb`（R/fdapace）都逐段看過。

## 結論：沒有致命錯誤
兩份 notebook 結構清楚、流程正確,**沒有會讓程式當掉的 bug**（不像 UEGLM 那份）。時區處理、訓練/測試切分、缺值遮罩（`~np.isnan` 後計分）、FEDONet 的維度（`einsum "bh,bph->bp"`）都對得起來。

因此我**沒有去改動這兩份已完成的期末報告 notebook** —— 它們能跑,而任何改動都需要 99MB 資料 + 長時間 GPU 訓練才能驗證沒弄壞。下面是「可選的優化 / 加固」建議,附可直接貼上的程式碼,你要不要採用都可以。

## 可選優化（非 bug，皆為加分項）

### 1. 加上亂數種子（可重現性）— 最建議
目前沒有設 seed,每次跑結果會略有不同。在環境設定 cell（`DEVICE = ...` 之後）加：
```python
SEED = 42
import random; random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
```

### 2. 縮小 `warnings.filterwarnings('ignore')`
全域 `ignore` 會連真正該看的警告也吞掉。建議只忽略特定類別：
```python
warnings.filterwarnings('ignore', category=FutureWarning)
```

### 3. 移除未使用變數
`run_complete_experiment` 裡 `X_test_raw, Y_test_raw = sliding_window(...)` 的 `X_test_raw` 沒用到，可改：
```python
_, Y_test_raw = sliding_window(test_series_raw, 24, horizon)
```

### 4. 把寫死的數字參數化
`sliding_window(train_series, 24, horizon)` 的 lookback `24` 與 `FEDONet(branch_input_dim=24)` 是綁在一起的隱含假設。建議抽成常數 `LOOKBACK = 24` 統一引用，日後調參較不易出錯。

### 5. 最後一個繪圖 cell 是「手動貼數字」版
`pm25_forecast.ipynb` 最後一個 cell（`thesis_results.png`）用的是手打的 log 數字（MAE 4.4063 等）。展示沒問題，但若資料重跑、數字會對不上。建議改成從 `final_summary.csv` 讀取自動繪製，避免手動維護。

### 6. （R）`fpca_imputation.ipynb` 的日矩陣假設
`matrix(..., byrow=TRUE)` 假設序列從每天 0 時整點、且逐時連續。若資料起點不在午夜或有整段跳時，日對齊會偏移。目前有 `arrange(PublishTime)` 與 fallback 線性插值兜底，實務上多半 OK，但值得在 README 註明此假設。

## 一句話總評
> 程式品質已相當好；上面 6 點都是「錦上添花」的工程加固，不是修 bug。面試被問到時，能講出「我知道它們是隱含假設 / 可再優化的點」本身就是加分。
