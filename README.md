# Anomaly Detection CLI

基於 [anomalib](https://github.com/open-edge-platform/anomalib) 的瑕疵檢測 CLI 工具，
提供**資料切分 (split)**、**訓練 (train)**、**驗證 (validate)** 與**驗證圖表 (visualize)** 四個指令。

目前支援的演算法：

| 名稱 (`--model`) | anomalib 類別 | 類型 | 預設 epochs |
| --- | --- | --- | --- |
| `patchcore` | `Patchcore` | Memory bank（WideResNet 特徵） | 1 |
| `anomaly_dino` | `AnomalyDINO` | Few-shot（DINOv2 特徵比對） | 1 |
| `dinomaly` | `Dinomaly` | 重建式（DINOv2，多類別 SOTA） | 50 |

> `patchcore` / `anomaly_dino` 屬於記憶庫 / 特徵比對模型，只需一個 epoch 即可建立特徵庫；
> `dinomaly` 需要實際訓練，**強烈建議使用 GPU**。

---

## 安裝

本專案使用 [uv](https://github.com/astral-sh/uv)：

```bash
uv sync                       # 安裝所有相依套件（含 anomalib / torch）
```

或使用 pip：

```bash
pip install -e .
```

### 跨平台 torch / torchvision

`pyproject.toml` 已透過 uv 的 `[tool.uv.sources]` + `[[tool.uv.index]]` 設定好依作業系統自動安裝對應的 torch：

| 作業系統 | torch / torchvision 來源 | 說明 |
| --- | --- | --- |
| macOS (`darwin`) | `download.pytorch.org/whl/cpu` | CPU/MPS 版（macOS 無 CUDA build，此 wheel 內含 MPS） |
| Linux (`linux`) | `download.pytorch.org/whl/cu128` | **CUDA 12.8** 版 |
| Windows (`win32`) | `download.pytorch.org/whl/cu128` | **CUDA 12.8** 版 |

因此在三種系統上都只要 `uv sync` 即可，uv 會依平台抓正確的 wheel。

> **更換 CUDA 版本**：若你的 NVIDIA driver 較舊（或想用更新版），把 `pyproject.toml` 內
> `pytorch-cu128` 的 index URL 與 `[tool.uv.sources]` 中的 `index = "pytorch-cu128"`
> 一起改成 `pytorch-cu126`（CUDA 12.6）或 `pytorch-cu130`（CUDA 13.0），再執行 `uv lock`。

安裝後可用以下任一方式呼叫：

```bash
anomaly-detect --help         # 已安裝的 console script
uv run anomaly-detect --help  # 透過 uv
python -m anomaly_cli --help  # 模組形式
uv run main.py --help         # 直接執行入口檔
```

---

## AOI 資料切分（split）

預設從單一料號的 OK 目錄遞迴讀取 PNG、JPG、JPEG、BMP、TIF、TIFF，保留原本的子目錄和檔名。
依副檔名選檔，請先確認良品標籤及圖片品質。每個檔案視為一張，內容相同的不同檔案不會自動去重。

### 單一元件和多個元件

單一元件直接指定良品資料夾，例如 `--source raw_data/R0603/OK`。
多個元件請加上 `--multi-component`，將來源第一層的每個非隱藏子資料夾視為獨立料號。
每個料號可直接放良品，也可分成 OK 和選用的 NG。

```text
raw_data/
├── R0603/
│   ├── 001.png
│   └── 002.png
└── C0402/
    ├── OK/
    └── NG/
```

```bash
uv run anomaly-detect split --multi-component --strategy random \
  --source raw_data --output datasets/run01 \
  --train-count 60% --cal-count 20% --val-count 10% --test-count 10% \
  --seed 42 --dry-run
```

移除 `--dry-run` 後，程式在 `datasets/run01/R0603/` 和 `datasets/run01/C0402/` 各自建立資料集和清單。
`datasets/run01/split_summary.json` 彙整所有料號。百分比以每個料號的 OK 張數計算，固定張數也逐料號套用。
任一料號無法分配時，整批停止，不寫入部分結果。輸出請指定尚未建立的新目錄。

- `random` 在各料號內隨機抽圖。只有元件子目錄且裡面直接放圖片時，選這個模式。
- `group` 在各料號內保持 LOT 或 PCB 完整，例如 `raw_data/R0603/OK/LOT01/*.png`。不同料號分別規劃，同一 PCB 跨料號時不保證落在同一集合。
- 有 NG 圖片時請放在每個料號的 `NG/` 並將良品放入 `OK/`，或用 `--ng-source` 指定另含同名料號資料夾的根目錄。沒有 OK/NG 分類的料號會將子目錄內的所有圖片視為良品。

### 以百分比或張數切分

Random 和 Group 都接受整數張數或帶有 `%` 的百分比，可混用。
例如 20,000 張 OK 可分為 500 張訓練、5,000 張校準、4,500 張驗證和 10,000 張測試。

```bash
uv run anomaly-detect split --strategy random \
  --source raw_data/R0603/OK --output datasets/R0603_random \
  --train-count 2.5% --cal-count 25% --val-count 22.5% --test-count 50% \
  --seed 42 --dry-run
```

百分比一律以來源全部 OK 張數為分母，NG 不計入。混用時固定張數也占用總額，總需求不可超過來源張數。
先將需求總數四捨五入，再將各集合無條件捨去後的差額依小數餘額由大到小補齊。
餘額相同時依 train、cal、val、test 順序分配。合計 100% 時會用完全部 OK。
Group 預設必須能用完整群組湊出換算後的各集合張數。

### Random 隨機抽圖

```bash
uv run anomaly-detect split --strategy random \
  --source raw_data/R0603/OK --output datasets/R0603_random \
  --train-count 500 --cal-count 5000 --val-count 4500 --test-count 10000 \
  --seed 42 --dry-run
```

`--dry-run` 只檢查分配並列出統計，移除此選項才會寫入新目錄。
使用相同的來源清單、參數與執行環境可重現分配。預設 seed 為 42。
同一 PCB 有多張圖片時，建議用 Group 避免跨集合。

### Group 依 LOT 或 PCB 整組切分

預設以來源下的第一層資料夾作為群組，例如 `OK/LOT01/a.png` 和 `OK/LOT01/b.png` 會一起分配。
若有 10 個各含 100 張的 LOT，可以這樣切分。

```bash
uv run anomaly-detect split --strategy group \
  --source raw_data/R0603/OK --output datasets/R0603_group \
  --train-count 400 --cal-count 200 --val-count 100 --test-count 300
```

若檔名為 `20261218_LOT001_PCB001_R101.png`，可以加上 `--group-regex '(LOT[0-9]+_PCB[0-9]+)'`。
正規表示式須有一個捕獲群組，且能從每張圖片的檔名擷取非空 ID。
Group 允許整組未選取，但不會拆組來湊數。若無解，請調整各集合張數或分組單位。
若接受調整各集合張數，可在 Group 指令加上 `--allow-approximate --dry-run`，先比較 `target_ok`（目標）和 `counts`（實際）。
此模式保留完整群組，將各集合與目標張數的絕對差加總後最小化。目標為 0 的集合維持空白，正數集合至少分到一組。
若目標總數等於來源張數，會分完所有圖片。部分抽樣時，實際總數可能高於或低於要求。
例如 250 張分為 5 組各 50 張，70% / 10% / 10% / 10% 的目標為 175 / 25 / 25 / 25，
近似分配為 100 / 50 / 50 / 50。若差距過大，請確認是否能以更細的獨立單位分組。
求解超過 30 秒會停止並回報。

| 參數 | 輸出 | 用途 |
| --- | --- | --- |
| `--train-count`（必填） | `train_ok/` | 建立良品特徵庫 |
| `--cal-count` | `cal_ok/` | 校準判定門檻 |
| `--val-count` | `val_ok/` | 比較模型設定 |
| `--test-count` | `test_ok/` | 最終評估誤報率 |
| `--ng-source`（選填） | `test_ng/` | 加入指定目錄的所有 NG，不參與 OK 分組或計數 |

未指定的選填張數預設為 0。剩餘圖片保留在原處。輸出目錄必須尚未存在且位於來源目錄之外。
預設 `--mode copy` 複製圖片，`--mode symlink` 建立絕對路徑符號連結，來源需保持可用。
`manifest.csv` 記錄入選圖片的集合、群組、來源及目的路徑，`split_summary.json` 記錄參數和張數。

### AnomalyDINO 單一元件與批次訓練

直接使用上述切分結果。單一元件指定料號目錄，批次模式指定上一層目錄。

```bash
uv run examples/aoi_dino.py datasets/run01/R0603 --out results/single/R0603

uv run examples/aoi_dino.py datasets/run01 --multi-component \
  --size 252 --quantile 0.99 --out results/batch01
```

批次模式依序訓練第一層所有非隱藏子目錄，各料號獨立建庫與校準。輸出目錄須尚未存在並位於資料集外。
每個元件需要非空的 `train_ok`、`cal_ok` 和 `test_ok`。選用的 `val_ok` 和 `test_ng` 只計分，不參與建庫或門檻校準。
相同檔案內容若跨集合會報錯。預設尺寸 252，須為 14 的倍數且至少 28。
`--quantile 0.99` 代表使用各自校準集的第 99 百分位，分數大於門檻時標記為異常。

批次輸出位於 `results/batch01/<料號>/`，單一元件直接寫入指定目錄。

| 檔案 | 內容 |
| --- | --- |
| `bank.pt` | 該元件的特徵庫，使用時需搭配相同預訓練編碼器及前處理，無法直接作為 Lightning 的 .ckpt |
| `config.json` | 編碼器名稱、尺寸、分位數、門檻和訓練檔案清單 |
| `scores.csv` | 校準、驗證及測試影像的原始分數與判定 |
| `metrics.json` | 各集合張數、門檻、驗證與測試集標記數及比例 |

批次根目錄的 `batch_summary.json` 彙整成功結果及失敗原因。某料號缺圖或資料有誤時，程式會繼續處理其餘料號，
最後以狀態碼 1 結束。修正後可用單一元件指令補跑至新目錄，原批次摘要不會被更新。

### 已經先做影像增強又隨機切分時

若 `aug_00115_crop.jpg` 與 `aug_00065_crop.jpg` 跨集合重複，且原有測試集尚未用於調參，可重新分配：

```bash
uv run examples/aoi_dino.py datasets/run01 --multi-component --regroup-augmented --seed 42 --out results/regroup01
```

每個料號在記憶體中重新合併所有 OK 集合（含 test_ok），按去掉 `aug_數字_` 前綴的檔名和檔案內容分組，
依原各集合張數比例分派來源群組。內容完全相同的 OK 僅保留一份。訓練使用分到的所有不同版本，
校準、驗證、測試每組只取一張，優先使用原圖，沒有原圖時仍可能採用增強圖。test_ng 不重分，OK/NG 內容衝突會停止該料號。
實際分配請看 config.json 的 train_ok 和 scores.csv 的 split 欄，原始路徑保留不變。metrics.json 的 regroup 記錄來源群組和去重統計。
若有固定測試集或需要 LOT 隔離，請勿使用此選項。正式評估請先切分原圖，只增強 train_ok，並用獨立未增強影像驗證。

### 使用已訓練的 AnomalyDINO 推論

`--model-dir` 會讀取各模型的 bank.pt 和 config.json，沿用尺寸、編碼器及門檻。請指定新的輸出目錄。

```bash
# 依訓練時 scores.csv 的分配重跑 val_ok、test_ok 和 test_ng，適用重新分組後的資料
uv run examples/aoi_dino.py datasets/run01 --multi-component --model-dir results/batch01 --replay --out results/replay01

# 全新資料，第一層目錄與模型料號同名
uv run examples/aoi_dino.py datasets/new --multi-component --model-dir results/batch01 --out results/predict01

# 單一料號
uv run examples/aoi_dino.py datasets/new/R0603 --model-dir results/batch01/R0603 --out results/predict02
```

新資料可直接放圖片，或在料號下使用 OK/、NG/ 子資料夾。只使用未參與建庫、校準的獨立來源評估。
scores.csv 按原始分數由高到低排序，超過門檻標記 NG。metrics.json 的 flagged_rate 中，
test_ok 對應誤報率，test_ng 對應檢出率，unlabeled 只能表示被標記的比例。批次根目錄另有 batch_summary.json。

### 每個料號的推論圖片及統計

使用 `--model-dir` 推論時自動產生以下輸出，包含 `--replay`。批次模式在每個料號目錄各自儲存，單一模式直接寫入 `--out`。

| 檔案或目錄 | 用途 |
| --- | --- |
| `classified/OK/`、`classified/NG/` | 依模型判定複製原檔，保留來源相對路徑以避免同名檔互相覆蓋。第一層 OK/NG 是預測，內層可能是原始標籤。 |
| `heatmaps/000001.png` | 移除模型輸入的補邊，還原原圖尺寸。藍色到紅色代表異常程度由低到高。 |
| `overlays/000001.png` | 將同編號熱圖疊回原圖，異常程度越高，熱圖越明顯。 |
| `score_histogram.png` | 各料號的影像分數分布及門檻虛線。有標籤時依實際良品與瑕疵分色，未標註時合併統計。 |

`scores.csv` 按異常分數降序排列。從 `classified_path`、`heatmap_path`、`overlay_path` 查找各圖，路徑相對於 CSV 所在目錄。
同料號熱圖共用色階，上限為影像門檻的 1.5 倍（門檻非正時用 1），記錄於 `metrics.json` 的 `heatmap_max`。
色階僅供定位參考，OK/NG 仍由整張影像的 raw_score 和門檻決定。請預留原檔副本與兩份 PNG 的空間。

### 主 CLI 的 Folder 模式

使用主 CLI 的 Folder 模式時，請另外指定 `--normal-dir train_ok --normal-test-dir test_ok`，
有 NG 時指定 `--abnormal-dir test_ng`。主 CLI 有自己的驗證集切分設定，不會自動載入 cal_ok 或 val_ok。

## 資料集格式

### 1. 自訂資料夾（`--dataset folder`，預設）

最常見的瑕疵檢測情境。目錄結構範例：

```
my_dataset/
├── normal/        # 正常（良品）影像，用於訓練         --normal-dir
├── abnormal/      # 瑕疵影像，用於測試                 --abnormal-dir
├── masks/         # （選用）瑕疵的 ground-truth 遮罩    --mask-dir
└── normal_test/   # （選用）保留給測試的正常影像        --normal-test-dir
```

* 訓練只使用 `normal/`（無監督）。
* 測試集由 `abnormal/`（＋選用的正常影像）組成；預設 `--val-split-mode from_test --val-split-ratio 0.5`，
  因此 test 影像會被抽一半作為 validation。
* 若提供 `--mask-dir`，會額外計算並繪製 **像素級 (pixel-level)** 指標。

### 2. MVTec AD 基準資料集（`--dataset mvtec`）

用來快速驗證整條流程（anomalib 可自動下載）：

```bash
anomaly-detect train --dataset mvtec --category bottle --model patchcore
```

---

## 使用範例

### 訓練 train

```bash
# PatchCore + 自訂資料夾
anomaly-detect train \
    --model patchcore \
    --data-root /data/my_dataset \
    --normal-dir normal --abnormal-dir abnormal --mask-dir masks \
    --image-size 256 \
    --results-dir results/patchcore

# 訓練後保留並輸出全部 abnormal 測試結果
anomaly-detect train \
    --model patchcore \
    --data-root /data/my_dataset \
    --normal-dir normal --abnormal-dir abnormal --mask-dir masks \
    --image-size 256 \
    --val-split-mode same_as_test \
    --save-all-abnormal \
    --results-dir results/patchcore

# Dinomaly（DINOv2 輸入需為 14 的倍數，故用 224；建議 GPU）
anomaly-detect train \
    --model dinomaly \
    --data-root /data/my_dataset \
    --image-size 224 --max-epochs 50 \
    --accelerator gpu --devices 1 \
    --results-dir results/dinomaly
```

訓練完成後會：
* 印出測試集指標表，
* 將 checkpoint 路徑與指標寫入 `results/.../train_metrics.json`，
* 預設自動產生驗證圖表（可用 `--no-visualize` 關閉）。

### 驗證 validate

針對既有 checkpoint 重新計算指標：

```bash
anomaly-detect validate \
    --model patchcore \
    --ckpt results/patchcore/.../model.ckpt \
    --data-root /data/my_dataset \
    --mask-dir masks
```

指標會輸出至終端機並存成 `validation_metrics.json`。

### 驗證圖表 visualize

```bash
anomaly-detect visualize \
    --model patchcore \
    --ckpt results/patchcore/.../model.ckpt \
    --data-root /data/my_dataset --mask-dir masks \
    --output-dir results/patchcore/charts \
    --num-samples 16

# 對既有 checkpoint 重新輸出全部 abnormal 結果
anomaly-detect visualize \
    --model patchcore \
    --ckpt results/patchcore/.../model.ckpt \
    --data-root /data/my_dataset --mask-dir masks \
    --val-split-mode same_as_test \
    --save-all-abnormal \
    --output-dir results/patchcore/charts
```

會在輸出資料夾產生：

| 檔案 | 內容 |
| --- | --- |
| `roc_curve.png` | 影像級 ROC 曲線 + AUROC |
| `pr_curve.png` | 影像級 Precision-Recall 曲線 + AP |
| `score_histogram.png` | 異常分數分布（正常 vs 瑕疵）＋ 門檻線 |
| `confusion_matrix.png` | 在模型操作門檻下的混淆矩陣 |
| `pixel_roc_curve.png` | 像素級 ROC（**僅在提供 `--mask-dir` 時**） |
| `qualitative_samples.png` | 原圖｜異常熱圖｜預測遮罩｜GT 遮罩 |
| `abnormal_results/` | 每張 abnormal 的獨立結果圖（需加 `--save-all-abnormal`） |
| `summary.json` | 上述各項指標的機器可讀摘要 |

---

## 常用參數

| 參數 | 說明 | 預設 |
| --- | --- | --- |
| `--model, -m` | `patchcore` / `anomaly_dino` / `dinomaly` | `patchcore` |
| `--dataset` | `folder` 或 `mvtec` | `folder` |
| `--data-root` | 自訂資料集根目錄 | — |
| `--image-size` | `256` 或 `256x256`；省略則用各模型預設 | per-model |
| `--batch-size, -b` | 批次大小 | 32 |
| `--max-epochs` | 覆寫 epochs | per-model |
| `--accelerator` | `auto` / `cpu` / `gpu` / `mps` | `auto` |
| `--devices` | `auto`、整數或 `0,1` | `auto` |
| `--results-dir` | 輸出根目錄 | `results` |
| `--seed` | 隨機種子 | — |
| `--val-split-mode` | `from_test` 會從 test 抽 validation；要保留全部 abnormal 測試結果請用 `same_as_test` | `from_test` |
| `--val-split-ratio` | `from_test` / `from_train` 時抽出的比例 | `0.5` |
| `--save-all-abnormal` | 在 `charts/abnormal_results/` 輸出每張 abnormal 的結果圖 | 關閉 |
| `--num-samples, -n` | `qualitative_samples.png` 內的範例張數；不是全部結果輸出 | `12` |

完整參數請見 `anomaly-detect <command> --help`。

---

## 專案結構

```
anomaly_cli/
├── cli.py          # Typer CLI：train / validate / visualize
├── config.py       # RunConfig / DataConfig 設定物件
├── models.py       # 模型工廠（patchcore / anomaly_dino / dinomaly）
├── datamodules.py  # Folder / MVTecAD datamodule
├── runner.py       # Engine 生命週期與 train/validate/predict 編排
└── charts.py       # 所有驗證圖表（ROC / PR / 直方圖 / 混淆矩陣 / 範例圖）
```

設計上 anomalib / torch / matplotlib 皆為**延遲匯入**，因此 `--help` 不需安裝完整環境即可顯示。
