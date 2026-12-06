# 用 4 台 DGX Spark 從原版 Qwen4-35B-A3B 訓練 Looped Transformer

> 🚧 **進行中**：資料生成已完成約 98%，接下來是 anchors、訓練、評測，每完成一步就更新這份文件。

目標是重現 HuggingFace 上的 [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)：
- 從原版 `Qwen/Qwen4-35B-A3B-FP8` 出發。
- 讓模型中段的層「重複跑 2～3 圈」，用更多計算換取更深的推理。
- 原模型權重一律不動。

原作者的程式碼在 [jasontitus/loopedqwen](https://github.com/jasontitus/loopedqwen) 和 [jasontitus/loopedqwen-next](https://github.com/jasontitus/loopedqwen-next)。原作者在雲端的 H200 上訓練，本專案改在家裡 4 台 NVIDIA DGX Spark（GB10）上完成，並把整個過程完整記錄下來。

---

## 目錄
- [原理](#原理)
- [硬體與網路](#硬體與網路)
- [訓練流程總覽](#訓練流程總覽)
- [訓練紀錄](#訓練紀錄)
- [本倉庫的檔案](#本倉庫的檔案)

---

## 原理

### 1. 什麼是 Looped Transformer

一般的 Transformer 每一層只跑一次：輸入從第 0 層一路往上傳到最後一層，就產生下一個 token。

Looped Transformer 則把其中一段層當成一個「迴圈」，讓同一組權重重複處理隱藏狀態好幾次。效果像是讓模型對同一個問題「多想幾遍」：
- **參數量不變**，不用多存權重。
- **每個 token 的計算量增加**，換來更深的推理。
- **圈數可以在推論時調整**（T=1/2/3），用速度換品質。

### 2. 把 Qwen4-35B-A3B 切成三段

Qwen4-35B-A3B 是 40 層的 MoE 模型，每個 token 只啟用約 30 億參數。我們把它切成三段：

```
輸入 ─▶ [前段 Prelude L0–11] ─▶ [核心 Core L12–27] ×T 圈 ─▶ [尾段 Coda L28–39] ─▶ 輸出
              只跑 1 次               ↻ 重複 2 或 3 圈               只跑 1 次
```

| 段落 | 層 | 作用 |
|---|---|---|
| 前段 Prelude | L0–11 | 把 token 編碼成內部表示，包含 L2 的 PLE N-gram 表（FP8 約 20.5 GB） |
| 核心 Core | L12–27 | 主要的「思考」層，重複跑 T 圈 |
| 尾段 Coda | L28–39 | 把思考結果轉回詞彙機率 |

### 3. 為什麼不能直接重複跑

原模型從來沒被訓練成「L27 的輸出要再送回 L12」，直接接回去，隱藏狀態的分布會整個跑掉，模型就會胡言亂語。所以要加一些**很小、可訓練的轉接元件**，教模型怎麼「接著上一圈繼續想」。原本的 35B 權重全部凍結。

新增的可訓練元件共約 **2,610 萬參數**，還不到原模型的 0.1%：

| 元件 | 說明 |
|---|---|
| **HC 工作區入口**（rank 128） | 每一圈開始時，把「上一圈的輸出」和「原本的 L12 輸入」混合成這一圈的起點 |
| **跨圈混合器 ×4**（L15、L19、L23、L27） | 在核心段的四個位置，讓這一圈可以參考上一圈結束時的狀態（`mixer_source=core_exit`） |
| **核心 LoRA**（rank 16，L12–27） | 掛在注意力層的投影矩陣上（GDN 線性注意力的 in_proj/out_proj、完整注意力的 q/k/v/o），每一圈可以有不同的調整 |
| **Router LoRA**（rank 16，L12–27） | 微調 MoE 路由器，讓第 2、3 圈可以選用不同的專家 |
| **尾段 LoRA**（rank 16，L28–35 共 8 層） | 讓尾段適應「多想過幾圈」之後的隱藏狀態；L36–39 完全不動 |

FP8 的專家權重（MoE experts，佔模型絕大部分）完全不掛 LoRA。LoRA 只掛在本來就是 BF16 的注意力和路由器線性層上。

Qwen4 的隱藏狀態有 4 條平行串流（hc_count=4，每條 2048 維），所以每個 token 的狀態是 4×2048=8192 維。

### 4. 訓練資料：自我蒸餾 + 執行驗證

訓練資料**由原版模型自己生成**（on-policy self-distillation）：
1. 準備程式、除錯、數學、工具呼叫的題目。
2. 讓原版 Qwen4-35B-A3B 用 vLLM 每題生成 3 個「思考版」答案，以及 1 個「直接作答」版本。
3. **實際執行驗證**：程式題拿去跑單元測試，數學題比對答案，只保留答對的。
4. 跟評測題目做 8-gram 比對，確保訓練資料沒有評測題（零污染）。

用模型自己的輸出訓練，目的不是教它新知識，而是讓它在多跑幾圈之後，仍然產生跟原本一樣好、甚至更好的答案。

### 5. Boundary Anchors：省掉前段的計算

前段 L0–11 不參與訓練，每個 token 的結果永遠一樣，所以先把每筆資料在 **L12 入口的隱藏狀態**算好存到硬碟（BF16，每 token 約 16 KB），這就是 anchors。訓練時只要載入 L12–39：
- 省下前段和 20 GB PLE 表佔用的記憶體。
- 每一步都少算 12 層。

### 6. 損失函數

| 項目 | 權重 | 說明 |
|---|---|---|
| 交叉熵 CE | 1 | 預測自我蒸餾資料的下一個 token |
| KL 蒸餾 | 0.18（保留組 ret 用 1.0） | 跟原版模型（T=1）的 top-128 輸出分布做 KL，避免能力退化 |
| 停止機率 | 0.04 | 讓「什麼時候該結束思考」的機率跟原版一致 |

資料分成三組：
- **sup**：一般訓練資料。
- **ret**：保留組（retention），佔 22%，用強 KL 拉住原本的行為。
- **val**：驗證組。

### 7. 訓練技巧（照原作者 v4 設定）

- **隨機圈數**：每一步隨機用 T=2 或 T=3 訓練，讓同一組轉接元件兩種圈數都能用。
- **前 60 步只訓練轉接元件**：凍結 LoRA，先讓工作區入口和混合器穩定下來。
- **RMS 匹配**（`--delta-rms-match`）：控制跨圈加回來的增量大小，避免一開始就把狀態推爆。
- **Anchor dropout 0.2**：20% 機率強制完整帶入上一圈的狀態，增加穩健性。
- **提前中止**：第 60 步時，如果 T=2 比 T=1 的驗證 loss 改善不到 0.001 nats/token，就判定沒在學、直接停掉。
- **對照組**：用一模一樣的資料和設定訓練一個 T=1 版本（`--control-t1`）。這樣才能確認進步是「多跑幾圈」帶來的，而不只是多做了一次微調。

主要超參數：240 步、序列打包 8192、梯度累積 4、lr 1e-4、LoRA lr 2.5e-5、router lr ×12、warmup 15、AdamW (0.9, 0.95)、cosine 排程，每 40 步評估一次。

---

## 硬體與網路

| 機器 | CX7 IP | 本專案的角色 |
|---|---|---|
| joshdgx | 10.20.0.11 / 8.11 | 資料生成分片 0、評測、平常跑 vLLM 服務 |
| joshdgx2 | 10.20.0.12 / 2.12 | 資料生成分片 1、冒煙測試 |
| joshdgx3 | 10.20.2.13 / 4.13 | 資料生成分片 2、對照組訓練 |
| JoshDGX5 | 10.20.4.14 / 8.15 | 資料生成分片 3、存 anchors、主訓練（硬碟 2.9 TB） |

- 每台：NVIDIA GB10（sm_121）、121 GB CPU/GPU 統一記憶體、aarch64、Ubuntu 24.04。
- 四台用 ConnectX-7 200G 接成環狀：`joshdgx ═ dgx2 ═ dgx3 ═ dgx5 ═ joshdgx`。
- 原本的第四台 JoshDGX4 開不了機，改用 JoshDGX5，而它剛好接在原本 dgx4 那條線上，所以手動補設了 `10.20.8.15/24` 與 `10.20.9.15/24`。

## 訓練流程總覽

| 步驟 | 在哪跑 | 狀態 |
|---|---|---|
| 1. 準備容器映像檔、分送模型 | 四台 | ✅ |
| 2. 建立程式題庫、污染檢查 | joshdgx | ✅ |
| 3. 自我蒸餾資料（四台各跑一個分片） | 四台 | 🔄 3/4 完成 |
| 4. 合併資料、再做一次污染檢查 | JoshDGX5 | ⏳ |
| 5. 訓練程式預檢（FP8 Triton kernel 在 GB10 上能否執行） | JoshDGX5 | ⏳ |
| 6. 切分 sup/ret/val、存 Boundary-12 anchors | JoshDGX5 | ⏳ |
| 7. 主訓練（T=2/3）＋對照組（T=1） | JoshDGX5 ＋ joshdgx3 | ⏳ |
| 8. 評測：T=1 / T=2 / T=3 / 對照組 / 原作者權重 | 四台分工 | ⏳ |

---

## 訓練紀錄

### Day 1（2026-12-06）

#### 1. 準備環境

原作者的雲端 pipeline 只支援 x86，DGX Spark 是 ARM，所以：
- 改用本機已有的 `local/vllm-looped-qwen4` 映像檔。它已經包含 Python 3.14、torch 2.14 + CUDA 13.2、triton 3.8、transformers 5.24（含 qwen4_exp）和 vLLM looped 外掛。
- 以它為基礎補裝 `flash-linear-attention`、`pyarrow`、`datasets`，做成 `local/lq-train`（見 [`scripts/Dockerfile`](scripts/Dockerfile)），再用 `docker save | ssh docker load` 推送到四台。

**踩坑：模型只複製到 18 MB**。HF 快取裡的 snapshot 全是指向 `blobs/` 的 symlink，直接 rsync 只會複製到空殼。改用 `rsync -aL` 展開成實體檔（57 GB）。本機則用 `cp -rlL` 建 hardlink，不額外佔空間。

#### 2. 建立程式題庫（公開資料）

| 來源 | 題數 |
|---|---|
| [KodCode/KodCode-V1-SFT-R1](https://huggingface.co/datasets/KodCode/KodCode-V1-SFT-R1) | 1,320 |
| [newfacade/LeetCodeDataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset) | 840 |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) train | 373 |
| **合計** | **2,533** |

![建立程式題庫](images/01_code_pool.png)

#### 3. 評測集污染檢查

把 7 套評測題（648 題）加上 LiveCodeBench 完整 175 題建立索引：762 個精確雜湊、67,225 個 8-gram，以及 105 個 HumanEval 函式簽名。題庫中有 **107 題**跟評測題太像，全部刪掉，剩 **2,426 題**。四台上的題庫 md5 都一致（`842a6f6ca830`）。

![污染檢查通過](images/02_contamination_audit.png)

#### 4. 冒煙測試（joshdgx2，16 題）

先用 16 題確認整條流程能跑：vLLM 載入 FP8 模型、生成、執行驗證、寫檔都要通。結果 16 題思考版全部通過驗證，另有 7 題直接作答也通過，單機速度 144 tok/s（batch 小）。

![冒煙測試](images/03_smoke_test.png)

#### 5. 四台平行自我蒸餾

- 題目池共 3,986 題：程式 2,250、除錯 233、數學 803、工具呼叫 700。
- 用 `--num-shards 4 --shard-index N` 分給四台（見 [`patches/distill-sharding.patch`](patches/distill-sharding.patch)），每台約 997 題。
- 每台每批 128 題約 30 分鐘，生成速度 335–350 tok/s，每台約 4 小時。

![joshdgx 分片 0 進度](images/04_distill_shard0.png)

| 分片 | 機器 | 思考版保留 | 直接作答保留 |
|---|---|---|---|
| 0 | joshdgx | 830 | 249 |
| 1 | joshdgx2 | 825 | 254 |
| 2 | joshdgx3 | 832 | 260 |
| 3 | JoshDGX5 | 續跑中 | |

![四台狀態](images/05_four_nodes.png)

**插曲**：JoshDGX5 跑到第 768/996 題時，vLLM 的 EngineCore 收到 SIGTERM 退出，但主程式卡住沒結束，所以只看錯誤字眼的監控沒抓到。
- 此時已存下 972 筆資料，程式支援續跑，重新啟動後顯示 `Resuming with 972 existing records`。
- 監控改成也會檢查「紀錄超過 50 分鐘沒更新」。

*（待續）*

---

## 本倉庫的檔案

| 檔案 | 用途 |
|---|---|
| [`scripts/Dockerfile`](scripts/Dockerfile) | 以 `local/vllm-looped-qwen4` 為基礎，補裝訓練需要的套件 |
| [`scripts/build_pool.py`](scripts/build_pool.py) | 下載公開資料集、建立執行驗證過的程式題庫 |
| [`scripts/run_distill.sh`](scripts/run_distill.sh) | 在單台上啟動某個分片的自我蒸餾 |
| [`scripts/run_anchors.sh`](scripts/run_anchors.sh) | 切分資料，並存 Boundary-12 anchors |
| [`scripts/run_train.sh`](scripts/run_train.sh) | 用原作者的參數啟動 SFT（也可跑對照組或預檢） |
| [`scripts/status.sh`](scripts/status.sh) | 一行看四台的進度 |
| [`scripts/term2html.py`](scripts/term2html.py) | 把終端輸出轉成終端機樣式的頁面，用來截圖 |
| [`patches/distill-sharding.patch`](patches/distill-sharding.patch) | 讓 `distill_qwen4_35b_traces.py` 支援多機分片 |

每台的目錄結構是 `~/lq/{loopedqwen,loopedqwen-next,tools,logs}`，容器內掛載為 `/workspace`。

截圖都是實際程式輸出，套上終端機外框後截下來的。
