# LLM CoT Financial Forecasting
### A Comparative Study of Chain-of-Thought Strategies for Financial Forecasting Using Large Language Models

以大型語言模型（Large Language Model, LLM）分析財經新聞，預測台灣上市公司隔日股價方向，並比較不同 Chain-of-Thought（CoT）提示策略對模型推論及交易績效的影響。

本研究提出 **Plan-Solve-Verify（PSV）** 提示策略，在 Plan-and-Solve 架構中加入驗證階段，並進一步研究多次獨立推論、多數決聚合及信心門檻對預測穩定性與交易績效的影響。

---

## 1. Project Overview

大型語言模型具備自然語言理解與推理能力，但在處理財經新聞時，可能因資訊不完整、市場雜訊及推論不一致而產生錯誤判斷。

本研究使用 Google Gemini API，將財經新聞作為模型輸入，要求模型分析新聞內容並預測隔日股價方向。

研究主要探討以下問題：

- 不同 Chain-of-Thought 提示策略是否會影響 LLM 的金融預測表現？
- 在 Plan-and-Solve 的基礎上加入 Verify 階段，是否能改善模型的推論品質？
- 多次獨立推論與多數決機制是否能提升預測結果的穩定性？
- 模型的多數決一致性是否能作為信心指標，用於交易訊號篩選及風險控管？

## 2. Research Scope

| 項目 | 研究設定 |
|---|---|
| 研究期間 | 2020/01/01 – 2025/12/31 |
| 研究標的 | 台灣十檔大型權值股 |
| 新聞資料 | 依公司分類之財經新聞 |
| 市場資料 | 股票期貨價格 |
| LLM | Google Gemini 2.5 Flash-Lite |
| API | Google Gemini API |
| Temperature | 1 |
| 單日推論次數 | 每日每種策略 50 次獨立推論 |
| 預測目標 | 隔日股價上漲、下跌或持平 |

### Target Companies

| Company | Stock Code |
|---|---|
| TSMC | 2330 |
| Hon Hai | 2317 |
| MediaTek | 2454 |
| Delta Electronics | 2308 |
| Fubon Financial | 2881 |
| Cathay Financial | 2882 |
| ASE Technology | 3711 |
| Quanta Computer | 2382 |
| Chunghwa Telecom | 2412 |
| CTBC Financial | 2891 |

## 3. Methodology

### 3.1 Chain-of-Thought Strategies

本研究比較四種基準思考鏈策略與自行提出的 PSV 策略，共五種方法。

| Strategy | Description |
|---|---|
| Few-shot CoT | 透過提供新聞、推論過程與預測結果的範例，引導模型模仿推理方式。 |
| Zero-shot CoT | 透過逐步思考指令，引導模型自行產生推論過程。 |
| Plan-and-Solve CoT | 要求模型先制定解決計畫，再依照計畫逐步完成分析。 |
| Contrastive CoT | 提供正確與錯誤的推論範例，協助模型辨識不合理的推理方式。 |
| Plan-Solve-Verify CoT (Proposed) | 在 Plan-and-Solve 架構中加入 Verify 階段，要求模型檢查推論過程及最終結論的邏輯一致性。 |

### 3.2 Proposed Method: Plan-Solve-Verify (PSV)

本研究提出 PSV 提示策略，將模型推論流程分成三個階段：

**Plan — 規劃**

辨識問題類型，從新聞中提取關鍵資訊、相關實體及情境指標，並制定分析計畫。

**Solve — 解決**

依照前述計畫逐步分析新聞內容，評估不同資訊對股價的潛在影響，形成初步預測。

**Verify — 驗證**

在輸出最終結果前，重新檢查推論過程，確認分析是否合理，以及整體邏輯是否一致。

### 3.3 Multiple Inference and Majority Voting

為觀察大型語言模型在相同輸入下的生成變異性，本研究針對每日新聞預測進行 50 次獨立推論。

接著將同一交易日的多次推論結果進行多數決聚合，產生單一交易訊號。

預測結果包含三種狀態：

- `yes`：預測股價上漲。
- `no`：預測股價下跌。
- `unknown`：無法明確判斷或新聞資訊不足以支持方向，維持觀望。

### 3.4 Confidence Threshold

進一步將多數決中最高票數的比例視為模型信心度。

例如，若 50 次推論中有 45 次預測上漲，則該次預測的信心度為 90%。

透過設定不同信心門檻，分析模型共識程度對交易報酬、最大回撤及夏普比率的影響。

---

## 4. Experimental Setup

### LLM Configuration

- Model: Gemini 2.5 Flash-Lite
- API: Google Gemini API
- Temperature: 1
- Thinking Budget: Not Enabled
- Independent Inferences: 50

本研究固定模型及生成參數，主要透過 Prompt Engineering 引導模型執行不同推論策略，以比較提示設計本身對模型表現的影響。

### Trading Simulation

將模型輸出的預測結果轉換為股票期貨當沖交易訊號：

| Model Prediction | Trading Action |
|---|---|
| `yes` | 下一交易日開盤建立多頭部位，收盤平倉 |
| `no` | 下一交易日開盤建立空頭部位，收盤回補 |
| `unknown` | 不進行交易 |

回測採用買進持有（Buy and Hold）作為基準策略，並將期交稅及手續費合計 0.007% 納入每次交易成本計算。

### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Annualized Return | 衡量策略年化報酬表現 |
| Maximum Drawdown (MDD) | 衡量投資組合最大回撤及下檔風險 |
| Sharpe Ratio | 衡量風險調整後報酬 |
| ANOVA | 檢驗不同提示策略間的績效差異 |
| Bonferroni Correction | 進行多重比較校正 |
| Bootstrap | 評估 PSV 與 PS 的多數決績效差異 |
| Monte Carlo Subsampling | 檢驗不同推論樣本數下的結果穩健性 |

---

## 5. Experimental Results

### 5.1 Single Inference Performance

五種提示策略在 50 次獨立推論實驗下的平均年化報酬率：

| CoT Strategy | Annualized Return |
|---|---:|
| Few-shot CoT | 24.57% |
| Zero-shot CoT | 22.23% |
| Plan-and-Solve CoT | 27.43% |
| Contrastive CoT | 24.43% |
| **Plan-Solve-Verify CoT** | **27.94%** |

ANOVA 結果顯示，不同提示策略的績效存在顯著差異：

`F(4,196) = 77.42, p < 0.001`

Bonferroni 事後比較顯示，PS 與 PSV 均顯著優於其他三種基準策略，但 PS 與 PSV 兩者之間未達統計顯著差異。

### 5.2 Majority Voting Performance

將每日 50 次獨立推論結果透過多數決聚合後，各策略的年化報酬率如下：

| CoT Strategy | Annualized Return | Excess Return vs. B&H |
|---|---:|---:|
| Few-shot CoT | 26.14% | +6.14% |
| Zero-shot CoT | 24.76% | +4.76% |
| Plan-and-Solve CoT | 30.91% | +10.91% |
| Contrastive CoT | 26.47% | +6.47% |
| **Plan-Solve-Verify CoT** | **33.32%** | **+13.32%** |

PSV 在多數決聚合情境下取得最高年化報酬率，較買進持有策略高出 13.32 個百分點。

### 5.3 Bootstrap Statistical Analysis

為進一步分析 PSV 與 PS 在多數決情境下的績效差異，使用 1000 次 Bootstrap 重抽樣進行比較。

| Metric | Result |
|---|---:|
| PSV Mean Annualized Return | 33.18% |
| PS Mean Annualized Return | 30.02% |
| Mean Difference | +3.16 percentage points |
| 95% Empirical Confidence Interval | [0.69%, 5.74%] |
| Bootstrap Win Rate | 99.30% |
| Empirical p-value | 0.008 |

結果顯示，在本研究的重抽樣設定下，PSV 相較於 PS 具有較高的年化報酬表現。

### 5.4 Confidence Threshold Analysis

實驗亦分析不同信心門檻下的報酬與風險變化。

主要觀察結果：

- 提高信心門檻會降低整體年化報酬率。
- 較高的信心門檻能降低最大回撤。
- PSV 在 0.80 的信心門檻下取得其不同門檻設定中的最佳夏普比率。
- 過高的信心門檻可能減少有效交易機會，導致風險調整後績效下降。

---

## 6. Repository Structure

本 Repository 為論文研究成果展示版本，主要提供研究方法、代表性資料、Prompt 設計、模型輸出範例及實驗結果。

```text
.
├── history_data/tw/
│   ├── news_title/
│   │   ├── 2330news_title.json
│   │   ├── 2317news_title.json
│   │   ├── 2454news_title.json
│   │   └── ...
│   │
│   └── stock_price/
│       ├── 2330_futures.csv
│       ├── 2317_futures.csv
│       ├── 2454_futures.csv
│       └── ...
│
├── prompt/
│   ├── few_shot_cot.txt
│   ├── zero_shot_cot.txt
│   ├── contrastive_cot.txt
│   ├── plan_and_solve.txt
│   └── plan_solve_verify.txt
│
├── out_stock/Expands/
│   ├── ContrastiveCoT_temp1.0_1
│   │   ├── 2330_expand.json
│   │   ├── 2317_expand.json
│   │   └── ...
│   │
│   ├── FewShotCoT_temp1.0_1
│   │   └── ...
│   │
│   └── ...
│
├── analysis_ttest_plan_compare/
│   ├── repeated_measures_anova_results_50runs.csv
│   ├── pairwise_paired_ttests_bonferroni_50runs.csv
│   ├── multi_method_summary_50runs_PlanAndSolveCoT.csv
│   └── ...
│
├── consistency analysis/
│   ├── reasoning_consistency_analysis_fewshotcot.csv
│   ├── reasoning_consistency_analysis_zeroshotcot.csv
│   ├── reasoning_consistency_analysis_contrastivecot
│   └── ...
│
├── 圖/
│   ├── bootstrapping.png
│   └── ...
│
└── README.md
```

資料夾中的新聞、模型輸出及結果檔案以實際公開內容為準。

---

## 7. Public Scope and Limitations

本專案為碩士論文研究的整理與展示版本，並非完整的端到端研究重現套件。

**公開內容：**

- 五種 CoT 提示策略 Prompt 設計。
- 代表性新聞資料範例與資料格式。
- 代表性 LLM 推論輸出。
- 單次推論與多數決實驗結果。
- Bootstrap 等統計分析結果。

**未公開內容：**

- 完整原始新聞資料全文。
- 完整股票期貨交易回測程式。
- 未納入論文最終研究的實驗程式及測試資料。

**Research Limitations:**

1. 本研究主要使用單一 LLM（Gemini 2.5 Flash-Lite），尚未驗證不同模型間的泛化能力。
2. 研究標的集中於台灣十檔大型權值股，未涵蓋中小型股票。
3. 交易框架以股票期貨當沖為主，未涉及隔夜持倉及其他交易週期。
4. 受 API 呼叫成本限制，多數決績效差異部分透過 Bootstrap 與 Monte Carlo Subsampling 進行統計模擬驗證。

本研究結果為歷史資料下的回測與研究分析，不構成投資建議，也不代表未來市場績效。

---

## 8. Thesis Information

**Title:** 一個大型語言模型思考鏈策略於金融預測之比較性研究

**English Title:** A Comparative Study of Chain-of-Thought Strategies for Financial Forecasting Using Large Language Models

**Degree:** Master of Engineering, Department of Computer Science and Information Engineering

**University:** National University of Kaohsiung

**Year:** 2026

**Research Topics:** Large Language Models, Prompt Engineering, Chain-of-Thought, Financial Forecasting, Quantitative Trading

**Full Thesis:** https://hdl.handle.net/11296/u6x2jb

---

## 9. Author

**Yi-Xuan Cai**

