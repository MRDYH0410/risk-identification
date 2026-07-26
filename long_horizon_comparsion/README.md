# RQ2：Model C 远期风险识别

当前论文使用的唯一执行入口是
`long_horizon_comparsion.developmental_16_20q.run_pipeline`。其方法为
“16–20Q远期landmark下的低维当前状态跨模态早期融合”，全部新增代码、结果与图件
分别隔离在`developmental_16_20q/`、`output/developmental_16_20q/`和
`figures_output/developmental_16_20q/`。

根目录保留的面板构建脚本及`output/model_c_primary/`只用于冻结输入、12–16Q
主检验追溯和窗口局部性披露，不是新版RQ2的执行入口，也不应继续用于生成论文主结果。
此前不再采用的旧图件已从当前论文图目录排除。

## 研究问题

在固定的远期事件窗口内，组合模型 Model C 是否同时优于：

- Model A：财务信息；
- Model B：文本信息；
- Model C：同一时点可得的财务与文本信息的早期特征融合。

三个模型使用完全相同的公司级外层切分、学习器集合和集成规则。主要判定要求为：

1. `AUC(C) - AUC(A) >= 0.03`；
2. `AUC(C) - AUC(B) >= 0.03`；
3. 两个公司配对 bootstrap 95% 区间下界均大于 0；
4. 两个单侧公司配对 score-swap permutation p 值的 intersection–union 联合值 `< 0.05`。

## 当前结果的解释边界

- 冻结的历史累积特征主检验（12–16 个季度）未支持 Model C 同时显著胜过 A/B。
- 主检验之后运行的当前状态型敏感性分析，在 16–20 个季度发现一个开发性候选：AUC 分别为 A=0.699、B=0.641、C=0.815；C−A 的 95% CI 为 [0.020, 0.216]，C−B 为 [0.082, 0.272]，联合单侧 permutation p=0.011。
- 该窗口由当前样本上的方法开发发现，不能替代冻结主检验，也不能表述为独立确认。论文中的确认性结论需要新数据或预先注册的独立复现。

## 新版一键运行

在 `C:\MRDYH\paper\risk identification\code\pythonProject - Copy` 下运行：

```powershell
C:\Users\Owner\anaconda3\python.exe -m long_horizon_comparsion.developmental_16_20q.run_pipeline
```

强制重建模型、推断与论文图：

```powershell
C:\Users\Owner\anaconda3\python.exe -m long_horizon_comparsion.developmental_16_20q.run_pipeline --rebuild-models
```

仅运行完整性与精确值验收：

```powershell
C:\Users\Owner\anaconda3\python.exe -m long_horizon_comparsion.developmental_16_20q.verify
```

## 冻结的历史与输入构建代码

- `build_call_documents.py`、`build_financial_landmarks.py`和
  `build_coverage_aware_panel.py`：构建新版读取的冻结landmark面板；
- `fit_model_c_models.py`、`evaluate_model_c_advantage.py`和
  `run_model_c_sensitivities.py`：保留12–16Q主检验及方法开发轨迹，禁止作为新版主入口；
- `build_factset_supplement_manifest.py`：数据缺口与补充检索清单。

## 新版关键输出

- `output/developmental_16_20q/developmental_16_20q_conclusion.json`
- `output/developmental_16_20q/company_consensus_scores.csv`
- `output/developmental_16_20q/tables/paired_inference.csv`
- `output/developmental_16_20q/rq1_integrity_check.json`
- `figures_output/developmental_16_20q/`

## 数据限制

当前事件终点主要是 Compustat delisting date，而不是统一核验的法律破产申请日；比较组主要由并购/清算退出公司构成，缺少持续经营健康对照；远期电话会覆盖明显稀疏。这些限制应同时约束主检验和开发性候选的解释。
