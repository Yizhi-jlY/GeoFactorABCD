# GeoFactor OfficeBlind V3.1 — 全物品误差审阅

V3.1 将冻结预测与误差审阅输出分开保存。只能在预测冻结并通过 SHA-256 校验后运行：

```powershell
python code/v3_1/all_object_error_review.py `
  --prediction-root <frozen-V3-metric-candidate> `
  --ground-truth-root <sealed-postfreeze-measurements> `
  --postfreeze-identity-map <optional-reviewed-identity-overrides.csv> `
  --out <new-review-directory>
```

脚本先校验预测冻结，再读取测量表。`all_object_error_review.csv` 对每个预测物件各写一行，列出逐轴预测值、实测值、绝对误差和 MAPE。`ground_truth_coverage.csv` 另列所有有实测记录但没有唯一预测对应物的项目。

可选的冻结后身份映射只接受经过视觉复核、确认、唯一对应并写明证据的记录。它只补充评测映射，不改变预测或模型参数。未测量、相互冲突或轴向不对应的尺寸保留空 MAPE。用于尺度校准的房间长宽不计入家具独立误差。

报告同时给出逐物件 MAPE、对象宏平均 MAPE、逐轴宏平均 MAPE 和覆盖率；即使没有真实值，每个预测物件也保留一行并写明未计分原因。报告和 CSV 最后另有 SHA-256 冻结清单。
