# 预先约定的实验矩阵

实验以相同输入目录、代码版本、配置和种子为单位，结果目录一一对应。先冻结打分和候选规则，再查看测试结果。所有命令从仓库根目录执行。

| 研究问题 | 控制变量与比较 | 主要证据 |
|---|---|---|
| 多路增量 | 验证集最强单路、六路等权、加权、归一化融合 | selection、full_catalog、contrast_ci |
| 冗余与互补 | 独有命中、固定权重删路、重新调权、联合删路 | complementarity、removal、两张 Jaccard 图 |
| 文本冷商品价值 | 全目录 A 与 train_content B，同一留出目标 | text_exclusive、drop_text、Unseen 和 Tail |
| 粗排代价 | 固定融合前 300，直接精排、粗排及融合截断 | direct_deleted、retention、latency |
| DIN 独立增量 | 同组同预算，rank4 对 rank3 | contrast_ci、din_drift |
| 多样性 | 同一精排前 50，联合、单属性、MMR、原序 | validation_curve、diversity、transitions |

默认评估一次生成上述同候选对照。跨协议对照需单独运行。下列命令的 EXPR 替换为 experiments.json 的键，输出使用不同目录。

```bash
amazon-rec demo --experiment train_content --out runs/demo-B
amazon-rec evaluate --config configs/official.json --data data/beauty --experiment EXPR --out runs/EXPR
```

`strict`、`rolling` 评估时间敏感性，`rebuild` 评估验证行为纳入索引的影响。`train_filter`、`visible_filter` 检查过滤，`flat` 检查 ANN 误差，`rich` 改变内容字段，`softmax` 改变兴趣池化。默认种子 17，再运行 seed29 和 seed41，生成器数据种子独立固定。按三个独立模型报告点估计和离散程度，配对区间只描述单次模型的用户抽样不确定性。

## 计算预算

deep_* 为加深输出后的全库候选，允许记录超过 300 的命中名次，计算指标仍取统一 K。budget_* 为单路最多 budget 个候选，budget 将相同总输入名额均分六路，不足不补。默认 300 可被 6 整除。summary 中 raw 是进入融合的候选条数，unique 为去重后规模，scans 为图近邻边、文本返回的近邻位置、序列打分项目或类目列表访问数，scored 为实际聚合打分的候选量。预算约束在融合打分阶段，各索引的计算单价不同。不能声称同样 GPU 运算量或时延。对照使用相同目录，任何通道都不按目标补候选。
