# DATA3888 单变量实验手册（ViT E2E）

## 0. 目的

这份手册用于把改进策略做成**可复现、可解释、可比较**的实验流程。

原则只有三条：

1. 每次只改一个变量（Single Variable Ablation）
2. 固定数据切分（防泄漏 split 不变）
3. 统一评估与记录格式（便于横向比较）

---

## 1. 代码中已经支持的开关

当前训练脚本已经支持以下实验参数：

- 长尾策略
  - `--focal-gamma`
  - `--deferred-reweight-start`
  - `--deferred-reweight-ramp-epochs`
  - `--immune-weight`
  - `--weight-*`
- 优化与正则
  - `--weight-decay`
  - `--grad-clip-norm`
  - `--label-smoothing`
- 多尺度增强
  - `--multiscale-train`
  - `--multiscale-sizes`
  - `--crop-scale-min`
  - `--crop-scale-max`
- DINO/自监督初始化
  - `--dino-init`
- 防泄漏切分
  - `--split-mode spatial`
  - `--metadata-dir`
  - `--split-export`

---

## 2. 统一实验基线

先跑一个严格基线，后续所有实验都在它基础上只改一个变量。

### 2.1 基线训练命令（服务器）

```bash
cd /root/autodl-tmp/DATA3888-image-13

python3 baseline/run_train.py \
  --model vit \
  --head linear \
  --epochs 20 \
  --batch-size 32 \
  --lr 2e-4 \
  --weight-decay 1e-4 \
  --warmup-ratio 0.1 \
  --split-mode spatial \
  --metadata-dir Data/metadata_code \
  --split-export results/splits/base_vit_linear.csv \
  --checkpoint-dir saved_models/ablation/base \
  --output saved_models/ablation/base/final_model.pt
```

### 2.2 基线评估命令

```bash
python3 baseline/run_evaluation.py \
  --model vit \
  --weights saved_models/ablation/base/best_checkpoint.pt \
  --batch-size 32 \
  --save-dir results/eval_ablation/base
```

> 说明：评估优先使用 `best_checkpoint.pt`，不是 `final_model.pt`。

---

## 3. 单变量实验矩阵（可直接跑）

每个实验只在基线上新增一组参数。

## 实验 A：Focal Loss（长尾）

### 参数

```bash
--focal-gamma 1.5
```

### 完整命令

```bash
python3 baseline/run_train.py \
  --model vit --head linear --epochs 20 --batch-size 32 \
  --lr 2e-4 --weight-decay 1e-4 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --split-export results/splits/expA_focal.csv \
  --checkpoint-dir saved_models/ablation/expA_focal \
  --output saved_models/ablation/expA_focal/final_model.pt \
  --focal-gamma 1.5
```

### 理想改进

- 少数类/难类的 recall 与 F1 提升
- subtype macro-F1 提升

### 失败信号

- 总体 loss 波动变大
- 主流类别精度明显下降

### 失败后处理

- 把 `--focal-gamma` 从 1.5 降到 1.0 或 0.5
- 若仍不稳，关闭 focal，改做实验 B

---

## 实验 B：Deferred Reweight（后期加权）

### 参数

```bash
--deferred-reweight-start 6 --deferred-reweight-ramp-epochs 5
```

### 完整命令

```bash
python3 baseline/run_train.py \
  --model vit --head linear --epochs 20 --batch-size 32 \
  --lr 2e-4 --weight-decay 1e-4 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --split-export results/splits/expB_deferred.csv \
  --checkpoint-dir saved_models/ablation/expB_deferred \
  --output saved_models/ablation/expB_deferred/final_model.pt \
  --deferred-reweight-start 6 --deferred-reweight-ramp-epochs 5 \
  --immune-weight 1.2
```

### 理想改进

- 前期收敛稳定，后期少数类追上来
- 比从 epoch1 直接重加权更稳

### 失败信号

- 后期 val_loss 上升，过拟合加剧

### 失败后处理

- 把 start 往后移（例如 8）
- 减小 immune/subtype 权重幅度

---

## 实验 C：多尺度训练（泛化）

### 参数

```bash
--multiscale-train --multiscale-sizes 192,224,256
```

### 完整命令

```bash
python3 baseline/run_train.py \
  --model vit --head linear --epochs 20 --batch-size 32 \
  --lr 2e-4 --weight-decay 1e-4 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --split-export results/splits/expC_multiscale.csv \
  --checkpoint-dir saved_models/ablation/expC_multiscale \
  --output saved_models/ablation/expC_multiscale/final_model.pt \
  --multiscale-train --multiscale-sizes 192,224,256
```

### 理想改进

- 对尺度变化更鲁棒
- 外部数据或不同放大倍率下更稳定

### 失败信号

- 训练速度明显变慢，收益不明显
- 过强增强导致 early epoch 收敛慢

### 失败后处理

- 收窄尺度范围：`224,256`
- 增加 epoch（例如 25）再看趋势

---

## 实验 D：优化正则（稳定）

### 参数

```bash
--weight-decay 5e-4 --grad-clip-norm 1.0 --label-smoothing 0.05
```

### 完整命令

```bash
python3 baseline/run_train.py \
  --model vit --head linear --epochs 20 --batch-size 32 \
  --lr 2e-4 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --split-export results/splits/expD_reg.csv \
  --checkpoint-dir saved_models/ablation/expD_reg \
  --output saved_models/ablation/expD_reg/final_model.pt \
  --weight-decay 5e-4 --grad-clip-norm 1.0 --label-smoothing 0.05
```

### 理想改进

- 训练更平滑，极端 batch 不易炸梯度
- 校准更好，泛化更稳

### 失败信号

- 收敛太慢、欠拟合

### 失败后处理

- 降低 `weight-decay` 到 `2e-4`
- 把 label smoothing 降到 `0.02` 或 `0`

---

## 实验 E：DINO 初始化（表示学习）

### 参数

```bash
--dino-init /root/autodl-tmp/dino_vit_checkpoint.pth
```

### 完整命令

```bash
python3 baseline/run_train.py \
  --model vit --head linear --epochs 20 --batch-size 32 \
  --lr 2e-4 --weight-decay 1e-4 --warmup-ratio 0.1 \
  --split-mode spatial --metadata-dir Data/metadata_code \
  --split-export results/splits/expE_dino_init.csv \
  --checkpoint-dir saved_models/ablation/expE_dino_init \
  --output saved_models/ablation/expE_dino_init/final_model.pt \
  --dino-init /root/autodl-tmp/dino_vit_checkpoint.pth
```

### 理想改进

- 早期收敛更快
- 同 epoch 下 subtype/hierarchical 指标更高

### 失败信号

- 载入后无提升，甚至不稳定

### 失败后处理

- 检查 checkpoint 是否确实为兼容 ViT backbone
- 降低初始 LR（例如 `1e-4`）再试

---

## 4. 如何判断“提升成立”

至少满足以下两条才算有效提升：

1. `subtype_acc` 或 `hierarchical_accuracy` 明显上升
2. 不是仅一次偶然：重复 2 次结果方向一致

建议阈值（可按组内共识调整）：

- `hierarchical_accuracy` 提升 >= 1.0 个百分点
- 或 `subtype macro-F1` 提升 >= 1.5 个百分点

---

## 5. 如果成功，下一步怎么做

1. 把该实验设为新基线（Baseline-v2）
2. 在新基线继续单变量实验
3. 最后再尝试“组合实验”（例如 B + C）

> 注意：组合实验必须在单变量都有效后再做，否则很难归因。

---

## 6. 如果失败，下一步怎么做

1. 回退到上一稳定基线
2. 只调一个更小幅度参数（而不是换新策略）
3. 先看错误类别是否变化，再决定是否继续

常见回退规则：

- Focal 不稳：减小 gamma
- Reweight 过拟合：延后开始 epoch，降低权重
- 多尺度变慢无收益：缩小尺度集合
- 正则过强欠拟合：降低 weight decay 和 smoothing

---

## 7. 统一记录模板（建议每次填写）

建议保存为 `results/ablation_log.csv`，每次追加一行：

- run_id
- commit
- model/head
- changed_variable
- command
- best_epoch
- val_loss_best
- lineage_acc
- subtype_acc
- hierarchical_accuracy
- key_class_f1_delta
- notes

---

## 8. 实验顺序建议（最稳）

建议顺序：

1. 基线
2. 实验 B（Deferred Reweight）
3. 实验 A（Focal）
4. 实验 D（正则）
5. 实验 C（多尺度）
6. 实验 E（DINO 初始化）

理由：先做最不破坏训练稳定性的策略，再做对数据分布和初始化影响更大的策略。

---

## 9. 一句话执行策略

先用固定防泄漏 split 跑基线，再按单变量矩阵逐个切换参数；每次只看 best checkpoint 的统一评估结果，用同一日志模板记录提升是否成立。
