# LU-SWDNet

本目录是机器学习代码的统一入口。论文主线是**激光超声声表面波测厚**；网络从声学特征预测膜厚，不输出矫正后的波形。本次不修改论文正文。

## 目录导航

| 目录 | 用途 |
|---|---|
| `src/lu_swdnet` | 当前网络、声学特征、岭回归和贝叶斯末层 |
| `experiments/small_sample_heads` | 数据准备、按 epoch 训练、回归头对照、评价、预测 |
| `outputs/small_sample_heads` | 本轮真实运行的模型、逐 epoch 日志、逐厚度预测、评价和组图 |
| `outputs/ablation_*` | 同协议分支消融与汇总 |
| `tests` | 旧权重兼容性、分组隔离和回归头计算检查 |
| `data` | 仿真声学特征及来源校验记录 |
| `legacy` | 历史代码快照：LoRA-MOMENT、时频双分支、XGBoost、候选模块、材料参数扰动与旧绘图脚本 |
| `inventory` | 原始路径—归档路径—SHA256 对照，以及外部数据/权重路径 |
| `docs` | 当前方法、使用边界和本轮结果解读 |
| `tools/collect_legacy.py` | 可复核的代码归集工具 |

历史文件保留原名和相对目录，以免混淆旧实验。原位置保留兼容副本，原始数据和旧权重不搬移。历史脚本依赖其原项目的数据路径，**不能把归档快照视为已经逐一完成移植和复跑**。后续修改当前实现请集中在 `src` 和 `experiments`，不修改 `legacy`。

## 当前模型

SAW-PRNet 原结构可直接命名为 LU-SWDNet，参数名称保持兼容。当前实现为：

120 ns 波形 → 峰频与声学特征 → 峰频参考对齐 → 频谱形状/包络自相关双分支 → 8 维融合特征 → 膜厚回归。

最终膜厚为三次峰频标定值与学习残差之和。ASB+ICB、OS-block 和自适应小波是历史候选对照，**未串联加入当前网络**。贝叶斯末层属于待验证的小样本扩展；是否保留取决于误差和区间覆盖率。

## 运行

在本目录打开 PowerShell。本机验证过的解释器为 `D:/Anaconda/python.exe`。

```powershell
# 已有打包特征时可跳过准备步骤；首次准备需要旧归档输入数据。
& D:/Anaconda/python.exe experiments/small_sample_heads/prepare_data.py
& D:/Anaconda/python.exe -m unittest discover -s tests -v

# 120 epoch，5 个厚度外折，3 个随机种子；输出目录须为新目录。
& D:/Anaconda/python.exe experiments/small_sample_heads/train.py --output outputs/repeat_01
& D:/Anaconda/python.exe experiments/small_sample_heads/evaluate.py --output outputs/repeat_01
```

`--epochs`、`--folds`、`--seeds` 可用于试跑。默认完整配置见 `protocol.json`；3 epoch 的 `outputs/smoke` 只验证流程，不能用于论文结论。默认输出目录已有运行记录时会拒绝覆盖。

单折预测示例：

```powershell
& D:/Anaconda/python.exe experiments/small_sample_heads/predict.py --checkpoint outputs/small_sample_heads/fold1_seed42 --input input_waveforms.npz --output predictions.csv
```

输入 NPZ 需有 `x`（N×512）、`peak_MHz`（N）、`window_ns`（120）。必须沿用相同接收量、时间窗与峰频定义，不能直接将任意长度实验电压塞入网络。交叉验证模型不是全数据部署模型；上述接口不表示已经完成实测精度验证。

## 评价边界

- 独立开发数据为 20 个膜厚组，不是 3620 个独立样品。派生记录继承原厚度组。
- 外层 5 折评价；内层固定留出 1 折选择正则化强度。五个原保留厚度不参与本轮。
- 训练/验证曲线来自编码器训练；贝叶斯末层闭式求解，没有另造一条迭代 loss 曲线。
- 三种回归头共享同一最终编码器。相同正则化下岭回归与贝叶斯预测均值一致。
- 95% 区间未包含编码器、标定曲线、仿真到实测系统偏差等全部不确定性。
- 材料扰动增强是已有理论频移与波形变换，不等同于新增材料参数的独立 COMSOL 求解。
- 已使用过的开发折不能重新称为盲测集；负面结果保留在运行记录中，并在结论中分析。

图中文字为英文，使用 Times New Roman，导出 PNG/PDF/SVG；不绘制 IQR。

当前已归集 194 份历史源文件及说明、795 条外部数据/权重索引。当前代码另存于 src、experiments、tests、tools。四项验证已通过，包括预测入口与保存结果一致性。结果解读见 [本轮结果与下一步](docs/本轮结果与下一步.md)。

MATLAB 可编辑脚本为 `experiments/small_sample_heads/plot_matlab.m`。本机本轮 MATLAB 启动出现 `failed to load settings errors_warnings plugin`，尚未成功生成 MATLAB .fig；Python 导出的 PNG/PDF/SVG 已成功生成并检查。脚本可在 MATLAB 恢复后直接读取实际 CSV 绘图。

