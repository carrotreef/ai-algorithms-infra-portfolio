# 三分钟检查交叉验证文件

解压后进入 experiment-audit 目录，使用 Python 3.10 或更高版本。无需安装依赖。示例全部为合成数据，工具由 AI 辅助开发。

```sh
python3 -I scripts/audit.py examples/folds.csv --folds 2
python3 -I scripts/audit.py examples/folds.csv --folds 2 --oof examples/oof.csv --classes cat dog
python3 -I test_cli.py -v
```

第一条只检查分组。第二条把乱序的折外预测按样本 ID 对齐，预期返回 pass、4 个样本、3 个组。第三条运行自动化测试。

## 试一次故意的错误

```sh
python3 -I scripts/audit.py examples/leak.csv --folds 2
```

返回 1 和 `manifest_group_crosses_folds`。第 3 行与第 2 行同属 g1，却分到不同验证折。如果训练集由其余折组成，同组样本就会同时进入训练集和验证集。应检查分组键、重新划分并重新训练受影响的折。

## 换成自己的文件

- 清单表头为 `sample_id,group_id,fold`。每个样本一行，组 ID 可用原图或设备的匿名编号。折号从 0 开始，每折至少一个样本。
- 预测表头示例为 `sample_id,fold,p_cat,p_dog`。每个样本恰好一条折外预测，折号必须与清单一致。概率须在 0 到 1 之间且有限，行和与 1 的绝对误差至多为 0.000001。
- 从独立的训练配置取得折数和类别顺序。照抄待查文件的列顺序会失去核对意义。重复交叉验证请每轮分别检查。
- 退出码 0 表示所选检查通过，1 表示发现问题，2 表示文件、参数或表头有误。前两种输出 JSON。接入流水线时只在 0 时继续评分。
- `missing_from_oof` 指向清单行号。工具无法发现两份文件同时漏掉的样本，也无法证明模型训练时没有使用验证数据。更多细节见 [英文说明](README.md)。
