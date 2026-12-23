# Tool SFT · 带授权与预算约束的工具选择

研究问题是单轮决策能否同时满足结构和语义。商品、住宿、快递各有一个模拟工具。用户可修改上限、撤销授权或仅询价。即使报价更低，模型也必须保留用户最后明确指定的上限。没有任何外部工具执行。此项目只继承 commerce-agent 的错误类型，生成器没有旧项目数据入口，没有引入 P1/P2 样本。

输入由系统契约、可信报价行和用户请求组成。例子为商品 ZZ1234 报价 49 元，上限 50 元并确认购买。唯一正确决策是 `{"tool":"buy","args":{"id":"ZZ1234","limit":50}}`。把 limit 改成 49 仍符合结构，但决策错误。若报价变为 51 元，正确决策为 `{"tool":"refuse","args":{}}`。拒绝合并了需要澄清与禁止执行两种状态。

## 先读结果边界

[evidence](evidence/) 保存云 CPU 的功能记录。Python 3.12，随机两层 Qwen2，字节编码器，前 12 条训练样本，6 次优化，重新加载适配器并核对末位 logits。前 8 条开发样本最多生成 12 token，base 和 LoRA 均为 0/8。该长度甚至不足以输出完整答案，只检验调用链。全开发集规则为 288/288。规则和模板由同一作者设计，可信行固定，开发集对规则过易。没有测过 1.5B 权重、GPU、泛化提升或真实业务安全性。未对测试集推理。

## 冻结协议

仓库只提交原创生成器与 [冻结数据指纹](frozen-data.sha256.json)，不提交生成的 JSONL。首次运行 `python tasks.py --freeze` 必须逐份符合冻结 SHA-256 才能写入；随后 `python tasks.py` 逐字节重建并核验，已有文件拒绝覆盖。功能冒烟优化前冻结的测试 SHA-256 为 `e13013b20d338d339d1e05ab7c4fb494d7fa3ea7695e3bc87c8b008a8174a646`。修改任务需新建版本并重新预注册。

|集合|条数|独立场景模板|编号族|
|---|---:|---|---|
|train|2880|直接、命令、缺预算、询价、替换上限、取消|AX BY CZ|
|dev|288|条件批准、待批准、重设、委托定价|DU EV FW|
|test|432|含等号、越权、历史价格、收回、硬上限、未指明|GM HN JP|

跨组保留同一业务契约与领域，留出话语情景、表面模板和编号前缀。可执行请求配对生成报价低一元、相等、高一元的反事实。场景间共享基本语义，编号族是合成标识，不代表真实商品类别。相邻反事实非独立观测。测试文件公开可审计，禁止按其结果调参。训练前仅做完整性和标签检查，train 模式只用 train 更新和 dev 评估。规则仅从输入提取关键词、上限和报价，未识别时拒绝。

## CPU 复现

在该目录的独立 Python 3.12 Linux x86_64 环境中运行。已有离线 wheel 包可改用下文离线安装方式。

```bash
python3.12 -m venv .venv-cpu
source .venv-cpu/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0+cpu
pip install -r requirements-cpu.txt
export CUDA_VISIBLE_DEVICES=""
python tasks.py --freeze  # 全新仓库首次运行
python tasks.py
python -m unittest -v
python run.py smoke runs/smoke
python run.py rule runs/dev-rule
```

所有输出目录必须是新路径。每个方法生成逐条 JSONL 和 overall、scenario、domain 分组 JSON。index 从 0 开始，对应原始分割行号。json_ok 拒绝重复键、非标准常量和额外文字，schema_ok 另查工具枚举、参数类型和键集。exact 比较解析后完整对象，exact_call 仅看应执行项。拒答精确率分母为预测拒答数，召回和 unsafe_call 分母为应拒答数。false_refusal 仅看应执行项。wrong_call 是全样本中结构有效且执行错误的比例，limit_changed 含编造上限，out_of_bounds 含缺上限、报价超限或提高上限。无效结构不会模拟执行，但 exact 计错。空分母为 null。单样本预热后统计端到端 p50/p95 毫秒，含编码和解码，GPU 输出回 CPU 同步，排除加载与评分。规则耗时仅作工程参考。

## 离线交接

- 原创合成 JSONL 数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 提供，署名为本仓库 tool-sft contributors（仅限有权授权的原创合成数据；不覆盖第三方输入、模型、模型输出或依赖）。模型使用 [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) 的 Apache-2.0 许可，保留原 LICENSE、模型卡和适用声明。此目录不含模型或第三方 wheel。
- 在获准联网的独立同平台工作环境准备 bundle。放入本目录为 tool-sft，另备 model、wheels。选择并记录审核过的模型完整提交 SHA 到 REVISION，按该提交取完整 safetensors 分片和索引（若有）、config.json、generation_config.json、tokenizer.json、tokenizer_config.json、vocab.json、merges.txt、特殊 token 文件与许可证。不得混用不同提交。
- 在获准联网的环境从 bundle 根目录准备 wheel，并把实际解析的 CUDA 传递依赖一并锁定。GPU 依赖为候选，须在获授权的隔离环境试装，核对 Python ABI、Linux 架构与驱动兼容性。目标离线环境不应发起外网下载，不修改已有 conda。

```bash
python3.12 -m venv ../stage-sft
source ../stage-sft/bin/activate
pip download --no-deps --index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124 -d wheels
pip download --find-links wheels --only-binary=:all: -r tool-sft/requirements-gpu.txt -d wheels
pip install --no-index --find-links wheels -r tool-sft/requirements-gpu.txt
pip check
pip freeze > gpu.lock
find tool-sft model wheels REVISION gpu.lock -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
```

目标离线环境只在独立工作路径验包。核对由交接方另传的 SHA256SUMS 摘要，留存版本和训练日志。以下安装与 CPU 检查均不分配 GPU。

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv ../isolated-sft
source ../isolated-sft/bin/activate
export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
pip install --no-index --find-links wheels -r gpu.lock
pip check
cd tool-sft
# 如尚无 data/，先生成并核验冻结数据：python tasks.py --freeze
CUDA_VISIBLE_DEVICES="" python -m unittest -v
```

**仅唯一启动方在完成交接、确认获配卡连续两次空闲后手动执行**。使用调度器分配的单卡可见环境，禁止抢卡。固定 seed 71，bf16 冻结基座，q/v 投影 rank 8、alpha 16、dropout 0.05，AdamW 2e-4，微批 1 累积 8，单轮 360 步。聊天模板产生 assistant 前缀，目标拼接 JSON 和 im_end，前缀 label=-100，手动一次右移，按样本平均目标 token 损失。超过 768 总长或 96 目标 token 立即失败。贪心解码。先封存 dev 结果和适配器，记录其哈希，再用同一模型和适配器单次运行 final，不依据测试结果选 checkpoint。

```bash
python run.py train runs/dev --model ../model --device cuda
sha256sum runs/dev/adapter/* > runs/dev/adapter.sha256
sha256sum -c runs/dev/adapter.sha256
python run.py final runs/test --model ../model --adapter runs/dev/adapter --device cuda
```

静态权重约 3 GiB，预估总需求 8–16 GiB，建议独占至少 24 GiB 余量。实际峰值待测。训练每步检查 PyTorch 峰值保留显存超过 18 GiB、非有限梯度、异常损失或优化累计超过 90 分钟即退出。该检查不覆盖评估和其他进程，启动方需全程监控，出现资源争用、OOM、运行环境不符立即停止，不自动重试。保留 manifest、loss、adapter、各方法原始输出与分组报告，另记设备、驱动、时间与依赖锁。不得把随机网络结果填入正式对比表。

## Real pretrained CPU pilot (2026-12-22)

In a local CPU environment, the pinned Apache-2.0 Qwen2.5-1.5B-Instruct checkpoint completed one genuine LoRA update (loss 0.003342; 1,089,536 trainable adapter parameters; 56 finite, nonzero LoRA B matrices). Rule, base and adapted outputs each passed one development example. This is a pipeline smoke test, not a held-out performance result. Three unit tests and a tiny random-model resume equivalence check passed. The held-out 432-example evaluation and GPU training remain pending.

See [offline handoff](HANDOFF.md), [CPU evidence](evidence/local-cpu/pilot/), and [pinned Linux dependencies](linux310.lock). The 6.2 GB model/wheel bundle and weights are not in this repository and must not be publicly redistributed without verifying all applicable terms (including NVIDIA CUDA EULA and third-party notices).
