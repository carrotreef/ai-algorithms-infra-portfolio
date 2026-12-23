# A100 离线交接 · CPython 3.10.12 / Linux x86_64

本次采用 linux310.lock，替代 README 里 Python 3.12 的候选安装步骤。获授权的准备目录下 model、REVISION、wheels310、wheels.json、gpu.lock、tool-sft 和 SHA256SUMS 构成交接范围。仅传输经授权且许可允许的清单内文件；不得将 model、wheels 或 bundle 公开再分发。CUDA/NVIDIA 组件按各自 EULA 管理。不要传 Windows 虚拟环境、缓存、试验输出、临时下载或整个工作目录。

[Qwen 官方 ModelScope](https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct) 提交 3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34。Apache-2.0，保留 LICENSE、模型卡。model-files.json 记录按该提交复核的十个文件和各自最后修改版本。合成数据沿用原许可及冻结摘要。获准联网的 Windows 工作环境 可在交接根目录以 Python 3.12 和 pip 运行 python tool-sft/stage310.py。该脚本按 PyPI JSON 的文件 SHA-256 核验公开镜像下载，提取 wheel 许可证字段，按 Linux 目标检查 Requires-Dist。使用各第三方包时以包内许可为准。固定版本和哈希以 linux310.lock 为准，重建后比对。

实际验证了 41 个 wheel 的哈希、依赖闭包及离线 pip --dry-run --no-deps 的目标平台标签。torch 2.6.0、CUDA runtime 12.4.127、transformers 4.51.3、peft 0.15.2。尚未在目标 Linux 导入或验证驱动。预留磁盘 25 GiB、主存 16 GiB、单卡空闲显存至少 24 GiB。预估显存 8–16 GiB。实际峰值见 loss.jsonl。

## 唯一启动方操作

须先确认资源使用权限、调度规则与设备归属，获配单卡连续两次空闲。禁止通过手动覆盖调度器分配抢占资源。任何条件未满足均不得启动。以下命令供批准后在隔离目录使用。先比对另行交接的清单摘要，且确认驱动支持 CUDA 12.4、可用 venv 与 ensurepip。

```bash
set -euo pipefail
sha256sum SHA256SUMS
sha256sum -c SHA256SUMS
cmp gpu.lock tool-sft/linux310.lock
python3.10 -m venv .isolated
source .isolated/bin/activate
export PIP_NO_INDEX=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
python -m pip install --no-index --find-links wheels310 --require-hashes -r gpu.lock
python -m pip check
cd tool-sft
python tasks.py
CUDA_VISIBLE_DEVICES="" python -m unittest -v
test -n "${CUDA_VISIBLE_DEVICES:-}"
python -c 'import torch; assert torch.cuda.device_count()==1 and "A100" in torch.cuda.get_device_name() and torch.cuda.is_bf16_supported() and torch.cuda.mem_get_info()[0]>=24*2**30'
timeout -k 30s 120m python run.py train runs/dev --device cuda --model ../model
python verify.py runs/dev
sha256sum runs/dev/adapter/* > runs/dev/adapter.sha256
```

训练上限 360 步，优化累计超 90 分钟、峰值保留显存超过 18 GiB、损失异常或非有限梯度退出。外层 timeout 覆盖评估。若资源争用、OOM、任务归属异常，立即在前台 Ctrl+C 或按获授权的调度器取消本人作业，不自动重启。仅使用自己生成且摘要已核对的完整 step-*.pt。每 30 步原子落盘，含适配器参数、AdamW、CPU/CUDA RNG、步数和累计时间。续训重建固定顺序并跳过完成步数，在新目录重跑基座开发评测。保留各段日志。示例限定恰好有第 120 步断点，恢复前重新履行分配确认。

```bash
timeout -k 30s 120m python run.py train runs/recovery --device cuda --model ../model --resume runs/dev/step-0120.pt
python verify.py runs/recovery
```

封存开发结果与选定适配器后仅评一次 test。若使用恢复目录，先按上文生成对应 adapter.sha256 并将下文 dev 改为 recovery。验收检查三种方法的原始预测、指标、逐场景与领域报告一致性。无提升或风险上升也要如实记录。

```bash
sha256sum -c runs/dev/adapter.sha256
timeout -k 30s 90m python run.py final runs/test --device cuda --model ../model --adapter runs/dev/adapter
python verify.py runs/test
```

CPU 功能复现用 python run.py smoke runs/full 和 python run.py smoke runs/resume --resume runs/full/step-0003.pt。真实权重小试用 python run.py pilot runs/pilot --model ../model，仅两条训练样本、一次更新和一条开发样本，禁止据此宣称性能提升。

## CPU 验收记录

真实预训练权重在 CPU 上完成一次更新，loss 0.00334193，梯度范数 0.141059。适配器含 1,089,536 个参数，56 个 LoRA B 矩阵均非零且有限。规则、基座和适配器在同一条开发样本均为 1/1，不能估计提升。随机网络从第 3 步恢复与连续训练的末三步损失及适配器哈希完全一致。证据目录只保存日志、依赖锁和摘要，完整本地产物保留在 runs。证据 identity 记录的是执行当时的源码哈希，验收后新增 final 入口保护，已实测拒绝 pilot，未执行测试集推理。正式 final 要求同一训练目录保留 step-0360.pt、原始开发报告和按上文生成的 adapter.sha256。

目标离线环境如使用 offline310.tar，先比对独立留存的归档 SHA-256，在空目录解包后遵循上文命令。额外预留归档占用，建议可用磁盘 35 GiB。单张 A100 的开发评测及训练粗估 15–60 分钟，最终测试另预留 10–45 分钟，未经目标设备实测。以实际吞吐更新预估，不超出分配时限。
