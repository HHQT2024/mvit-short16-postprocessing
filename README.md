# MViT short16 手术阶段识别

使用正式 epoch 39 权重识别九个阶段。这个包提供模型命令行入口和两种后处理。

| 方式 | 输入 | 行为 |
| --- | --- | --- |
| 在线 HMM（`hmm_forward_hysteresis_3s`） | 本地视频或单路 RTSP | 每条模型结果到达后更新前向概率。候选持续 3 秒后切换。终端逐条输出 JSONL |
| 离线流程 HSMM（`offline_workflow_hsmm`） | 包含完整阶段流程的单例本地视频 | 整例视频预测完毕后，按冻结的 11 状态流程一次解码并输出 JSONL |

## Windows 环境

使用 Windows x64、64 位 Python 3.10 和支持 CUDA 12.8 的 NVIDIA 驱动。安装脚本固定 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128 和运行依赖。首次安装需要联网。

从 [v1.0.0 Release](https://github.com/HHQT2024/mvit-short16-postprocessing/releases/tag/v1.0.0) 下载并解压 `mvit-short16-postprocessing-v1.0.0-windows.zip`。解压后权重位于 `weights/checkpoint-best.pth`，运行时校验 SHA-256。

在解压目录的 PowerShell 中执行下面命令。

```powershell
.\install-windows.cmd
```

如果本机没有 `py` 命令，可以先将 `MVIT_PYTHON` 环境变量设为现有 64 位 Python 3.10 的 `python.exe` 路径。

## 运行

使用在线后处理读取本地视频，每条结果同时打印到终端并写入文件。

```powershell
.\.venv\Scripts\python.exe -m mvit_short16 online --video .\case.mp4 --output .\online.jsonl
```

接入 RTSP 时，程序会提示输入流地址。也可由调用方设置环境变量 `MVIT_RTSP_URL`。

```powershell
.\.venv\Scripts\python.exe -m mvit_short16 online --rtsp --output .\live.jsonl
```

在线命令可用 `--max-predictions 5` 做短测，按 `Ctrl+C` 停止。模型按 1 fps 取帧，攒够 16 帧后开始输出。结果时间指窗口中的目标帧时间，离窗口末帧约 7 秒。RTSP 断开后重新执行命令以建立新窗口。

对包含术前空闲到术后空闲完整流程的单例视频，运行离线后处理。

```powershell
.\.venv\Scripts\python.exe -m mvit_short16 offline --video .\complete-case.mp4 --complete-workflow --output .\offline.jsonl
```

离线流程会强制经过全部 11 个状态，包括前后各一次空闲和两次转运。短片段、缺少阶段的录像和循环流应使用在线模式。输出含目标帧时间、原始阶段、后处理阶段、阶段起始时间和九类概率。阶段置信度取该阶段在模型原始输出中的概率。

## 代码来源

模型结构、预处理、中心窗口和短期记忆来自术观项目的 short16 运行时。在线后处理使用 JST 的阶段转移矩阵及 3 秒确认规则。离线解码器和冻结配置来自 [phase9-surgformer-hta](https://github.com/HHQT2024/phase9-surgformer-hta/tree/main/short16)。随附上游模型代码许可。

## 本机验收

在 Windows 10 x64、Python 3.10.22、NVIDIA RTX A1000 和驱动 572.83 上，使用独立虚拟环境完成依赖检查并加载正式 epoch 39 权重。

- 在线模式接入 OR10 循环流，终端及 JSONL 均输出 5 条结果，平均间隔 0.97 秒。
- 离线模式对 30 秒合成 MP4 跑完整入口并生成 15 条结果。合成视频用于检查程序链路。
- 离线解码另用 6 例历史预测复算，48,126 个有效采样点的混淆矩阵与归档完全一致。
