# MViT short16 在线手术阶段识别

**[一次下载完整 ZIP（含 epoch 39 权重）](https://github.com/HHQT2024/mvit-short16-postprocessing/archive/refs/tags/v1.1.0.zip)**

解压整个 ZIP，保留 `weights/checkpoint-best.pth`（449,894,038 字节）。无需另下模型或安装 Git LFS。程序加载前会校验 SHA-256。

支持本地视频和单路 RTSP。模型识别九个阶段，每秒采样一次。在线 HMM 逐条更新前向概率，候选阶段持续 3 秒后才切换。终端逐条输出 JSONL，包含目标帧时间、原始阶段、后处理阶段、阶段起始时间和九类概率。阶段置信度取该阶段在模型原始输出中的概率。

## Windows 环境

使用 Windows x64、64 位 Python 3.10 和支持 CUDA 12.8 的 NVIDIA 驱动。安装脚本固定 PyTorch 2.10.0+cu128、torchvision 0.25.0+cu128 和运行依赖。首次安装需要联网。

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

## 代码来源

模型结构、预处理、中心窗口和短期记忆来自术观项目的 short16 运行时。在线后处理使用 JST 的阶段转移矩阵及 3 秒确认规则。随附上游模型代码许可。
