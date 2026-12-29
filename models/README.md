# 本地模型与运行库目录

本目录存放运行时自动下载的模型权重与受管本地推理运行库（不纳入 Git 跟踪，程序升级时自动保留）。

- `asr-managed/<commit>/` 与 `.asr_active_manifest.json`：新安装或通过界面更新得到的默认 MOSS 语音识别权重（主模型 `MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf` 与音频投影 `mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf`，合计约 1.8 GB）及当前启用清单。同目录下的 `.gguf_sha256_cache.json` 与 `.asr_update_state.json` 用于记录本地校验缓存与「忽略此版」状态。
- `jaykwok-MOSS-Transcribe-Diarize-JA-NSFW-GGUF/`：旧版默认 MOSS 权重目录。若已包含完整的一对旧权重，程序升级后会自动识别并继续使用，不会强制重新下载。
- `tencent-Hy-MT3-7B-GGUF/`：开启国内镜像加速（魔搭社区）或离线手动放置的本地翻译模型目录（如 `Hy-MT3-7B-Q4_K_M.gguf`，约 4.8 GB），程序启动与翻译时自动优先识别。
- `hub/` 与 `xet/`：Hugging Face 下载缓存（含本地翻译模型 `Hy-MT3-7B-Q4_K_M.gguf`，约 4.8 GB）。删除后下次执行对应阶段会重新下载。
- `tessdata/`：扫描版 PDF 使用的日文 OCR 模型 `jpn.traineddata` 与 `jpn_vert.traineddata`，需自行下载，见 [FORK.md](../FORK.md#pdf-与日文-ocr)。
- `runtime/llama-cpp/`：受管官方 Windows x64 `llama.cpp`（`b12977`）运行库，按本机显卡自动部署（NVIDIA 显卡为 CUDA 13.5 及配套 `cudart` DLL，约 630 MB；AMD 与 Intel Arc 显卡为 Vulkan 运行库，约 37 MB），由 MOSS 语音识别与本地 `llama-server` 翻译共用。

如需释放旧版本权重、已切换掉的其他仓库或同仓库旧量化权重文件，可在控制台右上角 **存储与清理 → 其他可清理内容 → 未使用的模型权重**（或命令行 `storage summary` / `storage clean --yes`）中逐项勾选清理；程序以当前 `config/config.json` 实际配置的现役权重为准，自动保护现役权重（含分片 GGUF）、推理运行库、`models/` 下自定义平铺目录及含非模型文件的目录。
