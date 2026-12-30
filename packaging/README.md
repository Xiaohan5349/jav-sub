# Windows 发布包构建说明

`jav-sub` 通过 `packaging/build_setup.ps1` 构建 Windows x64 ZIP 安装包（`jav-sub-windows-x64.zip`，大小主要取决于所用的 FFmpeg）。文件名沿用上游，内容是本仓库的程序。

打包需要 `uv` 和 FFmpeg，并先在仓库根目录运行 `uv sync --frozen`。

## CI 与发版检查

GitHub Actions 的 `Windows checks` 工作流在每次推送 `main`、提交 PR 或手动触发时运行，依次检查锁定依赖（`uv sync --locked`）、MOSS GGML C 结构体 ABI、`ruff`、前端 JS 与 PowerShell 语法、`jav-sub.exe` 冒烟构建以及回归测试。

正式发版前，需先确认对应提交的 `Windows checks` 全部通过，再在干净工作区下使用 `-RequireClean` 构建，确保 `release-manifest.json` 中的 `dirty` 为 `false` 且 `commit` 与 `HEAD` 一致。

## 构建发布包

```powershell
powershell -ExecutionPolicy Bypass -File packaging/build_setup.ps1 -Clean -RequireClean
```

自己使用时可以去掉 `-RequireClean`，有未提交改动也能打包。

FFmpeg 由 Scoop 安装时，脚本默认找到的是很小的转发程序，打进包里不能用，需要指定真正的文件：

```powershell
$ff = "$env:USERPROFILE\scoop\apps\ffmpeg\current\bin"
powershell -ExecutionPolicy Bypass -File packaging/build_setup.ps1 -Clean -FfmpegExe "$ff\ffmpeg.exe" -FfprobeExe "$ff\ffprobe.exe"
```

构建产物输出在 `dist/release-assets/release-<时间戳>-<编号>/` 目录下，包含 5 个文件（发版时需一并上传至 GitHub Release）：

- `jav-sub-windows-x64.zip`（完整安装包，供首次安装及回退）
- `jav-sub-windows-x64.zip.sha256`
- `jav-sub-update.zip`（轻量更新包，不含 `bin/`，供本机 FFmpeg 一致的在线升级）
- `jav-sub-update.zip.sha256`
- `release-manifest.json`

### 压缩包目录结构

`jav-sub-windows-x64.zip` 解压后顶层为 `jav-sub/`，包含：

- `jav-sub.exe`：由 `packaging/jav-sub-setup.spec` 编译的纯标准库无黑窗 GUI 启动器与升级器（首次安装或出错时按需弹出控制台）
- `jav-sub-cli.cmd`：命令行与双击自检抢救入口（`--doctor`、`--update`、`run` 等）
- `bin/`：随包内置的 `ffmpeg.exe` 与 `ffprobe.exe`（及配套 DLL）
- `launcher.py`、`pyproject.toml`、`uv.lock`、`src/`：应用源码与锁定依赖清单
- `README.txt`：随包附带的使用说明（来自 `packaging/setup-readme.txt`）
- `release-files.json`：发版文件索引，升级时用于将旧版废弃程序文件移至 `tmp/upgrade-leftovers/`

Python 运行环境（约 75 MB 锁定 `.venv`）、Windows x64 `llama.cpp`（`b12977`）推理运行库（`models/runtime/llama-cpp/`，NVIDIA 为 CUDA 13.5 + `cudart`，旧款 N 卡 / AMD / Intel Arc 为 Vulkan）及 GGUF 模型权重（`MOSS-Transcribe-Diarize-JA-NSFW-BF16`、`Hy-MT3-7B-Q4_K_M`）均在用户本机按需下载，并在升级时自动保留。

### 常用构建参数

- `-Clean`：构建前清理 PyInstaller 分析缓存
- `-RequireClean`：工作区存在未提交改动时中止构建
- `-SkipArchive`：仅组装并校验 `dist/setup-payload/jav-sub`，不生成 ZIP
- `-BundleUv`：将 `uv.exe` 一并打入发布包
- `-FfmpegExe` / `-FfprobeExe`：当本机存在多个 FFmpeg 时显式指定可执行文件路径

> 为兼容 Windows PowerShell 5.1，`packaging/build_setup.ps1` 须保持纯 ASCII 字符。

## 校验已解压目录

```powershell
$env:PYTHONIOENCODING = "utf-8"
uv run --no-sync python packaging/record_release_manifest.py --dist dist/setup-payload/jav-sub --verify dist/release-assets/release-<时间戳>-<编号>/release-manifest.json
```
