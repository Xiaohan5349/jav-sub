# 本地自动化与 API 对接

[返回使用说明](../README.md) · [进阶设置与排错](ADVANCED.md) · [运行入口与边界](#运行入口与边界) · [无头命令行（CLI）](#无头命令行cli) · [本地 HTTP 接口](#本地-http-接口) · [SSE 事件流与断线恢复](#sse-事件流与断线恢复) · [结构化字幕读取接口](#结构化字幕读取接口) · [最小接入示例](#最小接入示例) · [错误码与兼容约定](#错误码与兼容约定)

本文面向需要通过脚本、下载器、媒体库工具或外部字幕编辑器对接 `jav-sub` 的用户与开发者。`jav-sub` 负责字幕识别、翻译与导出，外部工具可通过无头命令行或本机 HTTP / SSE 接口提交任务、监听进度并读取经过校验的结构化双语字幕。

---

## 运行入口与边界

### 三种常用启动方式

```powershell
# 1. 桌面控制台应用（默认）
.\jav-sub.exe

# 2. 一次性无头批处理（适合脚本 / 定时任务）
.\jav-sub-cli.cmd run sample-a.mp4 --mode bilingual --json

# 3. 常驻本地 HTTP + SSE 服务，不打开桌面窗口（适合外部工作台长期对接）
.\jav-sub-cli.cmd --no-window
```

> 从源码目录运行时，可将 `.\jav-sub-cli.cmd` 替换为 `uv run --no-sync python launcher.py`（例如 `uv run --no-sync python launcher.py --no-window`）。

### 端口与访问安全

- **仅监听本机回环地址**：HTTP 服务仅绑定 `127.0.0.1`，不向局域网或公网暴露。服务端会校验 `Host` 为本机地址（`127.0.0.1` / `localhost` / `::1`），并拒绝跨站 `Origin` 与 `Sec-Fetch-Site` 请求；常规本机脚本或桌面客户端直接发起请求即可。
- **动态端口发现**：默认首选端口为 `2233`（可通过 `config/config.json` 或进程环境变量 `JAV_SUB_PORT` 指定）。若首选端口被占用，程序会顺延探测至 `首选端口 + 39`，仍被占用时由系统分配空闲端口。服务就绪后会在标准输出打印实际监听地址：
  ```text
  SubSakura 已启动: http://127.0.0.1:2233
  ```
  外部程序通过管道拉起 `.\jav-sub-cli.cmd --no-window`（或直接调用 `jav-sub.exe --no-window`）时，建议解析该行获取实际地址，而不是写死 `2233`。
- **无窗口启动说明**：正常已就绪环境下 `--no-window` 不会打开桌面主窗口；但首次安装依赖或执行 `--reinstall` / `--doctor` 修复环境时仍可能拉起控制台输出进度（可配合 `--yes` 跳过交互确认）。

### CLI 与 HTTP 服务的进程边界

无头 CLI（`run`）与 Web 服务（`--no-window` 或桌面端）虽然共享同一个 SQLite 任务状态库（`cache/web/state.db`），但各自维护独立的进程内事件总线（`EventBus`）。**通过 CLI 提交的任务不会实时推送到另一个运行中的 Web 服务的 SSE 流**。

推荐按场景二选一，避免混用：

- **一次性批处理 / 流水线脚本**：使用 `CLI + --json`（JSONL 事件流）。
- **常驻外部工作台 / 媒体管理工具**：使用 `HTTP 提交任务 + SSE 监听 + HTTP 读取字幕`。

---

## 无头命令行（CLI）

无头 CLI 提供 `run`、`doctor`、`config`、`jobs`、`models`、`storage` 六组子命令，全部支持 `--json` 结构化输出，便于脚本或 AI Agent 直接发现参数、预演路径、流式监控并消费字幕结果。

### Agent / 自动化最小工作流

1. `doctor --json`：检查 FFmpeg、独立显卡与配置是否就绪。
2. `config schema --json`：枚举全部可用配置键、类型、取值范围与默认值（无需硬编码配置表）。
3. `models status --json` / `models prepare --json`：检查并按需预下载运行库、语音识别模型与本地翻译模型。
4. `run <视频/音频或目录> --dry-run --json`：预演目录展开、输出路径、冲突策略与单次覆盖参数，确认无误后去掉 `--dry-run` 正式执行。
5. `jobs subtitles <job_id> --json`：读取已完成任务经 SHA-256 校验的结构化双语字幕（与 `GET /api/jobs/{job_id}/subtitles` 返回完全一致的 `schema_version: 1` 格式）。
6. `jobs reexport` / `jobs mux` / `jobs retranslate`：基于内部归档零显卡重新排版导出 SRT、无损封装 MKV 软字幕，或跳过识别按新参数重译。

### `run`：批处理音视频、目录、字幕与文本

```powershell
# 生成字幕（支持单个/多个视频或音频、目录自动展开或已有 .srt）
# --mode: zh | bilingual | ja_only（默认 zh）
# --on-exists: overwrite | skip | rename（已有文件默认自动编号另存）
.\jav-sub-cli.cmd run sample-a.mp4 --mode bilingual --on-exists skip --json

# 递归扫描目录中全部音视频，预演执行计划后再正式运行
# 支持 --set AUDIO_PREFETCH_CONCURRENCY=2 叠加云盘/NAS 预取；多卡主机默认按统一 FIFO 队列并行执行，可用 --set GPU_MAX_WORKERS=1 限制单卡；大量连续非对白影片可用 --set ASR_DEGRADED_TOLERANCE=relaxed 放宽异常空段容错
.\jav-sub-cli.cmd run D:\media\batch --recursive --output-dir D:\subs --dry-run --json
.\jav-sub-cli.cmd run D:\media\batch --recursive --output-dir D:\subs --on-exists skip --json

# 单文件指定精确输出路径，并附带单次覆盖参数（不改写 config/config.json）
.\jav-sub-cli.cmd run sample-a.mp4 --output D:\subs\sample-a.zh.srt `
  --style "自然口语" --glossary-file D:\subs\terms.txt --strip-punctuation --json

# 识别并翻译其他语言视频（可按需单次切换原版 MOSS 等任意兼容 GGUF 模型）
.\jav-sub-cli.cmd run sample-b.mp4 --source-lang en --target-lang 简体中文 `
  --asr-repo OpenMOSS-Team/MOSS-Transcribe-Diarize-GGUF `
  --asr-model MOSS-Transcribe-Diarize-BF16.gguf `
  --asr-mmproj mmproj-MOSS-Transcribe-Diarize-BF16.gguf --json

# 直接翻译已有日文 SRT（自动跳过语音识别，不会覆盖原文件）
.\jav-sub-cli.cmd run sample-b.ja.srt --mode zh --json

# 翻译文档，指定 JSON 字段、CSV 列或 PDF 识别方式
.\jav-sub-cli.cmd run script.json --json-fields "text,message" --json
.\jav-sub-cli.cmd run lines.csv --csv-columns "#2" --json
.\jav-sub-cli.cmd run book.pdf --mode bilingual --pdf-ocr vertical --json
```

`run` 常用单次覆盖参数（均仅对本次任务生效，不会写入 `config/config.json`）：

| 参数 | 作用 |
| --- | --- |
| `--recursive` / `-r` | 输入路径为目录时递归扫描子目录中的视频文件（CLI 的目录扫描只收集视频，字幕和文档请直接传文件路径） |
| `--output <路径>` | 单文件模式下的精确目标路径（支持源字幕或文本后缀，视频和字幕也可指定 `.srt`，不可与 `--output-dir` 同用，禁止覆盖源文件或写入 `outputs/` 内部归档目录） |
| `--json-fields <字段>` | 逗号分隔的 JSON 字段名，`*` 表示所有字符串值，默认识别常见正文名里的日文 |
| `--csv-columns <列>` | 逗号分隔的 CSV 表头列名，无表头时用 `#1,#2` 等列号，默认识别常见正文名里的日文 |
| `--pdf-ocr auto\|vertical\|horizontal\|off` | PDF 识别方式，默认 `auto` 为文字优先、扫描页自动 OCR。需要[日文 OCR 模型](../FORK.md#pdf-与日文-ocr) |
| `--output-dir <目录>` | 批量输出目录（默认保存到源文件同目录，禁止指向 `outputs/` 内部归档目录） |
| `--dry-run` | 仅输出展开后的输入、目标路径、冲突检查与脱敏后的生效参数，不执行推理。JSON、CSV 会实际读取以校验字段和列，PDF 只检查 OCR 模型是否存在。每个文档的 `items` 含 `document_options`，以及 `text_count` 或 `missing_ocr_models`，出错时有 `error_code`、`error`，此时 `ok` 为 `false`、退出码为 2。没有对应文件的选项列在 `warnings` |
| `--backend llamacpp\|openai` | 覆盖翻译后端 |
| `--source-lang <语言>`（别名 `--asr-lang`） | 指定源语音语言（如 `ja` / `en` / `ru` / `ko` / `auto`），同步影响多音轨选择、ASR 提示词与翻译提示词；留空默认按日语优化 |
| `--target-lang <语言>` | 覆盖目标翻译语言 |
| `--max-workers <并发数>` | 覆盖 API 并发请求数 |
| `--asr-repo` / `--asr-model` / `--asr-mmproj` | 单次覆盖 ASR 仓库、主模型文件名或本地 GGUF 路径与音频投影 |
| `--asr-prompt <文本>` / `--hotwords <文本>` | 单次覆盖 ASR 提示词或热词提示 |
| `--model <模型名或路径>` | 单次覆盖翻译模型（API 对应 `LLM_MODEL_NAME`，本地对应 `LOCAL_TRANSLATION_MODEL_FILE` 或 `LOCAL_TRANSLATION_GGUF_PATH`） |
| `--style <文本>` | 单次覆盖翻译风格指令 |
| `--glossary <文本>` / `--glossary-file <路径>` | 单次传入或从 UTF-8 文件加载词汇表 |
| `--filter-vocalisations` / `--no-filter-vocalisations` | 单次开启或关闭过滤语气词 |
| `--strip-punctuation` / `--no-strip-punctuation` | 单次开启或关闭导出 SRT 去除标点（空格替代） |
| `--set KEY=VALUE`（可重复） | 单次覆盖 `config schema` 中任意配置项 |

### `doctor` 与 `config`：诊断与配置管理

```powershell
# 环境、GPU（CUDA / Vulkan）、FFmpeg 与模型就绪状态自检
.\jav-sub-cli.cmd doctor --json

# 查询全部配置项的机器可读 Schema（类型、默认值、范围、枚举、是否敏感）
.\jav-sub-cli.cmd config schema --json

# 查看、校验、修改、重置或测试代理配置
.\jav-sub-cli.cmd config show --json
.\jav-sub-cli.cmd config validate --json
.\jav-sub-cli.cmd config set TARGET_LANG=繁體中文 SUBTITLE_STRIP_PUNCTUATION=1 --json
.\jav-sub-cli.cmd config reset ASR_SOURCE_LANG TRANSLATION_STYLE --json
.\jav-sub-cli.cmd config test-proxy --protocol http --host 127.0.0.1 --port 7890 --json
.\jav-sub-cli.cmd config test-proxy --protocol http --host 127.0.0.1 --port 7890 --save --json
```

### `jobs`：查询任务、读取结构化字幕、重导出、重试与删除

```powershell
# 列出历史与队列任务（支持按状态筛选与条数限制）
.\jav-sub-cli.cmd jobs list --status done,failed --limit 20 --json

# 查看单个任务详情
.\jav-sub-cli.cmd jobs show <job_id> --json

# 读取已完成任务经 SHA-256 校验的结构化双语字幕（schema_version: 1）
.\jav-sub-cli.cmd jobs subtitles <job_id> --json

# 基于内部归档重新排版并导出 SRT（无需 GPU，默认自动编号另存）
.\jav-sub-cli.cmd jobs reexport <job_id> --mode bilingual --strip-punctuation --output D:\subs\sample-a.bi.srt --json

# 基于内部归档无损封装 MKV 软字幕（音视频零重编码，不覆盖原视频；支持 zh / bilingual / ja_only / dual 译文+原文双轨）
.\jav-sub-cli.cmd jobs mux <job_id> --mode dual --json
.\jav-sub-cli.cmd jobs mux <job_id> --mode zh --output-dir D:\mkv --dry-run --json

# 跳过语音识别，按新参数重新翻译已有归档（自动继承归档源语言，未传 --on-exists 时自动编号另存）
.\jav-sub-cli.cmd jobs retranslate <job_id> --mode zh --target-lang English --json

# 重试默认沿用入队快照。指定后端、目标语言或模型等覆盖参数时，使用当前设置与指定参数。导出失败直接复用归档。
# 重试保留原队列顺序。--failed 批量处理失败和导出失败任务，--mode 切换输出模式（导出失败不能切换）。
.\jav-sub-cli.cmd jobs retry <job_id> --dry-run --json
.\jav-sub-cli.cmd jobs retry <job_id> --json
.\jav-sub-cli.cmd jobs retry <job_id> --mode ja_only --dry-run --json
.\jav-sub-cli.cmd jobs retry <job_id> --mode ja_only --json
.\jav-sub-cli.cmd jobs retry --failed --dry-run --json
.\jav-sub-cli.cmd jobs retry --failed --json

# 删除单条已结束任务记录，或批量清除全部已结束任务记录（不删除已导出字幕与内部归档）
.\jav-sub-cli.cmd jobs delete <job_id> --json
.\jav-sub-cli.cmd jobs delete --finished --json
```

### `models` 与 `storage`：模型管理、API 探针与安全清理

```powershell
# 查看运行库、ASR 与本地翻译模型就绪状态
.\jav-sub-cli.cmd models status --json

# 显式预下载并校验运行库与模型（支持 --backend、--ja-only、--runtime-only 与 --set 临时指定自定义模型、GPU_BACKEND 或 CN_MIRROR_ENABLED=1）
.\jav-sub-cli.cmd models prepare --json
# 仅准备并自检本地推理运行库（不下载或加载语音识别与翻译模型，便于排查显卡驱动与 CUDA/Vulkan）
.\jav-sub-cli.cmd models prepare --runtime-only --json

# 拉取当前配置的 OpenAI 兼容 API 端点可用模型列表（支持 --base-url 与 --set 单次覆盖）
.\jav-sub-cli.cmd models list-api --json

# 检查 HuggingFace 最新默认语音识别模型权重与本地差异（只读）
.\jav-sub-cli.cmd models check --json

# 下载、校验并切换默认语音识别模型至最新版本（或加 --bundled 对齐内置推荐版；支持 --dry-run）
.\jav-sub-cli.cmd models update --dry-run --json
.\jav-sub-cli.cmd models update --json

# 扫描各存储分类与未在 config/config.json 中启用的模型缓存占用
.\jav-sub-cli.cmd storage summary --json

# 安全清理（必须显式传入 --yes；全程持有跨进程维护锁，阻止并发清理、配置修改或冲突实例）
.\jav-sub-cli.cmd storage clean --recommended --yes --json
.\jav-sub-cli.cmd storage clean --categories temp_and_uv,old_logs --model-items hub:owner/repo:<rev> --yes --json
```

### `--json` 输出、错误信封与退出码

- **流式 JSONL 命令**（`run`、`jobs retranslate`、`jobs retry`、`models prepare`、`models update`，不含 `--dry-run`）：每行输出一条 UTF-8 JSON 事件（`log` / `job` / `progress` 等），结束时输出一条 `kind: "summary"` 汇总记录；若前置校验或执行中断，输出 `{"kind": "error", "ok": false, "code": "...", "message": "..."}`。
- **单对象 JSON 命令**（`doctor`、`config`、`jobs list/show/subtitles/reexport/mux/delete`、`models status/list-api/check`、`storage` 以及 `--dry-run`）：输出单个 UTF-8 JSON 对象；参数解析失败或业务校验失败时同样向标准输出返回 `{"ok": false, "code": "...", "message": "..."}`，便于脚本统一解析。
- 常用退出码：

| 退出码 | 含义 |
| --- | --- |
| `0` | 执行成功（含全部按 `--on-exists skip` 跳过） |
| `2` | 参数错误、未知配置键、任务不存在/未完成、路径冲突、缺少 `--yes`、工作区忙碌或配置文件损坏 |
| `3` | `doctor` 检测到运行环境未就绪 |
| `4` | 任务执行、导出或模型下载失败 |
| `130` | 收到 `SIGINT`（Ctrl+C）取消 |

---

## 本地 HTTP 接口

所有响应均使用 UTF-8 JSON；与任务队列相关的接口会附带状态响应头 `X-Jobs-Epoch`、`X-Jobs-Revision` 与 `Cache-Control: no-store`。

### 接口总览

| 方法与路径 | 说明 |
| --- | --- |
| `GET /api/config` | 获取版本号、`epoch`、`revision`、配置问题与近期日志 |
| `GET /api/settings` | 读取翻译、作品库和代理设置。hymt_work_id 为影视选择，work_id 为 ACG 选择。API Key 仅返回脱敏预览 |
| `POST /api/settings` | 更新界面可写设置。HYMT_WORK_ID 和 SAKURA_WORK_ID 从同一作品库选择，空字符串取消对应选择。作品译名是中文，`TARGET_LANG` 不是中文时任务不使用作品，设置值保留（未知字段返回 `422`，非法值返回 `400`） |
| `POST /api/jobs/preflight` | 预检目标路径是否与已有字幕、本批次或队列冲突 |
| `POST /api/jobs` | 提交视频、字幕或文档任务（支持 `on_exists=overwrite\|skip\|rename`，冲突返回 `409`） |
| `GET /api/jobs` | 获取任务列表、全局暂停状态、`epoch` 与 `revision` |
| `GET /api/jobs/{job_id}` | 查询单个任务详情（已删除返回 `410`，不存在返回 `404`） |
| `GET /api/jobs/{job_id}/subtitles` | 读取已完成任务经 SHA-256 校验的结构化双语字幕（详见下文） |
| `GET /api/jobs/{job_id}/comparison` | 读取当前译文及同源版本，可用 `other_id` 指定 B 版本 |
| `POST /api/jobs/{job_id}/reexport` | 基于内部归档以指定 `mode` / `output_dir` 按任务格式重新导出 |
| `POST /api/jobs/{job_id}/mux` | 基于内部归档启动单槽后台 MKV 软字幕封装（音视频零重编码，支持 `zh` / `bilingual` / `ja_only` / `dual`） |
| `GET /api/mux/status` / `POST /api/mux/cancel` | 查询当前 MKV 封装进度状态或取消进行中的封装 |
| `POST /api/jobs/{job_id}/retranslate` | 基于内部归档跳过识别，按当前翻译设置新建重译任务 |
| `POST /api/jobs/retry-failed` | 默认重试全部失败和导出失败任务。传 `runs`（任务 ID 到运行 ID 的映射）仅重试选中项，可含已取消任务。跳过已变化项，按原队列顺序处理。可选 `mode`、`use_current_settings` 同下 |
| `POST /api/jobs/{job_id}/retry` | 默认沿用入队快照与队列顺序。`use_current_settings: true` 改用当前设置，导出失败始终复用归档。`mode` 可选 `zh`、`bilingual`、`ja_only`。从仅原文切回翻译时沿用识别设置，按当前配置新建翻译快照 |
| `POST /api/jobs/{job_id}/move-next` | 将排队中或已暂停的任务提前到队首 |
| `POST /api/jobs/pause-all` / `POST /api/jobs/resume-all` | 批量暂停或恢复队列 |
| `DELETE /api/jobs/{job_id}` | 取消进行中/排队中/已暂停任务，或删除已结束任务记录 |
| `DELETE /api/jobs` | 清除全部已结束任务记录 |
| `GET /api/events` | 订阅实时 SSE 事件流（详见下文） |
| `GET /api/gpu-state` | 查询当前 GPU 占用状态与释放情况 |
| `GET /api/storage/summary` / `POST /api/storage/clean` | 查看目录占用或按白名单分类执行后台清理 |

### 提交任务请求示例

`POST /api/jobs`：

```json
{
  "video_paths": ["D:\\media\\sample-a.mp4"],
  "mode": "bilingual",
  "output_dir": "",
  "max_workers": 4,
  "on_exists": "skip"
}
```

预检和提交使用相同的输出参数。可选的 `output_format` 默认为 `source`，保留 ASS、SSA、VTT 原格式。设为 `srt` 时这三种字幕转为 SRT，视频仍导出 SRT，TXT、EPUB、JSON、CSV、PDF 始终保持原格式。`output_subfolder: true` 让每个输入保存到各自源目录下的「译文」子目录，不可同时传非空 `output_dir`。字幕与文本输入仅允许 `zh`、`bilingual`。文档归档使用行序或段落序号作为内部位置，不能当作音视频秒数。

提交文档时还可传以下可选字段，只对相应类型的输入生效，并随任务保存：

- `json_fields`、`csv_columns`：逗号分隔的字段名或列名，默认空字符串，识别常见正文名里含日文的值，跳过网址、资源路径、文件名和带下划线的标识符。JSON 可用 `*`，无表头 CSV 可用 `#1,#2`。最长 1024 个字符。
- `pdf_ocr`：`auto`（默认）、`vertical`、`horizontal`、`off`。

文档内容或字段错误时任务以 `INVALID_DOCUMENT` 失败。扫描页缺少或无法加载 OCR 模型时为 `OCR_MODEL_MISSING`、`OCR_MODEL_INVALID`，OCR 组件无法加载时为 `OCR_UNAVAILABLE`，单页识别出错时为 `OCR_FAILED`。这些失败不写入识别缓存，修复后重试会从该页继续。

提交时省略 `on_exists` 会对磁盘上已有文件自动编号。队列仍检查重复任务和批内路径冲突。显式传 `rename` 可为冲突路径分配新编号。只有显式传 `overwrite` 才允许覆盖已有输出。网页的重新翻译和重新导出始终自动编号。CLI 的 `run`、`jobs retranslate`、`jobs reexport` 同样默认保留已有文件，若脚本需要原地替换，请明确指定 `--on-exists overwrite`。

### 对比两个译文版本

`GET /api/jobs/{job_id}/comparison?other_id={另一任务ID}` 返回 `versions`、`other_id` 和 `rows`。首个版本是当前任务，其余是按创建时间倒序排列的同路径、同原文、同时间轴和说话人的译文归档。省略 `other_id` 默认选择最新的另一个版本。没有可比较的版本时返回空字符串和空行列表。指定不可用或不匹配的版本返回 409。

- 版本字段为 `id`、`model`、`profile`、`style`、`created_at`（秒）、`target_lang`、`output_name`。风格来自任务快照，空字符串为默认，未记录或不适用时为 `null`。
- 每行含原文 `ja`、译文 `a` 与 `b`、`speaker` 和位置。字幕使用 `start`、`end`（秒），文档使用从 1 起算的 `line`（TXT 为行号，其他为段落序号），不适用字段为 `null`。译文来自归档，未应用导出排版。

### 任务对象关键字段

`GET /api/jobs`、`GET /api/jobs/{job_id}` 及 SSE 事件中的 `job` 对象结构一致：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `job_id` | string | 任务唯一标识（同 `id`） |
| `run_id` | string | 当前执行轮次标识；重试时会变化 |
| `generation_id` | string | **字幕归档版本的不透明标识**；尚未生成归档时为空字符串 `""` |
| `status` | string | `queued` / `running` / `cancelling` / `paused` / `done` / `failed` / `cancelled` / `export_failed` |
| `job_kind` | string | `video`（视频识别与翻译）、`srt`（直接翻译已有字幕或文档）、`retranslate`（基于历史归档重译） |
| `video_path` | string | 任务输入文件绝对路径（当 `job_kind` 为 `srt` 时仍沿用该字段名指向源字幕或文本文件） |
| `output_path` | string | 实际导出或计划导出的目标文件路径 |
| `mode` | string | `zh` / `bilingual` / `ja_only` |
| `target_lang` | string | 目标语言名称（如 `简体中文`） |
| `progress` | number | 当前总进度百分比（`0.0`–`100.0`） |
| `subtitle_cue_count` | integer \| null | 导出字幕条数 |
| `archive_available` | boolean | 内部双语归档当前是否可用于读取、重导出或重译 |
| `archive_has_translation` | boolean | 内部归档是否包含译文 |
| `asr_degraded_count` | integer | 归档记录中未完全恢复的语音识别异常区间总数；含部分补入，旧归档若无汇总则从双语归档读取并缓存 |
| `review_count` | integer | 复核清单总数，包含异常区间和重复、时长、长空档等独立提示 |
| `asr_degraded_empty_count` | integer | 上述异常区间中未产出有效字幕的数量；Web 任务卡片据此仅在异常任务上显示降级徽标，点开可查看区间时间轴并复制清单 |
| `error_code` / `error` | string | 失败时的错误码与说明 |

> **关于 `generation_id` 与判重约定**
>
> - 当任务仅在导出目标目录失败（`export_failed`）并点击重试时，系统会分配新的 `run_id`，但直接复用原有的字幕归档，因此 `generation_id` 保持不变。
> - 外部工具应使用 **`(job_id, generation_id)`** 作为联合判重依据，避免重复归档或重复导入。
> - 请将 `generation_id` 视为**不透明字符串**，仅用于比较与判重，切勿解析其命名格式或据此拼接 `outputs/` 内部文件路径。

---

## SSE 事件流与断线恢复

连接 `GET /api/events` 后，服务端以标准 `text/event-stream` 推送 UTF-8 JSON 数据帧（每 15 秒空闲时发送 `: keepalive` 注释心跳）。

### 事件类型

1. **首帧快照（`kind: "init"`）**：连接建立后立刻推送当前全量任务列表与状态，包含 `epoch`、`revision`、`jobs`、`pausing`、`gpu` 等字段。
2. **任务变更事件（`kind: "job"`）**：
   - 阶段进度更新：包含 `job_id`、`run_id`、`stage`、`label`、`percent`、`done`、`total`、`revision`。
   - 提交、开始、终态（`done` / `failed` / `cancelled` / `export_failed`）、重试或取消时，额外携带完整 `job` 对象：
     ```json
     {
       "kind": "job",
       "job_id": "a1b2c3d4",
       "run_id": "e5f60718",
       "stage": "done",
       "percent": 100.0,
       "revision": 42,
       "epoch": 3,
       "job": {
         "job_id": "a1b2c3d4",
         "run_id": "e5f60718",
         "generation_id": "gen-e5f60718",
         "status": "done",
         "video_path": "D:\\media\\sample-a.mp4",
         "output_path": "D:\\media\\sample-a.srt",
         "mode": "bilingual",
         "archive_available": true
       }
     }
     ```
   - 任务删除时携带 `"stage": "deleted"` 与 `"deleted": true`。
   - 队列重排 / 批量提交 / 批量暂停恢复 / 批量重试失败 / 清除已结束时推送 `stage: "reordered" | "submitted_batch" | "paused_all" | "resumed_all" | "retried_failed" | "cleared_finished"`（不附带单个 `job`，客户端可按需调用 `GET /api/jobs` 同步）。
3. **其他事件**：`kind: "log"`（实时日志）、`kind: "gpu"`、`kind: "mux"`（MKV 无损软字幕封装进度与结果）、`kind: "update"`、`kind: "model_update"`、`kind: "storage"`。

### 断线恢复与防丢事件做法

单个 SSE 订阅者在服务端的内存队列上限为 **256 条**；若客户端处理过慢导致队列满，或网络/进程发生短暂中断，旧事件会被丢弃。

因此外部程序应遵循以下消费模式：

1. **首连与每次重连时**：遍历首帧 `kind: "init"` 中的 `jobs` 数组，筛出 `status == "done"` 且 `archive_available == true` 的任务。
2. **实时运行中**：监听 `kind: "job"` 且 `job.status == "done"`、`job.archive_available == true` 的事件。
3. **统一去重**：将 `(job.job_id, job.generation_id)` 记录到本地已处理集合；遇到未处理组合再调用 `GET /api/jobs/{job_id}/subtitles` 读取字幕。对于长期运行的常驻客户端，也可按需低频调用 `GET /api/jobs` 做兜底对账。

---

## 结构化字幕读取接口

```http
GET /api/jobs/{job_id}/subtitles
```

读取已完成任务对应的内部双语归档（底层执行完整 SHA-256 清单校验），无需外部工具自行解析 `outputs/` 目录结构。

### 成功响应示例（HTTP 200）

```json
{
  "schema_version": 1,
  "job_id": "a1b2c3d4",
  "run_id": "e5f60718",
  "generation_id": "gen-e5f60718",
  "job_kind": "video",
  "video_path": "D:\\media\\sample-a.mp4",
  "output_path": "D:\\media\\sample-a.srt",
  "mode": "bilingual",
  "target_lang": "简体中文",
  "has_translation": true,
  "asr_degraded": false,
  "asr_degraded_ranges": [],
  "review_ranges": [],
  "cue_count": 2,
  "exported_cue_count": 2,
  "cues": [
    {
      "id": 0,
      "start": 1.25,
      "end": 3.68,
      "speaker": "S01",
      "ja": "傘を持っていってください。",
      "translation": "请带上雨伞。",
      "exported": true
    },
    {
      "id": 1,
      "start": 4.1,
      "end": 6.4,
      "speaker": "S01",
      "ja": "ありがとうございます。",
      "translation": "非常感谢。",
      "exported": true
    }
  ]
}
```

### 字段约定

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `schema_version` | integer | 响应结构版本号，当前固定为 `1` |
| `job_id` | string | 任务 ID |
| `run_id` | string | 当前任务记录的 `run_id` |
| `generation_id` | string | 字幕产物版本不透明标识，与任务对象中的 `generation_id` 一致 |
| `job_kind` | string | `video` / `srt` / `retranslate` |
| `video_path` | string | 源输入文件路径（与 `/api/jobs` 保持同一字段名） |
| `output_path` | string | 本任务导出的 `.srt` 路径 |
| `mode` | string | 本归档生成时的输出模式（`zh` / `bilingual` / `ja_only`） |
| `target_lang` | string | 目标语言名称 |
| `has_translation` | boolean | 归档中是否包含有效译文 |
| `asr_degraded` | boolean | 是否存在经细分与重试后仍未完全恢复的语音识别异常区间（正常任务或不含该元数据的历史归档返回 `false`） |
| `asr_degraded_ranges` | array | 语音识别异常区间列表，每项包含 `start` / `end`（相对整片起点的秒数）、`reason`（`loop_detected` 或 `truncated_at_cap`）与 `empty`（`true` 表示该区间未产出有效字幕，`false` 表示保留了部分结果但可能不完整）；历史归档未记录该元数据时返回 `[]` 且无法追溯此前的异常；重新翻译时继承。部分补入时附带 `recovered_count`，保留完整区间并设 `empty=false` |
| `review_ranges` | array | 统一复核提示。每项包含 `start`、`end` 及中文 `reason`。容错只计算识别异常空段 |
| `cue_count` | integer | `cues` 数组总条数 |
| `exported_cue_count` | integer | `exported == true` 的条数 |
| `cues[].id` | integer | 当前版本内从 `0` 开始的句子序号 |
| `cues[].start` / `end` | number | 起止时间，单位为**秒**（浮点数） |
| `cues[].speaker` | string | 说话人标签；无标签时为空字符串 `""` |
| `cues[].ja` | string | 日文原文 |
| `cues[].translation` | string | 译文；`ja_only` 或该句未产出译文时为空字符串 `""` |
| `cues[].exported` | boolean | 该句是否实际写入了导出的 SRT（接口保留全部句子记录，供外部对齐或合并工具使用） |

### 生命周期与错误响应

本接口按 `job_id` 查询当前队列任务记录。删除任务卡后虽然磁盘上的 `outputs/` 归档可能尚未被清理，但该接口会返回 `410`；因此建议外部工具在任务完成时及时读取并保存所需数据。

| HTTP 状态码 | `code`（如有） | 含义 |
| --- | --- | --- |
| `200` | — | 校验通过并返回结构化字幕 |
| `404` | — | 任务 ID 不存在 |
| `410` | — | 任务记录已被删除 |
| `409` | `JOB_NOT_DONE` | 任务尚未完成（如 `queued` / `running` / `paused` / `failed` / `export_failed`） |
| `409` | `CORRUPT_GENERATION` | 内部归档已被「存储与清理」移除，或清单 / SHA-256 校验失败 |
| `409` | `STORAGE_CLEANUP_IN_PROGRESS` | 正在执行存储清理，稍后重试即可 |

---

## 最小接入示例

以下示例仅使用 Python 标准库，演示连接 SSE 事件流、基于 `init` 快照对账、按 `(job_id, generation_id)` 去重并读取结构化双语字幕：

```python
import json
import time
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:2233"
seen: set[tuple[str, str]] = set()


def fetch_subtitles(job_id: str, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/jobs/{job_id}/subtitles", timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_code = ""
            try:
                err_code = json.loads(exc.read().decode("utf-8")).get("code", "")
            except Exception:
                pass
            if exc.code == 409 and err_code == "STORAGE_CLEANUP_IN_PROGRESS" and attempt + 1 < retries:
                time.sleep(2)
                continue
            print(f"读取任务 {job_id} 字幕失败: HTTP {exc.code} ({err_code or 'unknown'})")
            return None
    return None


def handle_job(job: dict) -> None:
    if job.get("status") != "done" or not job.get("archive_available"):
        return
    key = (str(job["job_id"]), str(job.get("generation_id") or ""))
    if not key[1] or key in seen:
        return
    data = fetch_subtitles(key[0])
    if data is None:
        return
    seen.add(key)
    print(f"已获取 {data['video_path']}（版本 {data['generation_id']}，共 {data['cue_count']} 句）")
    for cue in data["cues"][:3]:
        print(f"  [{cue['start']:.2f}s -> {cue['end']:.2f}s] {cue['ja']} | {cue['translation']}")


def watch_events() -> None:
    while True:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/events", timeout=60) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    event = json.loads(line[5:].strip())
                    if event.get("kind") == "init":
                        for job in event.get("jobs") or []:
                            handle_job(job)
                    elif event.get("kind") == "job" and isinstance(event.get("job"), dict):
                        handle_job(event["job"])
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            print(f"SSE 连接中断（{exc}），3 秒后重连并重新对账...")
            time.sleep(3)


if __name__ == "__main__":
    watch_events()
```

---

## 错误码与兼容约定

- **业务错误（`AppError`）**：返回 `{"detail": "可读错误说明", "code": "ERROR_CODE"}`（常见为 `400` / `404` / `409`）。
- **路径冲突（`OutputConflictError`）**：返回 HTTP `409`，包含 `detail`、`code`、`output_path`、`job_id`。
- **请求体校验失败**：返回 HTTP `422`（FastAPI / Pydantic 标准格式）。
- **字段兼容策略**：
  - 在 `schema_version: 1` 生命周期内，可能向 JSON 响应中**增量添加**新字段，但不会删除或改变现有字段的含义与类型；客户端解析时应忽略未知字段。
  - 若未来存在不兼容的结构调整，会递增 `schema_version`。
- **切勿公开分享敏感配置**：调试对接脚本或提交反馈时，请勿附带 API Key 或 `config/config.json`。
