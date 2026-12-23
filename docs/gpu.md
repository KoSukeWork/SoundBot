# Windows CUDA 版

CUDA 版在同一个 SoundBot 窗口内使用 Rust 目录和 Python CUDA 索引。Rust 负责导入、素材元数据、关键词检索和波形。CUDA 工作进程按同一音效库的素材 UUID 写入 CLAP 音频和文本索引的进度，向量保存在外部 Chroma 目录。

## 升级现有音效库

退出旧版 SoundBot，保留原有的 `SOUNDBOT_MODELS_PATH` 和 `SOUNDBOT_CUDA_DIR` 设置，再打开 CUDA 版。旧版曾通过 `SOUNDBOT_DATA_DIR` 或用户配置设置数据目录时，新版会在那里寻找原有目录库与 Chroma 索引。首次打开时，Rust 读取旧版 `soundmind.db` 的 SQLite 快照，创建新版 `soundbot.db` 并保留原库。

搜索框中的 **CLAP** 按钮切换混合检索。语义排序在当前筛选范围内进行，支持文件夹、标签、分组、收藏、UCS、文件名分类、格式、声道和时长。

在 **设置 → 音效库** 可以暂停、继续或手动重建当前音效库的 CLAP 音频和文本索引。重建期间仍可搜索已生效的索引，两类新索引校验通过后一起切换。重新打开 SoundBot 会恢复尚未完成的增量索引。

## 数据目录

在 **设置 → 音效库 → 数据目录** 选择目标目录。SoundBot 停止本机后端，在目标位置创建 `SoundBot Library`，复制 `db/soundbot.db` 和 `chroma_projects`，校验 SQLite 和向量索引副本后重新连接。原目录保留。**回滚到上一个目录** 可以重新启用上一份数据，两个目录各自保留写入的变更。

音频源文件沿用原路径。应用设置、凭据和自动化配置仍从应用配置目录读取。CUDA 运行时和模型继续通过原有的外部路径加载。

## 试听

播放栏的 **自动试听** 开关会记住选择。关闭后单击选中素材，双击开始播放。列表用 ↑、↓、Home、End 选中素材。←、→ 按素材时长的 5% 跳转，Enter 返回起点，保留当前播放或暂停状态。框选波形保留原播放位置，选区拖柄用于导出片段，从整行拖出可导出完整素材。

## 授权 MCP

在 **设置 → 自动化与 MCP** 中启用自动化访问，授权客户端并复制连接配置。配置通过安装包的 Rust 后端，以 `--mcp-stdio --client-id` 连接运行中的 SoundBot。已有的 `--mcp` 或本机 HTTP MCP 客户端可在这里获取替换配置。[配置说明](automation.md)

## 构建与验证

1. 运行 `scripts/setup-gpu.ps1` 安装锁定的 CUDA、Python 构建和 Electron 依赖。
2. 按[原生构建说明](../README.en.md#build-from-source)准备 FFmpeg、SQLite 和字体资源。
3. 在 Visual Studio Developer PowerShell 中运行以下命令。运行时目录须已有通过校验的 `models` 目录。构建会将 CUDA DLL 放到该目录下的 `cuda`，并在输出目录生成 Windows CUDA 安装包。

```powershell
.venv-gpu313/Scripts/python.exe scripts/build_gpu.py --runtime-dir PATH_TO_RUNTIME --native-media PATH_TO_NATIVE_MEDIA --out PATH_TO_NEW_OUTPUT
```

开发时可设置 `SOUNDBOT_BACKEND=rust-native-preview`、`SOUNDBOT_RUST_NATIVE_DATA` 和 `SOUNDBOT_GPU_PYTHON`，再运行 `npm start`。Rust 调试二进制先通过 `cargo build --locked --manifest-path rust-backend/Cargo.toml` 生成。Windows 调试时通过 `SOUNDBOT_SQLITE_DLL` 指定原生 SQLite DLL。

`gpu/tests/check_native_gpu.py` 可以对源码或打包的 GPU 工作进程运行隔离验收，覆盖真实 CUDA 推理、共享目录、续跑和存储回滚。运行时通过 `--native` 指定 Rust 后端，测试打包产物时还可用 `--gpu-executable` 指定 Windows CUDA 工作进程。
