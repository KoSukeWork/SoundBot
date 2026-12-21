# Windows CUDA 版

CUDA 版在同一个 SoundBot 窗口内使用 Rust 目录和 Python CUDA 索引。Rust 负责导入、素材元数据、关键词检索和波形。CUDA 工作进程按同一音效库的素材 UUID 写入 CLAP 音频和文本索引的进度，向量保存在外部 Chroma 目录。

## 升级现有音效库

退出旧版 SoundBot，保留原有的 `SOUNDBOT_MODELS_PATH` 和 `SOUNDBOT_CUDA_DIR` 设置，再打开 CUDA 版。旧版曾通过 `SOUNDBOT_DATA_DIR` 或用户配置设置数据目录时，新版会在那里寻找原有目录库与 Chroma 索引。首次打开时，Rust 读取旧版 `soundmind.db` 的 SQLite 快照，创建新版 `soundbot.db` 并保留原库。

搜索框中的 **CLAP** 按钮切换混合检索，普通检索继续使用 Rust 的关键词索引。CLAP 在整个音效库中搜索，支持格式、声道和时长过滤。启用文件夹、标签、分组或收藏筛选时，目录继续使用对应的关键词查询。

在 **设置 → 音效库** 查看 GPU 索引状态、暂停或继续。重新打开 SoundBot 会恢复尚未完成的索引。CUDA 运行时和模型文件仍放在安装包之外。

## HTTP MCP

在 **设置 → 自动化与 MCP** 中开启 **本机 HTTP MCP**，保存后可连接显示的地址。默认端口为 `43818`，旧的 `mcp.json` 端口设置仍可使用。HTTP MCP 提供工程浏览、关键词或混合搜索、导入、标签编辑和片段导出。监听地址为 `127.0.0.1`，启用期间同一电脑上的程序可调用这些工具。上游的授权 STDIO MCP 也可以继续使用。

## 构建与验证

1. 运行 `scripts/setup-gpu.ps1` 安装锁定的 CUDA、Python 构建和 Electron 依赖。
2. 按[原生构建说明](../README.en.md#build-from-source)准备 FFmpeg、SQLite 和字体资源。
3. 在 Visual Studio Developer PowerShell 中运行以下命令。运行时目录须已有通过校验的 `models` 目录。构建会将 CUDA DLL 放到该目录下的 `cuda`，并在输出目录生成 Windows CUDA 安装包。

```powershell
.venv-gpu313/Scripts/python.exe scripts/build_gpu.py --runtime-dir PATH_TO_RUNTIME --native-media PATH_TO_NATIVE_MEDIA --out PATH_TO_NEW_OUTPUT
```

开发时可设置 `SOUNDBOT_BACKEND=rust-native-preview`、`SOUNDBOT_RUST_NATIVE_DATA` 和 `SOUNDBOT_GPU_PYTHON`，再运行 `npm start`。Rust 调试二进制先通过 `cargo build --locked --manifest-path rust-backend/Cargo.toml` 生成。Windows 调试时通过 `SOUNDBOT_SQLITE_DLL` 指定原生 SQLite DLL。

`gpu/tests/check_native_gpu.py` 可以对源码或打包的 GPU 工作进程运行隔离验收，覆盖真实 CUDA 推理、共享目录、续跑和 HTTP MCP。运行时通过 `--native` 指定 Rust 后端，测试打包产物时还可用 `--gpu-executable` 指定 Windows CUDA 工作进程。
