# CI 与版本发布

[English](releasing.md) | 简体中文

`CI and Release` GitHub Actions 工作流通过 CUDA 12.9 / 13.2 矩阵，为 Linux x86-64
（Ubuntu 22.04）和 Windows x64（Windows Server 2022 / MSVC）构建 CUDA 包。
使用固定版本的 vcpkg 依赖，以及路由器 `go.mod` 中指定的 Go 版本。

## 发布版本

1. 修改仓库根目录 `VERSION` 文件中的语义化版本号：

   ```text
   1.5.0
   ```

2. 将版本修改与发布变更一起提交，推送到 `main`。
3. 等待全部平台构建完成。工作流创建 `v1.5.0` 标签和草稿 Release，上传 Linux `.tar.gz`、Windows `.zip` 及对应 `.sha256` 文件，然后附带自动生成的说明发布 Release。

无需个人访问令牌：只有发布任务通过 `GITHUB_TOKEN` 获得 `contents: write` 权限。
如果在创建标签或草稿后失败，重新运行会继续处理该尚未发布的版本。
如果推送中的 `VERSION` 已有正式 Release，则只执行普通 CI，不替换已有 Release。
发布下一版需要再次递增 `VERSION`。

## 仅构建而不发布

PR 和推送到 `main` 会自动运行 CI。在 `main` 上通过
`Actions → CI and Release → Run workflow` 手动运行，也会构建可下载产物，
且仅当该版本还没有 Release 时才发布。PR 和其他分支的手动运行永不发布。

PR 只编译 SM 86，以缩小评审构建。主分支和手动构建编译 SM 75、80、86、87、89、90、100、120。
修改工具链和架构时，应同时更新 `.github/workflows/ci.yml` 和 `tools/ci/build_release.py`。
此工作流不包含 HIP/ROCm 或 ARM 构建。

## Vulkan x64 推理包

CI 还在 Ubuntu 24.04 和 Windows Server 2022 上分别构建 `*-linux-x64-vulkan.tar.gz` 和 `*-windows-x64-vulkan.zip`，随同版本发布 SHA-256 校验文件。
`tools/ci/build_vulkan.py` 只打包推理服务、词表、运行库、启动脚本和许可说明。CI 解压后检查版本和启动脚本的 `--help`，实际推理需要支持 Vulkan 的驱动和模型。

将一个 `.pth` 或 `.rwkvq` 模型放进解压后的 `bundle/`，Linux 运行 `./start.sh`，Windows 双击 `start.cmd`。也可以执行 `./start.sh /path/to/model.pth --port 8001` 或将模型拖到 `start.cmd` 上。默认地址为 `http://127.0.0.1:8000/v1/models`。无需安装 CUDA、Python 或 Vulkan SDK。
本地构建见 [Vulkan README](https://github.com/Alic-Li/rwkv_lightning_cuda/blob/main/vulkan/README.md)。

## CUDA 安装包内容与使用

每个 CUDA 压缩包包含一个 `bundle/` 目录，暂存于 `build/bundle/`：

```text
bundle/
├── README.md
├── README_zh.md
├── assets/
├── .agents/skills/rwkv-lightning-cuda/
│   ├── SKILL.md
│   └── references/
├── dist/
│   ├── assets/
│   └── index.html
├── lib/                  # Linux 运行时依赖
├── rwkv_launcher
├── rwkv_router
├── router.config.example.toml
├── rwkv_lighting_cuda
├── rwkv_miss_tune
├── rwkv_mtp_train
├── rwkv_nora_tune
├── rwkv_nora_tune_server
├── rwkv_miss_tune_server
├── rwkv_quantize
├── rwkv_state_tune
├── rwkv_state_tune_server
├── rwkv_state_tune_dp    # Linux only / 仅 Linux
├── rwkv_miss_tune_dp     # Linux only / 仅 Linux
├── rwkv_nora_tune_dp     # Linux only / 仅 Linux
├── tools/online_rl.py
├── docs/
└── rwkv_vocab_v20230424.txt
```

两份 README 的配图位于 `assets/`。项目技能及其参考页位于隐藏目录 `.agents/skills/rwkv-lightning-cuda/`。发布包保留`docs/` 中的指南和模块指南的原始相对路径。查看源码和测试链接时，请使用对应版本的仓库。

CI 根据 `bun.lock` 安装前端依赖，执行 lint/测试，并在编译启动器之前重新构建 `dist/`。
同一份前端既嵌入 Go 可执行文件，也复制到压缩包中。资源哈希和库名称随构建及 CUDA 版本
变化，不硬编码。Windows 可执行文件使用 `.exe`，运行时 DLL 与可执行文件放在同一目录。
Linux CI 安装 NCCL 并强制构建、打包
三个 `*_tune_dp` 多卡程序；Windows 关闭 NCCL 多卡构建。
包中不包含模型。包内始终包含 PEFT 合并的[中文](peft-weight-merge.zh-CN.md)和[英文](peft-weight-merge.md)指南，仅在启用合并功能时包含 `rwkv_peft_weight_merge` 和 `rwkv_weight_patch` 可执行文件。

解压整个目录，进入后运行 `rwkv_launcher`（Windows 为 `rwkv_launcher.exe`）。
启动器默认使用附带词表。Linux 库通过相对于可执行文件位置的 RPATH 解析。
使用 State、MiSS 或 NoRA 微调 CLI 时传入 `--vocab ./rwkv_vocab_v20230424.txt`，因为编译时的默认值
指向构建机器的源码目录。

目标机器需要与安装包 CUDA 版本（12.9 或 13.2）及 GPU 兼容的 NVIDIA 驱动。
Linux 包要求 glibc 2.35 或更新版本。目标机器无需 CUDA 开发工具，
但必须保留可执行文件附带的 CUDA 和第三方运行库。

在 Linux 上校验压缩包：

```bash
sha256sum --check rwkv-lightning-v0.1.0-linux-x64-cuda12.9.tar.gz.sha256
```

Windows 上将 `Get-FileHash <archive.zip> -Algorithm SHA256` 的结果与 `.sha256`
文件比较。校验和用于检测损坏，不是签名。

包内每个可执行文件都支持 `--version` 或 `-v`，输出自身版本后退出：
stdout 上仅一行，格式为 `<程序名> <版本号>`。

```console
$ ./rwkv_lighting_cuda --version
rwkv_lighting_cuda 1.8.7
$ ./rwkv_router -v | cut -d' ' -f2
1.8.7
```

C++ 程序在 CMake 配置时读取 `VERSION`；Go 启动器和路由器在打包时注入版本，
直接 `go build` 得到的版本为 `dev`。

## CI 验证范围

两个平台均运行路由器测试和 Go vet，编译全部 C++/CUDA 目标（包括 GPU 测试），并运行
九组纯 CPU CTest，覆盖分词器、PTH 文件、量化文件、预填充准入、状态微调 API、上传 State 存储、前缀缓存索引、checkpoint 配置和 MTP 训练滑窗。
若运行时依赖无法解析，打包失败。CI 还会执行移动后各 C++ CLI 的 `--help` 进行冒烟检查，
并检查每个打包的可执行文件的 `--version` 与 `-v` 输出恰好为 `<程序名> <版本号>`。

四种 CUDA 发布包均包含 [MTP 训练器](../src/mtp_train/README.md)。CI 会从包外目录执行
`rwkv_mtp_train --check-data`，使用程序旁的词表检查一条 JSONL 样本，无需模型或 GPU。

托管运行器没有 CUDA GPU。算子正确性、推理、GPU 状态微调和性能仍需在发布前使用 GPU
验证；CI 不声称这些测试已通过。即使失败，CTest 日志也会上传。

实现分工：`tools/ci/build_release.py` 负责两个平台的构建/测试/打包；
`tools/ci/vcpkg.json` 列出依赖；工作流负责环境准备、缓存、产物和发布。
本地 Linux/Windows 运行 Python 脚本时需准备 `CUDA_PATH` 指向的 CUDA、
`third_party/vcpkg` 中固定版本的 vcpkg、Go、Bun、CMake、Ninja 和平台编译器；
Windows 使用 MSVC 开发者 shell。先在启动器目录执行
`bun install --frozen-lockfile` 和 `bun run build`。

## 从 GitHub API 故障中恢复

发布器 `tools/ci/publish_release.py` 对临时 API 故障最多退避重试五次。
创建标签和草稿前，每次重试都会重新检查服务端状态，因此创建成功但响应丢失时仍可恢复。
发布说明单独生成；若该服务失败，则使用简短的回退说明。
产物通过 Release API 返回的 REST `upload_url` 上传，直接使用数值 release ID，
不通过 `gh release upload` 再次解析标签。同名产物（包括未完成上传）在重试前删除。
标签查询也会回退到分页 Release 列表以查找已有草稿，
并按 Release 名称匹配带有 `untagged-<hex>` 占位标签的中断草稿。
另外，只要目标标签 ref 已存在，任何对草稿的 PATCH 都会使其 `tag_name` 被改写为
占位标签（创建标签后的发布说明更新即可触发）。因此发布器会在发布翻转前重新读取
并重钉真实标签，发布后再次校验绑定；若无法钉回则直接令任务失败，
而不是把 Release 留在占位标签上、让下一次推送重复发布同一版本。
上传后检查完成状态和文件大小，任一上传失败则保留草稿。已发布版本永不覆盖。

修改工作流或发布器后，将修复推送到 `main`，或在更新后的提交上运行工作流。
重新运行旧的失败任务使用的是原始工作流/代码，不会包含修复。
尚未发布的版本（如 `1.4.1`）可以保持当前 `VERSION`，无需删除标签/草稿。
持续的 GitHub 故障仍可能耗尽重试；待恢复后重新运行更新后的任务。

发布包同时包含独立的 `rwkv_router`（Windows 为 `rwkv_router.exe`）。
复制 `router.config.example.toml` 为 `router.config.toml`，修改监听地址和后端配置后，
运行 `./rwkv_router -config router.config.toml`（Windows 使用 `./rwkv_router.exe`）。
CI 使用 `CGO_ENABLED=0` 编译 router，并在打包前运行 `--help` 验证。

三个在线 RL Server 同样参与依赖打包及迁移后的 `--help` 检查。启动命令、Python 闭环和断线恢复见 [在线 RL 指南](online-rl.zh-CN.md)。解压后运行时应显式传入 `--vocab ./rwkv_vocab_v20230424.txt`。
