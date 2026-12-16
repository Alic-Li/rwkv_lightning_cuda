# 构建与发布

## 按目标选择文档

- CUDA/Linux 的依赖、架构和打包见 [构建指南](../../../../docs/build.zh-CN.md)。Windows 查看 [VS、vcpkg、配置和运行环境](../../../../docs/windows-build-run.zh-CN.md)。
- AMD 查看 [HIP 文档索引](../../../../hip/doc/README.zh-CN.md)、[后端实现说明](../../../../hip/doc/backend/README.zh-CN.md) 和 [HIP W4/W6/W8 算子与测试](../../../../hip/doc/quantization/w8a16.zh-CN.md)。CUDA 和 HIP 用各自的构建目录。
- 单机多卡训练按 [NCCL/RCCL 指南](../../../../src/training/NCCL_DP.md) 安装后端依赖并配置 `RWKV_NCCL_DP`。`AUTO` 允许缺依赖时跳过目标，`ON` 要求当前环境能生成目标。

## 常用目标

| 需要的产物 | 配置和定位 |
| --- | --- |
| 原生推理服务 | `rwkv_lighting_cuda`。目标依赖 Drogon。服务入口见 [rwkv_fast_server.cpp](../../../../src/app/rwkv_fast_server.cpp)，目标条件见 [src/CMakeLists.txt](../../../../src/CMakeLists.txt)。 |
| 离线训练和在线 RL 服务 | `RWKV7_STATE_TUNING=ON` 时查看 `rwkv_state_tune`、`rwkv_miss_tune`、`rwkv_nora_tune` 及各自的 `_tune_server`。多卡 `_dp` 目标的条件见 [src/app/CMakeLists.txt](../../../../src/app/CMakeLists.txt)。 |
| CPU 合模与导出 | `RWKV_PEFT_MERGE_ONLY=ON` 提供合模器，`RWKV_CPU_TOOLS_ONLY=ON` 提供合模器和量化导出器。依赖和测试入口见 [根 CMake](../../../../CMakeLists.txt) 和 [RwkvPeftMerge.cmake](../../../../cmake/RwkvPeftMerge.cmake)。 |
| GPU 工具和测试 | 基准、验证、校准工具的后端条件见 [tools/CMakeLists.txt](../../../../tools/CMakeLists.txt)，测试开关及注册见 [RwkvOptions.cmake](../../../../cmake/RwkvOptions.cmake) 和 [test/CMakeLists.txt](../../../../test/CMakeLists.txt)。 |
| 原生运行包 | `bundle_all` 和可用的 `bundle_<target>`。运行库复制和布局见 [打包 CMake](../../../../cmake/RwkvPackaging.cmake) 与 [运行时依赖脚本](../../../../cmake/packaging/CopyRuntimeDependencies.cmake)。完整发布包还涉及 Launcher 和 Router，见 CI。 |

从仓库根目录构建当前已配置的目录：

```bash
BUILD_DIR=build
cmake --build "$BUILD_DIR" --config Release --target rwkv_lighting_cuda
ctest --test-dir "$BUILD_DIR" -C Release -N
```

目标缺失时，查配置日志和现有 `CMakeCache.txt` 中的 `RWKV_GPU_BACKEND`、训练/测试开关及依赖路径。新建构建目录时，在 CUDA 选择实际 `CMAKE_CUDA_ARCHITECTURES`，在 HIP 选择对应 ROCm 工具链和显卡架构。Ninja 目录可用 `cmake --build "$BUILD_DIR" --target help` 查看已生成目标。运行包出错时，用解压目录里的实际二进制跑 `--version` 和 `--help`，再检查库、词表和模型路径。

## CI 与发布

- 当前平台、架构、依赖和版本规则见 [发布指南](../../../../docs/releasing.zh-CN.md)、[CI 工作流](../../../../.github/workflows/ci.yml) 和 [VERSION](../../../../VERSION)。
- 涉及构建矩阵、架构或产物布局时，连同 [构建脚本](../../../../tools/ci/build_release.py)、[发布脚本](../../../../tools/ci/publish_release.py) 和 [CI 脚本测试](../../../../tools/ci/) 检查。修改架构时核对本地构建说明和发布包声明的支持范围。托管 CI 的构建或 `--help` 验证与 GPU 实机测试分别报告。
- 本地验证先检查目标能构建，再从预期的发布布局运行。改 `VERSION`、推到发布分支、启动发布任务或替换产物时按任务授权操作。发布恢复按 [发布指南](../../../../docs/releasing.zh-CN.md) 查现有标签、草稿和各平台产物。
- 修改公开参数、协议或使用流程时，核对对应的中英文文档与示例。后端专属限制写在对应后端文档里，共享入口从 README 链接过去。
