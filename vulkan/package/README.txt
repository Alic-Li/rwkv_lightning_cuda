RWKV Vulkan inference / Vulkan 推理服务

Install a Vulkan-capable graphics driver. No CUDA, Python or Vulkan SDK required.
Place one .pth or .rwkvq model beside this file (weights are not included).
Linux: ./start.sh
Windows: double-click start.cmd or drag a model onto it.
Windows CLI: start.cmd "D:\models\my model.pth" --port 8001
Test endpoint: http://127.0.0.1:8000/v1/models
For custom options run rwkv_lighting_cuda --help from this directory.

请先安装支持 Vulkan 的显卡驱动，无需 CUDA、Python 或 Vulkan SDK。
将一个 .pth 或 .rwkvq 模型放在此目录，模型需自行提供。
Linux 运行 ./start.sh，Windows 双击 start.cmd 或把模型拖到脚本上。
服务地址为 http://127.0.0.1:8000/v1/models，按 Ctrl+C 停止。
