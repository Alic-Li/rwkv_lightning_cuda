RWKV Vulkan inference / Vulkan 推理服务

Install a Vulkan-capable graphics driver. No CUDA, Python or Vulkan SDK required.
macOS Apple Silicon (macOS 26+) packages bundle the Vulkan loader and KosmicKrisp driver.
Place one .pth or .rwkvq model beside this file (weights are not included).
Linux / macOS: ./start.sh
macOS Gatekeeper (ad-hoc signed release downloaded via browser):
  xattr -dr com.apple.quarantine bundle/
Windows: double-click start.cmd or drag a model onto it.
Windows CLI: start.cmd "D:\models\my model.pth" --port 8001
Test endpoint: http://127.0.0.1:8000/v1/models
For custom options run rwkv_lighting_cuda --help from this directory.

Linux / Windows 请先安装支持 Vulkan 的显卡驱动，无需 CUDA、Python 或 Vulkan SDK。
macOS Apple Silicon（macOS 26+）绿色包已内置 Vulkan loader 和 KosmicKrisp 驱动，开箱即用。
将一个 .pth 或 .rwkvq 模型放在此目录，模型需自行提供。
Linux / macOS 运行 ./start.sh，Windows 双击 start.cmd 或把模型拖到脚本上。
macOS 若通过浏览器下载解压后被 Gatekeeper 拦截（CI 使用 ad-hoc 签名），执行一次即可放行：
  xattr -dr com.apple.quarantine bundle/
服务地址为 http://127.0.0.1:8000/v1/models，按 Ctrl+C 停止。
