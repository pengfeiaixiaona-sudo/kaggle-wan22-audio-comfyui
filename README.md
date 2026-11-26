# Kaggle 双 T4 GPU 一键部署 ComfyUI + Wan 2.2 14B 文生视频与 MMAudio 同步配音

在 **Kaggle 免费双 Tesla T4 (`GPU T4 x2`)** 环境下，一键部署 **ComfyUI**、**Wan 2.2 T2V A14B（GGUF Q4_K_M 量化 + 4 步极速 LoRA）** 以及 **MMAudio 44kHz** 音画同步配音管线，并通过 Cloudflare Tunnel 自动生成公网访问地址，开箱即可生成带同步音效的 AI 视频。

---

## 核心特性

* **双卡显存智能分工（MultiGPU）**：
  * `cuda:0`：加载 **Wan 2.2 高噪专家模型（HighNoise）**，负责阶段 1 采样（`0 → 2` 步）。
  * `cuda:1`：加载 **Wan 2.2 低噪专家模型（LowNoise）**、**UMT5-XXL 文本编码器** 与 **Wan 2.1 视频 VAE**，负责阶段 2 采样（`2 → 4` 步）与视频解码。
* **4 步极速出片**：集成 `LightX2V 4-steps LoRA v1.1`（高噪/低噪双 LoRA）与 `euler / simple`、`cfg=1.0`，默认生成 `832×480`、49 帧（16 fps，约 3.06 秒）的视频。
* **AI 音画同步配音**：集成 `MMAudio large_44k_v2` + `Synchformer` + `DFN5B CLIP` + `44kHz Audio VAE`，结合生成的视频画面与声音提示词自动生成同步音效并合成为有声 MP4。
* **Kaggle 磁盘防爆设计**：
  * 导入 `huggingface_hub` 前强制将缓存重定向至 `/tmp/hf_home`。
  * 全部模型（约 `28.6 GB`）下载至 `/tmp/comfy_models`，每次下载后立即清理临时缓存，并通过软链接挂载到 ComfyUI 的 `models/` 目录。
* **开箱即用工作流 & API 模板**：
  * 自动校验所有必需节点是否加载成功。
  * 自动生成网页端工作流：`ComfyUI/user/default/workflows/Wan2.2_14B_DualGPU_Audio.json`（内置示例提示词）。
  * 同步导出 API 模板：`ComfyUI/input/wan22_api_template.json`，方便接入外部脚本或 Agent 自动化调用。

---

## Kaggle 使用指南

1. **导入 Notebook**
   下载本仓库中的 [`Wan2.2_14B_Audio_ComfyUI_Kaggle.ipynb`](./Wan2.2_14B_Audio_ComfyUI_Kaggle.ipynb)，在 Kaggle 中选择 **Create → New Notebook → File → Import Notebook** 上传。
2. **配置硬件与网络（关键）**
   在 Notebook 右侧 **Session options** 中：
   * **Accelerator**：选择 **`GPU T4 x2`**（单卡会触发检测报错并停止）
   * **Internet**：开启 **`On`**
3. **运行部署单元格**
   点击运行 Notebook 中的唯一代码单元格。首次运行约需 **4～5 分钟**（克隆仓库、安装依赖并下载约 28.6 GB 模型）。
4. **打开公网 Web UI**
   等待输出末尾出现类似如下地址并点击进入：
   ```text
   🎉 全部部署完成！请点击打开 ComfyUI:
   👉 https://xxxx-xxxx.trycloudflare.com
   ```
5. **加载工作流生成视频**
   进入 ComfyUI 页面后，点击左侧边栏 **工作流（Workflows）** 图标，选择 **`Wan2.2_14B_DualGPU_Audio.json`**，按需修改正/负面画面提示词及 `MMAudioSampler` 音效提示词后即可点击队列运行。

---

## 内置插件与模型清单

### 核心插件
| 插件名称 | 仓库地址 | 用途 |
| --- | --- | --- |
| **ComfyUI-GGUF** | [city96/ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) | 加载 Q4_K_M 量化后的 Wan 2.2 与 UMT5-XXL 模型 |
| **ComfyUI-MultiGPU** | [pollockjj/ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) | 将高噪/低噪模型与编码/解码器分配至双 T4 显卡 |
| **ComfyUI-MMAudio** | [kijai/ComfyUI-MMAudio](https://github.com/kijai/ComfyUI-MMAudio) | 依据视频画面与音效提示词生成 44kHz 同步音频 |

### 自动下载的模型（总计约 28.6 GB）
| 类别 | 模型 / 关键字 | 分配设备 | 大小约 |
| --- | --- | --- | --- |
| 视频高噪专家 | `Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf` | `cuda:0` | ~8.99 GB |
| 视频低噪专家 | `Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf` | `cuda:1` | ~8.99 GB |
| 文本编码器 | `umt5-xxl-encoder-Q4_K_M.gguf` | `cuda:1` | ~3.40 GB |
| 视频 VAE | `wan_2.1_vae.safetensors` | `cuda:1` | ~0.24 GB |
| 4 步加速 LoRA（高噪） | `wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors` | `cuda:0` | ~1.14 GB |
| 4 步加速 LoRA（低噪） | `wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors` | `cuda:1` | ~1.14 GB |
| MMAudio 主模型 | `mmaudio_large_44k_v2_fp16.safetensors` | 按插件调度 | ~1.92 GB |
| Synchformer 同步器 | `mmaudio_synchformer_fp16.safetensors` | 按插件调度 | ~0.44 GB |
| MMAudio 音频 VAE | `mmaudio_vae_44k_fp16.safetensors` | 按插件调度 | ~0.57 GB |
| DFN5B CLIP 编码器 | `apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors` | 按插件调度 | ~1.84 GB |

> 注：BigVGAN 声码器会在首次运行 MMAudio 节点时由插件按需自动拉取。

---

## 常见问题与注意事项

* **为什么提示“检测到仅 1 张 GPU”或“未检测到 NVIDIA GPU”？**
  请检查 Kaggle 右侧 **Session options → Accelerator** 是否确实选择了 **`GPU T4 x2`**，修改后重启 Session 再运行。
* **公网链接打不开或会话重启后链接失效？**
  `trycloudflare.com` 为临时穿透隧道，Kaggle 会话停止或超时回收后原链接即失效；重新运行该单元格即可重新拉起服务并生成新链接。
* **为什么重启 Kaggle 会话后需要重新下载模型？**
  为防止占满 `/kaggle/working` 持久空间，模型均存放在临时盘 `/tmp/comfy_models` 中，新会话会重新下载。
* **如何加快 Hugging Face 下载速度？**
  可在运行前配置环境变量 `HF_TOKEN`（通过 Kaggle Secrets 注入），以提高 Hugging Face Hub 请求速率限制。

---

## 致谢

本项目基于并感谢以下开源项目与模型贡献者：
* [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
* [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) / [ComfyUI-MultiGPU](https://github.com/pollockjj/ComfyUI-MultiGPU) / [ComfyUI-MMAudio](https://github.com/kijai/ComfyUI-MMAudio)
* [Wan 2.2](https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged) & GGUF 量化模型贡献者（`QuantStack`、`bullerwins`、`city96`）
* [MMAudio](https://huggingface.co/Kijai/MMAudio_safetensors)
