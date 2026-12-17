# BetaSuite OpenVINO · Nevermore

基于 [BetaSuite 0.2.4](https://github.com/solarorb93/BetaSuite) 的本地图片和视频批处理工具。可对选定区域做像素化、模糊或色块遮挡，也可反向遮挡画面并保留选定区域。

## 本分支的改动

- 主检测器改用 Nevermore，类别名称与模型一致。支持 v2、v11 的方形 ONNX 权重，输入图像等比例缩放并填充灰边。
- 主检测器与 PFLD 眼部模型分别选择后端、独立回退。缓存键记录对应权重和后端，调整全局检测阈值后也会使用对应的检测缓存。
- PFLD 正常返回但未定位到有效眼点时，照常生成成品。模型运行失败且回退均失败时，跳过当前文件，已有缓存不改写、不删除。
- Debug 模式显示检测框、类别与眼点。正常打码使用 `debug_mode = 0`，查看标注使用 `debug_mode = 1`。

## 安装与运行

使用 Python 3.10。处理视频需要把 `ffmpeg` 和 `ffprobe` 加入 PATH。在项目根目录安装依赖，然后选择一个运行入口。

~~~bash
python -m pip install -r requirements.txt
python BetaSuite-0.2.4/betastare.py       # 仅处理图片
python BetaSuite-0.2.4/betatv.py          # 仅处理视频
python BetaSuite-0.2.4/betatv.py --all    # 先处理图片，再处理视频
~~~

将输入放到 `uncensored_pics/` 和 `uncensored_vids/`。成品默认写到 `censored_pics/` 和 `censored_vids/`，检测缓存分别放在 `pic_hashes/` 和 `vid_hashes/`。如将 `input_auto_move` 设为 `1`，成功生成输出后会将对应输入归档至 `pic_scensored/` 或 `vid_scensored/`。

Linux Docker/NAS 可使用下列命令构建并运行。NAS 配置将 `/dev/dri` 映射到容器，并使用 `BETASUITE_RENDER_GID` 授予访问权限。

~~~bash
docker compose -f docker-compose.yml -f compose.nas.yml run --rm --build betasuite
~~~

## 模型下载与选择

模型权重请自行放入项目根目录的 `model/`。Nevermore 由 Kinky Raven 提供，版本、可用权重和许可证见 [Hugging Face 模型主页](https://huggingface.co/kinkyrvn/nevermore)。

- 主模型可使用 `det_v2_medium_640_fp16.onnx` 或 `det_v11_medium_640_fp16.onnx` 等官方方形权重。支持权重平放在 `model/`，或保留官方一级目录，如 `model/det_v2_medium/det_v2_medium_640_fp16.onnx`。
- 启用眼条或 Debug 眼点时，将 `PFLD_112_1_opt_sim.onnx` 放入 `model/`。使用输入为 `1×3×112×112`、输出为 `1×196` 的版本。[PFLD 权重下载页](https://github.com/AnthonyF333/PFLD_GhostOne/blob/main/onnx_models/PFLD_112_1_opt_sim.onnx)

版本、档位和精度依次决定使用哪份权重。

1. 在 [betaconfig.py](BetaSuite-0.2.4/betaconfig.py) 中把 `preferred_model_version` 设为 `'v2'` 或 `'v11'`。优先版本没有受支持的方形权重时，再选另一版本。
2. 同一版本按 `huge > big > medium > small` 选档。方形输入尺寸分别为 1024、640、640 和 512。tiny 和非方形权重不参与选择。
3. 同版本、同档位有两种精度时，`gpu_enabled = 1` 优先选择 FP16 权重；设为 `0` 时优先选择 FP32 权重。

类别设置使用官方名称，例如 `face`、`foot_exposed` 和 `foot_covered`。`nipple_exposed` 只在 big 和 huge 生效。全局候选阈值 `global_min_prob` 默认是 `0.20`，它决定哪些候选框可进入缓存。各类别阈值再决定是否处理已保留的框。

## 硬件与回退

| 模型 | `gpu_enabled = 1` | `gpu_enabled = 0` |
| --- | --- | --- |
| Nevermore | Intel 核显 OpenVINO，精度匹配已选权重 → OpenVINO CPU → ONNX Runtime CPU | OpenVINO CPU → ONNX Runtime CPU |
| PFLD | Intel 核显 OpenVINO FP32 → OpenVINO CPU → ONNX Runtime CPU | OpenVINO CPU → ONNX Runtime CPU |

Nevermore 在回退时继续使用已经选定的权重。PFLD 和主检测器分别回退。程序会在加载或推理失败时用下一后端重试当前文件。视频编码的 Intel QSV → libx264 回退单独处理。

## 保留的处理功能

普通和反向遮挡、矩形和椭圆区域、边框、水印、检测采样频率及时间扩展均可在配置中调整。视频输出为 H.264 MP4，兼容音轨直接复制，已识别的封装不兼容情况会尝试 AAC。
