# mobileclip2-b-rs

[English README](README.md)

**MobileCLIP2-B** 的纯 Rust text / image encoder，输出与 CLIP 对齐的
`[N, 512]` L2 归一化 embedding，不依赖 Python 或 PyTorch 运行时。

本项目被 [wzh19960613/yolo26-rs](https://github.com/wzh19960613/yolo26-rs)
的 YOLOE text 路径使用。

## Cargo Features

- `text`：text `Model` API 和 CLIP BPE `Tokenizer`。
- `image`：image `ImageModel` API。
- `pt-loader`：为已启用的 encoder 加载 Apple `.pt`。
- `ts-loader`：加载 Ultralytics `.ts`；同时启用 `text`。

默认 Cargo features 是 `text`、`image`、`pt-loader`，所以文档默认使用 Apple
官方 `.pt`。加载 Ultralytics `.ts` 时需要显式启用 `ts-loader`。

## 运行时所需文件

本 crate 不内置运行时文件，按使用场景准备：

- Apple 官方权重
  [`mobileclip2_b.pt`](https://huggingface.co/apple/MobileCLIP2-B/blob/main/mobileclip2_b.pt)：
  text 和 image encoder 都可从这一个 `.pt` 文件加载。
- 官方 CLIP BPE tokenizer
  [`tokenizer.json`](https://huggingface.co/openai/clip-vit-base-patch32/blob/main/tokenizer.json)：
  text encoder 分词需要；只用 image encoder 时不需要。

tokenizer JSON 也可以使用
[wzh19960613/mobileclip2-b-safetensors](https://huggingface.co/wzh19960613/mobileclip2-b-safetensors)
里的 `tokenizer.min.json` 压缩版。

Cargo features 可以配合
[wzh19960613/mobileclip2-b-safetensors](https://huggingface.co/wzh19960613/mobileclip2-b-safetensors)
里的 SafeTensors 文件使用，按需减小二进制体积和权重下载体积：

- 只用 text：`--no-default-features --features text`，加载
  `mobileclip2_b.safetensors`。
- 只用 image：`--no-default-features --features image`，加载
  `mobileclip2_b_image.safetensors`。
- 只用 Ultralytics `.ts`：`--no-default-features --features ts-loader`，加载
  `mobileclip2_b.ts`。

`.pt` loader 适合直接使用 Apple 官方 checkpoint；SafeTensors 可以省掉 loader
代码，并且只下载实际需要的一份。

下载示例：

```bash
hf download apple/MobileCLIP2-B mobileclip2_b.pt \
    --local-dir /path/to/mobileclip2-b-assets

hf download wzh19960613/mobileclip2-b-safetensors tokenizer.min.json \
    --local-dir /path/to/mobileclip2-b-assets
```

## 用法

```rust
use mobileclip2_b_rs::{Config, ImageModel, Model, Tokenizer};

let text_model = Model::from_file("/path/to/mobileclip2-b-assets/mobileclip2_b.pt")?;
let tokenizer = Tokenizer::from_file("/path/to/mobileclip2-b-assets/tokenizer.min.json", &Config::default())?;
let text = text_model.encode_texts(&tokenizer, &["person", "bicycle", "car"])?;

let image_model = ImageModel::from_file("/path/to/mobileclip2-b-assets/mobileclip2_b.pt")?;
let image = image_model.forward(&images)?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Ultralytics `get_text_pe` 对原始类别名分词并编码；本库对应 API 是
`Model::encode_texts`。官方 Python/OpenCLIP 示例同样是先 tokenizer，再
`model.encode_text(text)`，最后做 L2 normalize。需要 prompt 模板时用
`Model::encode_texts_with_template`。

`encode_texts` 的等价展开写法是：

```rust
let texts = ["person", "bicycle", "car"];
let token_ids = tokenizer.encode_batch(&texts)?;
let token_ids = token_ids.to_device(text_model.device())?;
let text = text_model.forward(&token_ids)?;
```

这里的 `forward` 对应官方 Python/OpenCLIP 的 `model.encode_text(text)` 路径，
并在内部完成 projection 后的 L2 normalize。

## 数值对齐

Reference 由官方 Python/OpenCLIP `MobileCLIP2-B` 加载 Apple 官方
`mobileclip2_b.pt` 生成。本库用同一份 Python reference 对比对应的 Rust 输入格式：
文本包含 Apple `.pt`、Ultralytics `.ts`、`mobileclip2_b.safetensors`、
`mobileclip2_b_full.safetensors`；图片包含
Apple `.pt`、`mobileclip2_b_image.safetensors`、`mobileclip2_b_full.safetensors`。
同一输入类型下这些格式的结果一致，所以下表每个输入只保留一行。

| 输入 | 最大绝对误差 | 平均绝对误差 | cosine |
| --- | ---: | ---: | ---: |
| Text：COCO-80 原始类别名，`[80, 512]` | 5.215e-7 | 3.365e-8 | 1.000000 |
| Image：真实 `dog.jpg`，OpenCLIP 预处理，`[1, 512]` | 1.825e-7 | 4.100e-8 | 1.000000 |

## 架构

- Text：CLIP BPE embedding，12 层 causal pre-norm transformer（`width=512`、
  `heads=8`、`mlp=2048`），EOS pooling，`text_projection`，L2 norm。
- Image：OpenCLIP/Timm `vit_base_mci_224`，3 层 conv stem，196 个 patch token
  加 class token，12 层 ViT block（`width=768`、`heads=12`、`mlp=3072`），
  final LayerNorm，`768 -> 512` head，L2 norm。

## License

MIT。Apple 官方 `.pt` 权重遵循 Apple ML Research Model 条款；SafeTensors
来源与许可说明见
[wzh19960613/mobileclip2-b-safetensors](https://huggingface.co/wzh19960613/mobileclip2-b-safetensors)。
