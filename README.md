# Core-1

Core-1 is the first family of open models from **OpenCores**, an AI lab in Argentina: three models trained only on answers that a program could verify. They run on your own computer, and the [OpenCores app](https://github.com/OpenCores-AI/opencores) checks their code before answering.

| Model | Size class | Memory | Downloads (Hugging Face) |
|---|---|---|---|
| [Core-1 mini](Core-1-mini.md) | 4B | 8 GB | [weights](https://huggingface.co/dtrejopizzo/Core-1-mini) · [GGUF](https://huggingface.co/dtrejopizzo/Core-1-mini-GGUF) · [LoRA](https://huggingface.co/dtrejopizzo/Core-1-mini-LoRA) · [MLX 4-bit](https://huggingface.co/dtrejopizzo/Core-1-mini-MLX-4bit) |
| [Core-1](Core-1.md) | 9B | 16 GB | [weights](https://huggingface.co/dtrejopizzo/Core-1) · [GGUF](https://huggingface.co/dtrejopizzo/Core-1-GGUF) · [LoRA](https://huggingface.co/dtrejopizzo/Core-1-LoRA) · [MLX 4-bit](https://huggingface.co/dtrejopizzo/Core-1-MLX-4bit) |
| [Core-1 Pro](Core-1-Pro.md) | 27B | 32 GB | [weights](https://huggingface.co/dtrejopizzo/Core-1-Pro) · [GGUF](https://huggingface.co/dtrejopizzo/Core-1-Pro-GGUF) · [LoRA](https://huggingface.co/dtrejopizzo/Core-1-Pro-LoRA) · [MLX 4-bit](https://huggingface.co/dtrejopizzo/Core-1-Pro-MLX-4bit) |

Each model page in this repository has its results, the recommended files and how it was made.

## Where the weights are

The model files are between 3 GB and 50 GB each. GitHub does not accept files of that size, so the weights are hosted on Hugging Face and this repository holds the model cards and links.

```bash
# llama.cpp
llama-server -hf dtrejopizzo/Core-1-mini-GGUF:Q5_K_M -c 16384

# or the OpenCores app, which downloads the right file for your computer
git clone https://github.com/OpenCores-AI/opencores.git && cd opencores && ./install.sh
```

## Licence

Apache 2.0.
