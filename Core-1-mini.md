# Core-1 mini

The small model of the Core-1 family. It runs on a laptop with 8 GB of memory and is the default model of the OpenCores app. Full-precision weights (safetensors) for Transformers and vLLM.

Core-1 is the first family of open models from **OpenCores**, an AI lab in Argentina: three models (**Core-1 mini**, **Core-1**, **Core-1 Pro**) trained only on answers that a program could verify, and a local app that runs them and checks their code before answering.

**.708 on MATH-500 with reasoning** under a 4,096-token budget, and **.926** at 16,384 tokens, from a 3 GB file.

## Results

One harness for every model, greedy decoding, full-precision weights. Scores are the share of items answered correctly.

| Benchmark | Core-1 mini |
|---|---|
| HumanEval, greedy | .854 |
| HumanEval, mean of 5 samples | .824 |
| MBPP sanitized | .767 |
| GSM8K, reasoning off | .923 |
| GSM8K, reasoning on (4,096 tokens) | .941 |
| MATH-500, reasoning off | .598 |
| MATH-500, reasoning on (4,096 tokens) | .708 |
| MATH-500, reasoning on (16,384 tokens) | .926 |
| IFEval, prompt strict | .810 |

Its reasoning is about 22% shorter than our previous round, so more answers finish inside the budget. It also writes Python test suites: .778 on our 595-task test-writing check.

We measured 13 other open models of the same size classes in the same harness. Core-1 models are not the best of their class on any benchmark; the full tables are in the technical paper.

## Files

Merged weights in safetensors. For llama.cpp use [dtrejopizzo/Core-1-mini-GGUF](https://huggingface.co/dtrejopizzo/Core-1-mini-GGUF).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("dtrejopizzo/Core-1-mini")
model = AutoModelForCausalLM.from_pretrained("dtrejopizzo/Core-1-mini", torch_dtype="auto", device_map="auto")
msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, with tests."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=512)[0][ids.shape[1]:], skip_special_tokens=True))
```

## GGUF files

| File | Size | For |
|---|---|---|
| `Core-1-mini-Q5_K_M.gguf` | 3.1 GB | 8 GB machines |
| `Core-1-mini-Q6_K.gguf` | 3.5 GB | a little more memory, closest to full precision on code |
| `Core-1-mini-Q8_0.gguf` | 4.5 GB | 16 GB and up |
| `mmproj-Core-1-mini-f16.gguf` | 0.7 GB | image input (not evaluated by us) |

Measured against the full-precision model on a 2,526-item screen, none of the three files differs beyond two standard errors (largest: Q5_K_M −2.4 points, Q6_K −1.8, Q8_0 −1.2). We do not ship a 4-bit file: it lost 6–7 points in our measurements.

```bash
llama-server -hf dtrejopizzo/Core-1-mini-GGUF:Q5_K_M -c 16384
```

## How it was made

Core-1 mini was trained for one epoch on rows whose target passed a program check: unit tests run in a sandbox, a known final answer, or a constraint checker. Most targets are the model's own sampled answers, kept only when the check accepted them.

## Intended use and limits

- Chat, Python code, writing tests, and maths with step-by-step reasoning, on your own computer.
- Evaluated in English and on Python only.
- Scores come from our own harness and are not comparable with public leaderboards.
- Small benchmarks: a difference of two or three points between models is noise.
- No separate safety evaluation. Do not rely on it for medical, legal or financial decisions.

## License

Apache 2.0.

## Citation

```bibtex
@techreport{opencores2026core1,
  title  = {Core-1: verified self-distillation of small open models, what improved them, what did not, and the system around them},
  author = {Trejo Pizzo, David Alejandro},
  institution = {OpenCores},
  year   = {2026}
}
```
