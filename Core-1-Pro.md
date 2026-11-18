# Core-1 Pro

The large model of the Core-1 family, for computers with 32 GB of memory or more. Full-precision weights (safetensors) for Transformers and vLLM.

Core-1 is the first family of open models from **OpenCores**, an AI lab in Argentina: three models (**Core-1 mini**, **Core-1**, **Core-1 Pro**) trained only on answers that a program could verify, and a local app that runs them and checks their code before answering.

**.957 on HumanEval, .971 on GSM8K and .882 on MATH-500 with reasoning**, and it writes valid, strong Python test suites (.844 on our 595-task check).

## Results

One harness for every model, greedy decoding, full-precision weights. Scores are the share of items answered correctly.

| Benchmark | Core-1 Pro |
|---|---|
| HumanEval, greedy | .957 |
| HumanEval, mean of 5 samples | .939 |
| MBPP sanitized | .856 |
| GSM8K, reasoning off | .962 |
| GSM8K, reasoning on (4,096 tokens) | .971 |
| MATH-500, reasoning off | .606 |
| MATH-500, reasoning on (4,096 tokens) | .882 |
| IFEval, prompt strict | .830 |
| Test writing (595 tasks) | .844 |



We measured 13 other open models of the same size classes in the same harness. Core-1 models are not the best of their class on any benchmark; the full tables are in the technical paper.

## Files

Merged weights in safetensors. For llama.cpp use [dtrejopizzo/Core-1-Pro-GGUF](https://huggingface.co/dtrejopizzo/Core-1-Pro-GGUF).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("dtrejopizzo/Core-1-Pro")
model = AutoModelForCausalLM.from_pretrained("dtrejopizzo/Core-1-Pro", torch_dtype="auto", device_map="auto")
msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, with tests."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=512)[0][ids.shape[1]:], skip_special_tokens=True))
```

## GGUF files

| File | Size | For |
|---|---|---|
| `Core-1-Pro-Q4_K_M.gguf` | 16.7 GB | 32 GB machines (screened) |
| `Core-1-Pro-Q8_0.gguf` | 28.6 GB | 48 GB and up (not screened by us) |
| `mmproj-Core-1-Pro-f16.gguf` | 0.9 GB | image input (not evaluated by us) |

The 4-bit file showed no loss beyond noise against the full-precision model on a five-benchmark screen.

```bash
llama-server -hf dtrejopizzo/Core-1-Pro-GGUF:Q4_K_M -c 16384
```

## How it was made

Core-1 Pro was trained for one epoch on rows whose target passed a program check: unit tests run in a sandbox, a known final answer, or a constraint checker. Most targets are the model's own sampled answers, kept only when the check accepted them.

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
