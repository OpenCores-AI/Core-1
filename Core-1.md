# Core-1

The middle model of the Core-1 family, for computers with 16 GB of memory or more. Full-precision weights (safetensors) for Transformers and vLLM.

Core-1 is the first family of open models from **OpenCores**, an AI lab in Argentina: three models (**Core-1 mini**, **Core-1**, **Core-1 Pro**) trained only on answers that a program could verify, and a local app that runs them and checks their code before answering.

**.890 on HumanEval** and **.915 on GSM8K with reasoning**, on a 16 GB computer.

## Results

One harness for every model, greedy decoding, full-precision weights. Scores are the share of items answered correctly.

| Benchmark | Core-1 |
|---|---|
| HumanEval, greedy | .890 |
| HumanEval, mean of 5 samples | .884 |
| MBPP sanitized | .794 |
| GSM8K, reasoning off | .933 |
| GSM8K, reasoning on (4,096 tokens) | .915 |
| MATH-500, reasoning off | .604 |
| MATH-500, reasoning on (4,096 tokens) | .506 |
| IFEval, prompt strict | .850 |

It writes Python test suites (.771 on our 595-task check with an unfinished last statement removed). It tends to write long suites; the OpenCores app trims an unfinished last statement before running one.

We measured 13 other open models of the same size classes in the same harness. Core-1 models are not the best of their class on any benchmark; the full tables are in the technical paper.

## Files

Merged weights in safetensors. For llama.cpp use [dtrejopizzo/Core-1-GGUF](https://huggingface.co/dtrejopizzo/Core-1-GGUF).

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained("dtrejopizzo/Core-1")
model = AutoModelForCausalLM.from_pretrained("dtrejopizzo/Core-1", torch_dtype="auto", device_map="auto")
msgs = [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number, with tests."}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
print(tok.decode(model.generate(ids, max_new_tokens=512)[0][ids.shape[1]:], skip_special_tokens=True))
```

## GGUF files

| File | Size | For |
|---|---|---|
| `Core-1-Q6_K.gguf` | 7.4 GB | 16 GB machines (recommended) |
| `Core-1-Q5_K_M.gguf` | 6.5 GB | tighter memory |
| `Core-1-Q8_0.gguf` | 9.5 GB | 24 GB and up |
| `mmproj-Core-1-f16.gguf` | 0.9 GB | image input (not evaluated by us) |

Q6_K is within noise of full precision on every benchmark we ran. We do not recommend 4-bit for this model: it lost 6.6 points on MATH-500 with reasoning.

```bash
llama-server -hf dtrejopizzo/Core-1-GGUF:Q6_K -c 16384
```

## How it was made

Core-1 was trained for one epoch on rows whose target passed a program check: unit tests run in a sandbox, a known final answer, or a constraint checker. Most targets are the model's own sampled answers, kept only when the check accepted them.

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
