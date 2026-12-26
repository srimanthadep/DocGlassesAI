---
base_model: unsloth/Qwen2.5-1.5B-Instruct-unsloth-bnb-4bit
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- en
tags:
- lora
- qlora
- unsloth
- clinical-notes
---

# Qwen2.5-1.5B Clinical Notes (LoRA)

LoRA adapter that turns a doctor-patient conversation into a JSON note with `chief_complaint`, `history`, `medications`, `assessment` and `plan`.

Code, data and error analysis: https://github.com/srimanthadep/DocGlassesAI

## Training

- Data: 107 role-played visits from [ACI-Bench](https://github.com/wyim/aci-bench) (CC BY 4.0), no real patient data
- Method: QLoRA with Unsloth, rank 16, alpha 16, learning rate 2e-4, 3 epochs
- Hardware: Tesla T4, 6.6 minutes, 12.67 GB peak VRAM

## Results on 80 test visits

| | Base | Fine-tuned | Fine-tuned, no StopRepeats |
|---|---|---|---|
| Valid JSON with all five fields | 0% | 100% | 46% |
| Same, after removing code fences | 95% | 100% | 46% |
| ROUGE-L | 0.190 | 0.354 | 0.256 |
| Notes with a number or drug that was not said | 9% | 46% | 45% |

`StopRepeats` is a small decoding rule in the notebook that closes a field when the same sentence appears a third time. It is not part of this adapter, so without it the model can get stuck repeating a sentence.

## How to load

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

adapter = "srimanthhh/qwen2.5-1.5b-clinical-notes-lora"
tokenizer = AutoTokenizer.from_pretrained(adapter)
model = AutoModelForCausalLM.from_pretrained("unsloth/Qwen2.5-1.5B-Instruct")
model = PeftModel.from_pretrained(model, adapter)
```

Use the system prompt from the notebook to get the JSON format.

## Limitations

This is a take-home project, not a medical product. The model invents facts, most often the patient's age, and can get drug names or "denies" statements wrong. Do not use it for real patient care.