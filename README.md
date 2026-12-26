# Clinical notes from doctor-patient conversations

Qwen2.5-1.5B-Instruct fine-tuned with QLoRA to turn a conversation into a JSON note with `chief_complaint`, `history`, `medications`, `assessment` and `plan`.

- LoRA adapter: https://huggingface.co/srimanthhh/qwen2.5-1.5b-clinical-notes-lora
- Time spent: 4 hours

## How to run

1. Open `clinical_notes_finetune.ipynb` in Google Colab with a T4 GPU.
2. Run all cells. When it asks for files, pick the three `.jsonl` files from `data/`.

`prepare_data.py` recreates the files in `data/` from the original dataset.

## Data

[ACI-Bench](https://github.com/wyim/aci-bench) (CC BY 4.0, Yim et al., Scientific Data, 2023): 207 role-played visits, no real patient data.

| Split | Visits | ACI-Bench files |
|---|---|---|
| train | 107 | train, test3 |
| valid | 20 | valid |
| test | 80 | test1, test2 |

The original notes are plain text. `prepare_data.py` maps the section headings to the five fields. 124 of the 207 notes have no medications section, so there the script looks for known drug names in the rest of the note. This makes `medications` the least reliable field. Exam findings, vitals and test results are left out because no field fits them.

## Settings

| | |
|---|---|
| Base model | unsloth/Qwen2.5-1.5B-Instruct, 4-bit |
| LoRA rank / alpha | 16 / 16 |
| Learning rate | 2e-4 |
| Epochs | 3 |
| Batch size | 2 packed rows, 72 steps in total (see note) |
| GPU | Tesla T4 |
| Training time | 6.6 min |
| Peak VRAM | 12.67 GB of 14.56 GB |
| Validation loss per epoch | 1.157, 1.078, 1.069 |

Note: the notebook asks for batch size 2 with 2 gradient accumulation steps, but Unsloth packs short examples together by default. It turned the 107 visits into 48 rows and used 1 accumulation step, which is about 4.5 visits per step. Unsloth also used free GPU memory to speed up training, so the peak is higher than the minimum needed.

## Results on the 80 test visits

| | Base | Fine-tuned | Fine-tuned, no StopRepeats |
|---|---|---|---|
| Valid JSON with all five fields | 0% | 100% | 46% |
| Same, after removing ``` fences | 95% | 100% | 46% |
| ROUGE-L | 0.190 | 0.354 | 0.256 |
| Notes with a number or drug that was not said | 9% | 46% | 45% |

The last row is a rough check. It counts some correct numbers too, for example when the doctor said "one thousand" and the note says 1000.

Fine-tuning brought the notes closer to the reference notes (ROUGE-L 0.190 to 0.354), but part of that comes from `StopRepeats`, because without it only 46% of the notes are valid JSON. The base model already gets the format right 95% of the time once the ``` fences are removed, so the main gain is in content and style. The cost is more invented facts: 31 of the 80 fine-tuned notes give an age that nobody said, and 22 of the 23 that can be compared with the reference note are wrong.

In my first run, 52 of the 80 fine-tuned notes repeated one sentence until the token limit, so the JSON was never closed. `StopRepeats` closes a field when the same sentence appears a third time. I found this on the test outputs, so the score without it is in the table too.

## Error analysis

| Visit | Model wrote | What was really said |
|---|---|---|
| D2N106 | "a pleasant 62-year-old male" | No age is said. The reference note says 45. 31 of the 107 training notes also have an age that was never said, so the model learned to always write one. |
| D2N121 | "has been taking ibuprofen twice a day" | The patient said "some over the counter aleve twice a day". The model swapped in a different painkiller, and it is in `medications` too. |
| D2N160 | "He denies any history of diabetes" | The doctor and patient discuss his diabetes, and he takes metformin daily. The same note lists metformin, so it contradicts itself. |
| D2N127 | "He denies any fatigue" | Asked if he is tired, the patient said "well since the accident yes". The model turned a yes into a no. |
| D2N104 | "She was last seen in clinic 1 week ago" | Nobody said when the last visit was. "A week" is only mentioned about her medicines. |

The number and drug check finds the first two. The other three were found by reading the notes next to the conversations, so the real number of invented facts is higher than the check shows.

## GGUF and serving

The adapter is merged into the 16-bit model, converted to GGUF, quantized to Q4_K_M and served with `llama-server` on CPU.
The file went from 2.9 GB (16-bit) to 941 MB (Q4_K_M). It runs at 5.5 tokens/s and uses 1.75 GB of RAM.

Example response for one test visit (D2N092). The full request, with the conversation, is in `results/example.json`.

```json
{
 "chief_complaint": "Right arm pain.",
 "history": "Mrs. Martinez is a 43-year-old female who presents today for evaluation of right arm pain. The patient reports that she was playing tennis when she hit her arm on the net and it jarred her arm. She states that this caused swelling in her arm, but not much. She denies any numbness in her hand at all. The patient has a history of allergies and takes Flonase. She also had a trauma to her right wrist while doing lawn work.",
 "medications": "Flonase",
 "assessment": "Right distal radius strain with contusion.",
 "plan": "I discussed the nature of her injury today, and I explained that she does not have any fractures at this time. We will treat conservatively with ice for pain and swelling, anti-inflammatory medications as needed, and Motrin 800 mg 3 times a day with food. If her symptoms do not improve in the next week or so, we will reevaluate."
}
```

`StopRepeats` is Python code in the notebook, so `llama-server` does not use it.

## With a week and a larger GPU

I would clean the training notes first and remove every fact that was never said in the conversation, because that is where the model learned to invent ages. Then I would compare the 1.5B model with 3B and larger ones, all as Q4_K_M, to see how much quality each extra GB of memory gives on a device like smart glasses. I would use a JSON grammar in llama.cpp so the format is always valid, and stop the repetition on the server too. ROUGE-L does not notice a wrong drug or a wrong "denies", so I would also check each fact against the conversation and have a clinician review a sample.

## Tools used

- Claude Opus 5.6 (high effort): wrote the first version of the notebook and `prepare_data.py`, found the repetition problem, helped find the error examples, and drafted this README
- Unsloth example notebooks, TRL docs, llama.cpp docs
