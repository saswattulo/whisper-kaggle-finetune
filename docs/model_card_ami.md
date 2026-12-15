---
language: en
license: mit
base_model: openai/whisper-small
datasets:
- edinburghcstr/ami
metrics:
- wer
library_name: transformers
pipeline_tag: automatic-speech-recognition
tags:
- whisper
- automatic-speech-recognition
- ami
model-index:
- name: whisper-small-ami
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: AMI (ihm), test split, 500 clips
      type: edinburghcstr/ami
      config: ihm
      split: test
    metrics:
    - type: wer
      value: 12.71
      name: WER (raw)
    - type: wer
      value: 12.80
      name: WER (normalized)
---

# whisper-small-ami

[`openai/whisper-small`](https://huggingface.co/openai/whisper-small) fine-tuned on English meeting speech
from [AMI](https://huggingface.co/datasets/edinburghcstr/ami) (headset mics, `ihm`). Output is **lowercase**, matching the training labels.

Training code: https://github.com/saswattulo/whisper-kaggle-finetune

## Results

Evaluated on 500 clips from the AMI `ihm` test split. "Normalized" applies Whisper's `BasicTextNormalizer` to both sides.

| Model | WER raw | WER normalized | Eval loss |
|---|---|---|---|
| `openai/whisper-small` (zero-shot) | 48.69 | 24.46 | 1.65 |
| **whisper-small-ami** (1,600 steps) | **12.71** | **12.80** | 0.2455 |

Normalized WER is cut by 47.7% relative (24.46 → 12.80). Raw WER by 73.9%; most of the raw gap is output style
(the base model writes cased, punctuated text, the references are lowercase).

Checkpoints, raw WER: step 400 = 13.25, 800 = 13.48, 1200 = 13.01, 1600 = 12.71.
Train loss fell from 0.24 to 0.07 while validation loss stayed flat around 0.245, so most gains came early.

## Training

- Data: AMI `ihm`, first 5 of 42 train shards (about 13k clips, about 10 h), transcripts lowercased, empty and `<tag>` segments dropped, clips up to 30 s.
- 1,600 steps (about 2 epochs), batch 16, fp16, gradient checkpointing, `Seq2SeqTrainer`.
- Hardware: one Kaggle T4, 1 h 09 min.

## Limitations

- The eval clips come from the AMI test split and were also used to choose the best checkpoint, so the numbers are slightly optimistic. There is no separate held-out set, and this is a single run.
- Trained on a fraction of AMI, only headset audio (`ihm`). Expect worse results on far-field mics, other accents, or other domains.
- Lowercase output with little punctuation. For cased, punctuated text use the base Whisper model.
- Not evaluated on other benchmarks, so general-English performance may have changed.

## Usage

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="saswattulo/whisper-small-ami")
print(asr("meeting.wav")["text"])
```

Related: [`saswattulo/whisper-small-en`](https://huggingface.co/saswattulo/whisper-small-en) (same base model fine-tuned on FLEURS en_us).
