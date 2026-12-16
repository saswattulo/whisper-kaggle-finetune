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
- name: whisper-small-ami-v2
  results:
  - task:
      type: automatic-speech-recognition
    dataset:
      name: AMI (ihm), test split, 2000 samples
      type: edinburghcstr/ami
      config: ihm
      split: test
    metrics:
    - type: wer
      value: 12.09
      name: WER (raw)
    - type: wer
      value: 12.02
      name: WER (normalized)
---

# whisper-small-ami-v2

[`openai/whisper-small`](https://huggingface.co/openai/whisper-small) fine-tuned on English meeting speech
from [AMI](https://huggingface.co/datasets/edinburghcstr/ami) (headset mics, `ihm`). Output is **lowercase**, matching the training labels.

Training code: https://github.com/saswattulo/whisper-kaggle-finetune

## Results

Evaluated once on 2,000 samples of the AMI `ihm` **test** split, which was not used for training, early stopping or checkpoint selection.
The zero-shot baseline is scored on the same samples. "Normalized" applies Whisper's `BasicTextNormalizer` to both sides.

| Model | WER raw | WER normalized | Test loss |
|---|---|---|---|
| `openai/whisper-small` (zero-shot) | 44.92 | 22.36 | 1.59 |
| **whisper-small-ami-v2** | **12.09** | **12.02** | **0.228** |

Normalized WER is cut by 46% relative (22.36 → 12.02), raw WER by 73%. Most of the raw gap is output style: the base model writes
cased, punctuated text, while the references are lowercase. The normalized figure is the fairer comparison.

The best normalized WER on the validation split was 8.54. That split was used to pick the checkpoint, so it is optimistic and the test
numbers above are the ones to rely on.

## Training

- Data: AMI `ihm`, 20 of 42 train shards (about 52k clips), transcripts lowercased, empty and `<tag>` segments dropped, clips up to 30 s.
- Batch 16, fp16, gradient checkpointing, `Seq2SeqTrainer`, learning rate 5e-6 with weight decay 0.01, 300 warmup steps.
- SpecAugment in the encoder during training.
- Early stopping (patience 2 on normalized validation WER, evaluated every 500 steps). Training stopped at step 2,000 of a 6,000 step budget, and the best validation checkpoint was kept.
- Hardware: one Kaggle T4.

## Limitations

- Single run, English only, headset audio (`ihm`) only, and about half of the AMI training data. Expect worse results on far-field mics, other accents, or other domains.
- AMI test meetings are from the same corpus as training, so this does not measure generalization to unseen recording setups.
- Lowercase output with little punctuation. For cased, punctuated text use the base Whisper model.
- Not evaluated on other benchmarks, so general-English performance may have changed.
- An earlier version, `whisper-small-ami` (5 shards, 1,600 steps), reported 12.7 / 12.8 on a validation set that also chose its checkpoint. It is not directly comparable to these numbers.

## Usage

```python
from transformers import pipeline
asr = pipeline("automatic-speech-recognition", model="saswattulo/whisper-small-ami-v2")
print(asr("meeting.wav")["text"])
```
