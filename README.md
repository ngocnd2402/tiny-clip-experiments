# tiny-clip-experiments

A small-scale re-run of TinyCLIP compression on CLIP ViT-B/32, with three ablations and a comparison against
int8 quantization. Course project for CS2311 (Selected Topics in Computer Science), group 20.

The method (affinity mimicking, weight inheritance, multi-stage compression) and the training code come from
[TinyCLIP](https://arxiv.org/abs/2309.12314) (Wu et al., ICCV 2023) and the
[microsoft/Cream](https://github.com/microsoft/Cream) repository, commit `4a13c4091e78f9abd2160e7e01c02e48c1cf8fb9`.
That code is used unmodified. This repository contains the single-GPU wrappers, the evaluation code, the
experiment scripts, the results and the slides. There is no new method here.

## What we ran

Every student is compressed from the OpenAI CLIP ViT-B/32 teacher (151.3M parameters) and trained on the full
CC3M training set (576 shards, 2.9M image-text pairs), batch size 256, learning rate 1e-4, one seed, one RTX 2080 Ti.
Each compression stage lasts 3 epochs, except where noted.

| Model | Params | CIFAR-10 | CIFAR-100 | Flickr30k t2i R@1 | COCO t2i R@1 |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (teacher) | 151.3M | 88.3 | 63.7 | 58.8 | 30.4 |
| TinyCLIP 75% (inheritance + affinity mimicking) | 115.4M | 79.2 | 47.6 | 44.7 | 22.1 |
| TinyCLIP 50% | 84.2M | 75.2 | 43.7 | 40.2 | 20.2 |
| Plain contrastive loss 75% (inheritance + one-hot targets) | 115.4M | 76.9 | 39.0 | 34.1 | 16.5 |
| Plain contrastive loss 50% | 84.2M | 69.6 | 33.6 | 28.6 | 14.5 |
| Random initialisation + affinity mimicking (6 epochs) | 84.2M | 45.0 | 16.4 | 15.0 | 7.2 |

Zero-shot classification uses a single prompt template; retrieval is image-to-text or text-to-image recall@1
in percent. The full table with both retrieval directions is in [`KET_QUA_SO_BO.md`](KET_QUA_SO_BO.md) (Vietnamese)
and the raw numbers are in `out/*.json`.

Findings so far:

- Affinity mimicking beats the plain loss at the same size (5.6 to 11.6 points on the four columns above at 50%).
- Random initialisation is far behind inherited weights, even with twice the epochs.
- The 50% model keeps about 70% of CLIP's retrieval recall and is 20 points lower on CIFAR-100.
- The "50%" model has 56% of CLIP's parameters, because the 25.3M-parameter token embedding is not pruned.

Compression versus quantization (weight-only int8, symmetric, per output channel, simulated; accuracy is measured,
speed is not): CLIP goes from 303 MB to 152 MB and TinyCLIP 50% from 168 MB to 85 MB, with at most 0.2 points of
change on the trained TinyCLIP. In storage alone, int8 CLIP is smaller than fp16 TinyCLIP. TinyCLIP's advantage is
compute: on an RTX 2080 Ti (fp16, batch 256) the image tower runs 1.75x faster and the text tower 1.86x faster.
The two techniques can be combined.

## Differences from the paper

- CC3M instead of LAION-400M (under 1% of the data) and one GPU instead of eight.
- Manual weight inheritance only; the automatic (learned-mask) variant is not used.
- No ImageNet evaluation (access to the dataset is not available to us).
- Learning rate not tuned, single seed, no confidence intervals.
- In the 12 to 9 to 6 text-layer schedule the inheritance code takes the first k layers, whereas the slides
  describe uniformly spaced layers. This is a known mismatch; a first-k versus uniform ablation is not done yet.

## Status

Two runs were still in progress when this was written:

| Run | Purpose | State |
|---|---|---|
| `t75` to `t50` | plain loss with the temperature fixed at 1/50 (removes the learned-temperature confound) | `t75` done (`out/eval_extra_t.json`), `t50` running |
| `o50` | one cut from CLIP to 50%, no 75% stage, 6 epochs | running |

The small-scale (first 50 shards) versions of both are in `out/eval_preview_*.json` and are not comparable with
the table above.

Planned analyses, evaluation only:

1. Vocabulary pruning of the token embedding: keep only token ids that occur in CC3M captions and evaluation prompts,
   re-index, check that accuracy is unchanged, and recount parameters.
2. Embedding geometry of the students against the teacher: modality gap, alignment and uniformity, logit scale.

## Layout

```
src/eval_models.py    build and evaluate models: teacher | inherit | random | ckpt | w8: (int8)
src/run_all.sh        p75 -> p50, q75 -> q50, r50 on full CC3M
src/run_extra.sh      t: fixed-temperature plain loss, o: one-cut baseline, s: importance-ordered inheritance
src/importance_inherit.py  reorder the image tower by importance (and fold dropped units into biases) before inheritance
src/diagnose_cuts.py  which cut of the image tower breaks the untrained student (out/diagnose_cuts.json)
src/train.sh          single-GPU wrapper around the original training code
src/run_train.py      entry point that patches missing options without touching base_code
src/queue_full.sh     queues the runs above on two GPUs
out/                  evaluation results (json)
KET_QUA_SO_BO.md      summary of results (Vietnamese)
slides/               seminar slides (beamer); build with bash slides/build.sh (needs tectonic)
```

## Reproducing

1. Clone `microsoft/Cream`, check out the commit above, and copy `TinyCLIP` to `base_code/TinyCLIP`.
2. Create `.venv` with the requirements in `base_code/TinyCLIP` (QuickGELU is required; the teacher is `ViT-B-32@openai`).
3. Data, not included because of size:
   - CC3M as webdataset shards in `data/cc3m/cc3m-train-{0000..0575}.tar` (see `src/download_cc3m.py`).
   - CIFAR-10 test set as parquet in `data/cifar10/test.parquet` (columns `img`, `label`, as in `uoft-cs/cifar10`).
   - CIFAR-100 test (`cifar/test.parquet`, `uoft-cs/cifar100`), Flickr30k 1k test (`flickr/test.csv` and
     `flickr/images.zip`, `nlphuji/flickr_1k_test_image_text_retrieval`) and COCO val2017 (`coco/ann.zip` =
     `annotations_trainval2017.zip`, `coco/val2017.zip`) under `../bow_pilot/data`, or under the folder given by
     `EVAL_DATA`.
4. Train: `GPU=0 EPOCHS=3 ONLY=p bash src/run_all.sh` runs the 75% and then the 50% stage of the proposed model.
   Use `ONLY=q` and `ONLY=r` for the plain-loss and random-init baselines.
   `SEED=1` changes the training seed (default 0). Several jobs on one GPU each need their own `MASTER_PORT`.
5. Evaluate:
   ```
   python src/eval_models.py teacher \
       p50=ckpt:TinyCLIP-ViT-40M-32-Text-19M:<checkpoint.pt> --out out/result.json
   ```

Checkpoints are about 1 GB each (they include optimizer state) and are not stored here.

## References

- A. Radford et al. Learning Transferable Visual Models From Natural Language Supervision. ICML 2021.
- K. Wu et al. TinyCLIP: CLIP Distillation via Affinity Mimicking and Weight Inheritance. ICCV 2023.
