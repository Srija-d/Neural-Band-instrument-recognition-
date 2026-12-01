**Table 2.** Ablations of the CNN on the validation split (mean ± std over 3 seeds, 100% training data).

| Setting | Val macro-F1 |
|---|---|
| Full model (SpecAugment, 3 s clips, recording-aware split) | 0.749 ± 0.011 |
| Without SpecAugment | 0.705 ± 0.010 |
| 1 s clips | 0.741 ± 0.009 |
| 2 s clips | 0.744 ± 0.006 |
| Random clip-level split instead of recording-aware | 0.819 ± 0.008 |

Table 2 isolates three design choices of the CNN pipeline. SpecAugment is the most useful of the three: removing it lowers validation macro-F1 by 0.044 (0.749 → 0.705), about four times the seed-to-seed standard deviation, so the masking regularises a model trained on only ~4,700 clips. Shorter inputs cost surprisingly little: 2 s clips lose 0.005 and 1 s clips 0.008, both within one standard deviation of the full model. A single second of audio therefore carries most of the information needed to identify the predominant instrument, and the extra context of a 3 s clip adds only a small, statistically unclear gain. In contrast, the split matters a great deal. With a random clip-level split, clips cut from the same recording land on both sides of the split, and the score rises to 0.819, an inflation of 0.070 (about 9% relative) that reflects memorised recording characteristics rather than better instrument recognition. This confirms that the recording-aware split is necessary for an honest estimate. The clip-length ablation uses 1, 2 and 3 s inputs rather than the 5 s proposed at the midpoint, because every IRMAS training clip is exactly 3 s long.
