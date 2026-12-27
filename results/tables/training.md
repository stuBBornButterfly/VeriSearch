# Training, per run

Written by `spikes/training_curves.py plot` from the CSVs beside this file, which
`export` took from each run's last `trainer_state.json`. One GRPO step is one
question and its group of 8 episodes, so a single step is noisy: the table
averages steps 1-100 against steps 901-1,000.

The reward includes the search penalty, `-lambda * searches / 4`, so its level is
not comparable across lambda. Zero-variance steps are steps whose 8 episodes all
got the same reward, which leaves GRPO nothing to learn from (failure case 9).

| lambda | reward, 1-100 | reward, 901-1,000 | completion tokens, 1-100 | completion tokens, 901-1,000 | zero-variance steps | KL median, 901-1,000 | KL max (step) | steps with KL > 1 |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.595 | 0.828 | 48.7 | 34.3 | 177 | 0.059 | 390.4 (614) | 20 |
| 0.02 | 0.597 | 0.799 | 59.2 | 68.0 | 28 | 0.049 | 3.6 (599) | 13 |
| 0.05 | 0.568 | 0.809 | 45.3 | 28.8 | 134 | 0.102 | 282.0 (900) | 26 |
| 0.1 | 0.549 | 0.755 | 43.2 | 27.3 | 152 | 0.079 | 1,433.4 (871) | 34 |

lambda=0: steps 1-500 are from the run cut at step 716, steps 501-1,000 from the
run resumed at step 500 (failure case 10).

SFT: 92 steps, loss 0.2442 at step 1, 0.0515 averaged over the last 10.
