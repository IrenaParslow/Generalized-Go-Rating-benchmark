# GoRank 6.4 Ownership | 1 of 3 | Development

Train on the supplied single-side records. Read [the task](TASK.md) and [the score](SCORING.md) first. Use one grade per Fox side. The starter includes ownership. Run python -B test_fox.py for the regression tests. Only this folder belongs in the development workspace.

Use matching 6.4 packages throughout. The development and open records appeared in earlier editions. The replacement Fox games come from a historical evaluation archive. Prior access to withheld answers rules out a blind result. No network calls, KataGo executable, SGF files or GPU are needed. See [the board measurements](OWNERSHIP.md).

Give the AI this folder only, in a clean workspace. Use Python 3.11 or newer with NumPy, pandas, SciPy and scikit-learn. The example runs on CPU.

```
python -m pip install -r requirements.txt
python train.py
python freeze.py
```

The example is a starting point. Develop your own solution before the final freeze. Read [TASK.md](TASK.md) for the interface, fields and scoring. Choose one track in advance. The full track predicts strength and odds. The router track predicts odds only and competes with the production router using the same archived strength estimates.

### Prompt to give the AI

> Read TASK.md and develop the strongest full-track single-player Go strength and engine probability model you can using only this folder. Work offline after the environment is set up. Run both whole-game and player/network-disjoint validation with splits.py. Refit every transformation in each training partition. Include a brief methods note, validation results, inference dependencies and training code separately. Freeze your final model once using freeze.py. Return frozen.zip and its SHA-256. Do not ask for hidden inputs until the operator has recorded that hash.

### Operator

Keep the actual frozen.zip and its digest outside the entrant workspace. Record model name, track, software versions and budget. Review code before inference. Use a fresh directory per entrant. Use Pack 2 for private inference after the submission is committed.

The standard local runner accepts a NumPy-only frozen ZIP or a self-contained Python file. Mark extra SciPy use in advance. The operator records the model hash and scores the submission locally. Pack 2 and Pack 3 stay with the operator while the test is active.
