# Read one player's decisions

**Goal.** Maximize the GoRank 6.4 Ownership score on withheld games. Each invocation reads one side only. A user selects Fox mode or open professional/engine mode. One player's estimate cannot depend on another invocation. Labels measure reference strength, and engine labels concern KataGo networks. Do not interpret the output as proof of assistance.

## What is frozen

Train only on Pack 1. Return your frozen submission and its SHA-256 to the operator. The operator runs inference privately. Full models receive the same fields at training and inference, including the optional ownership channels. The Studio applications are historical references built with additional readings. The supplied starter uses only the contestant interface.

The hidden Fox evaluation covers 929 games and 1,858 sides. Both seats of each game are scored independently. There are 1,668 open sides for the routing audit. A private subset of 286 open sides contributes to the strength score. The operator compares 2,144 primary predictions. The 6.3 grade and Elo rules are retained. Report the release identifier with the result. Use of previous answer keys or withheld records invalidates a blind entry.

## Training

The 6,642 examples cover 3,321 games. There are 1,402 Fox sides, 4,650 professional sides and 590 engine sides. Both sides of a game belong to one development fold. The anonymized player key is for validation and scoring only. Some players or networks recur. This is a historical game holdout. Report both validation schemes from splits.py. Strict validation hashes identities into five groups. For each of the up to fifteen unordered group pairs, exclude every game containing either group from training. Predict that group pair once. This reduces the training sample and tests new players or networks. Grouping by game alone permits identity overlap. Do not use player, game, row order, side, fold, case token or label-derived lookup tables as prediction features.

```python
from kit import read
case, mode, x = next(read())
print(mode, list(x), len(x["loss100"]))
```

Join by case. Arrays are chronological and represent the target player only. Fox retains its available decisions. Open examples each contain 48 decisions, six contiguous decisions from the middle of each of eight consecutive game intervals after omitting the first ten and final two target decisions. Treat neighboring blocks as separated by an unknown number of moves. Every game, including longer games, remains eligible. Raw duration and sampling indices are withheld. Each channel has its own quantization in schema.json and is decoded to natural units. Log probabilities use base e. Use decision content. Do not infer sources from file representation, observation coverage, termination behavior or collection artifacts. Position context necessarily depends on prior play. Inference must be deterministic with no external services, external lookups, training, remembered examples, state across calls, test-set statistics or reconstruction of pairs. No use of previous GoRank releases, their answers, or other benchmark data.

### Measurements

The original scalar fields are one-dimensional float32 arrays. Set `OWNERSHIP = True` in model.py to receive the additional board map and five summaries listed in [OWNERSHIP.md](OWNERSHIP.md). To load them in development, call `kit.read(ownership=True)`. Keep the same flag for fitting and inference. The 19×19 forecast is indexed by decision first, row second and column third. The original scalar-only contract remains available by omitting the flag. Each channel is rounded in its own units, as recorded by the scales in schema.json. Values are already converted back to natural units. The profiles use natural logarithms. Larger log probabilities indicate more likely moves.

| Channels | Interpretation |
|---|---|
| loss100, winloss100 | Mover's score loss in points and win probability loss in percentage points at 100 visits. Negative means the new assessment improved |
| rank100, share100 | Search rank starting at zero, 18 pools low or unlisted choices, and the played move's visit share |
| policy, h3, h9 | Played log probability under the engine, HumanSL 3d and 9d |
| h9rank | HumanSL 9d played rank, zero based and capped at 60 |
| best, entropy, h9best, h9entropy | Fox only. Maximum log probability and entropy under the engine and HumanSL 9d |
| loss400, winloss400, rank400, share400 | Open only. Same search summaries as 100 visits |
| h2023, h2018, pre9, h6, h1k, h5k | Open only. HumanSL played log probabilities for pro 2023, pro 2018, pre-AI 9d, 6d, 1k and 5k |

### Interface

Supply a single model.py. Its TRACK is either "full" or "router". Define load(files) returning a callable predict(mode, x). The files mapping contains the frozen asset names and their bytes. Inference must work with just the submitted archive and declared Python dependencies. No data files are accessible to model code by contract. Load serialized parameters in memory and never execute downloaded content. Declare additional dependencies to the operator before freezing.

- **Full** returns a finite pair (Elo, p_bot) for every example. Use the supplied Elo units directly. Fox grades run from −17 for 18k through 0 for 1k to 9 for 9d. The centers in score.FOX include the +449 bridge. Engine labels already include +400. Professional Elo is unshifted. In Fox mode return the Elo anchor of the chosen grade with zero bot probability. Use fox_grade.anchor(g). Both runner and grader map continuous Fox values to the nearest anchor with midpoint ties toward the weaker grade. In open mode return a probability in [0,1].
- **Router** receives only open cases and returns one float in [0,1]. The official comparison routes at 0.5 using fixed expert forecasts. Also report the 0.8 policy and probability-weighted blend. For development compare out-of-fold false flags, misses and Brier loss. The private branch estimates are unavailable during training.

Keep trained weights next to model.py. Running python freeze.py includes weights.npz by default. To use other assets run python freeze.py weights.json extra.npz with your own file names. Use weights.npz for the supplied starter. Only the model module and the specified assets go inside frozen.zip. Do not include training data, private paths or credentials. The freeze command refuses to overwrite an existing submission. Changing code or weights after receiving part 2 invalidates the run.

### Score

The base score uses a geometric mean with a five-point floor per component. The weights are 30% professional strength, 25% Fox strength, 15% engine strength, 10% extrapolation, 10% ordering and 10% classifier quality. It is a point score out of 100. Use the full precision in score.py. For development call evaluate(truth, predictions) on concatenated held-fold predictions as in train.py. Report the full result and the simple per-side metrics. Fit supervised transformations inside each training fold. Stack using inner folds.

Rating bands are weighted equally, then players within each band, then appearances. For Fox, see [the 6.4 scoring rules](SCORING.md). Grade-derived RMSE, direct exact credit and a symmetric slope penalty apply. Professional and engine reports still use the worse of raw and slope-adjusted errors and hits. Extrapolation tests 3700+ pros and 6200+ engines. Ordering applies at gaps of at least 100 Elo. Detection combines classification at 0.5 with Brier loss, balancing three human and two engine groups. The weak-engine cutoff is 4000 after translation. Additional audit cases measure classification only. All hidden inputs must be scored, with no indication of which enter the primary ranking.


### Individual attribution

For the same games as the ordering component, let g be the reference Black minus White rating, and z the difference between predictions made independently. Include |g| >= 100 Elo. For each game compute q = max(0, 1 - |z - g| / |g|). Average q within professionals and within engines, then take the simple mean Q of those two results. Same-grade Fox games remain in the base score only. Ties and reversals get zero credit. Predicting 50% or 150% of the true difference earns half, 100% earns full credit and 200% earns zero. A common shift cannot change q. It still affects absolute accuracy.

**Official total = base score × (0.90 + 0.10 Q).** The 10% maximum relative deduction is fixed in advance. Use score.evaluate, which returns total, base, pair, parts, metrics and unweighted_raw_rmse. Never round before applying the factor. A reference-label oracle with correct source probabilities gets 100. This measures agreement with strength labels, with no assumption that those labels are uniquely identifiable from one game.

The router track uses a hard decision at p_bot >= 0.5 with archived strength estimates. The full track must make its own estimates. Compare entries within track and edition. The operator checks subsets with common settings, unseen targets and unfamiliar pairs. These groups overlap. The games contain one engine family, repeated players and possible residual differences in settings. Use a clean workspace. Never tune on the withheld inputs or results.
