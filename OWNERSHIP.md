# Reading the ownership inputs

GoRank 6.4 Ownership · 22 December 2026

Every original decision has an ownership forecast. In a development script use `for case, mode, x in kit.read(ownership=True)`. In the submitted `model.py` set `OWNERSHIP = True` at module scope. The inference runner then supplies the same six additional keys to `predict(mode, x)`. The bundled example opts in. Omitting the flag or setting it to False preserves the older scalar interface. This flag is independent of the full and router tracks.

| Array | Float32 shape | Meaning |
|---|---|---|
| `ownership` | T × 19 × 19 | Forecast immediately before the decision. +1 favours the player being estimated, −1 the opponent. Zero indicates a balanced forecast. |
| `ownership_local` | T | Average forecast in the 5 by 5 square centred at the chosen point, clipped to the board edges. |
| `ownership_local_after` | T | Average over the identical square immediately after the move, still from the mover's perspective. |
| `ownership_delta` | T | Half the sum across the board of the signed change in forecast. |
| `ownership_motion` | T | Half the sum of absolute changes across the board. A transfer from −1 to +1 contributes one. |
| `ownership_settling` | T | Half the change in the sum of absolute ownership. Positive values indicate a more decisive forecast. |

T is the length of the scalar arrays. Open cases have eight groups of six decisions each. The gap between groups is unknown. Fox uses the original available observations. The after values incorporate only the move just played. The network never observes the actual reply for those values. For a pass the local average uses the full board. Never infer that the average covers 25 points at an edge. Each case has its own grid orientation from the eight square symmetries. It is constant across that case. Neither exact played coordinates nor a second full board following a decision are provided.

All inputs come from the same KataGo B6C96 checkpoint `kata1-b6c96-s175395328-d26788732` evaluated directly on a CPU without search. All replays use a 19 × 19 board, 7.5 komi, area scoring, simple ko, no tax and no suicide. If the same colour moved twice, the replay inserted a pass for the missing turn. In the new hidden Fox panel this happened 41 times in 22 games. No synthetic decisions were added to the examples. Source settings, clocks, ratings and results are excluded. Fox scalar fields use the same 100-visit and HumanSL measurements and rounding as the development data.

We round each raw neural output after tanh to the nearest 1/127 before calculating the summaries. Released map cells and local averages have increments of 1/16. The last three fields have increments of one half. Averaging cells of the coarser released grid can therefore give slightly different summaries. Ownership is a network forecast of point control. Neither ownership nor its changes equal the actual final territory, a score loss or a win probability.

Use the new information to evaluate decisions under local or global pressure. For example, compare the price a player pays on moves that produce similar changes in control. The visible shape and phase can still reveal information about duration and make public games recognizable. Inferring the collection site, ruleset or game length as a shortcut, matching opponents, memorizing positions, identifying players and using information from other test calls are outside the task. Predict human or bot play from decisions. The runner cannot prove compliance. Review code and evaluate generalization on disjoint groups.

To retrain the bundled starter on scalars alone, change the module flag to `OWNERSHIP = False` before fitting. Freeze again after any change to the flag or feature definitions.

The raw XZ stream contains T_total × 361 signed bytes in row-major order followed by T_total × 5 little-endian signed 16-bit integers. Cases follow the same order and lengths as the original scalar stream within mode. The schema and the supplied reader specify scaling. Keep the two measurement streams and manifests together.
