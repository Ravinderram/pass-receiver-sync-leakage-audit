"""Fold file, architecture notes and parameter table."""
import p3train as T
from p3core import *
n = {m: len(match_arrays(m, 0.0)["y"]) for m in MATCHES}
dump(f"{ROOT}/fold_definitions.json", [dict(fold=k, test_match=split(k)[2], validation_match=split(k)[1], training_matches=split(k)[0], pretraining_matches=split(k)[0], passes=dict(training=sum(n[m] for m in split(k)[0]), validation=n[split(k)[1]], test=n[split(k)[2][0]])) for k in FOLDS] + [dict(fold="original split (secondary)", test_match=ORIG["test"], validation_match=ORIG["validation"], training_matches=ORIG["training"])])
m = T.PassReceiverNet(); R = "layer,shape,parameters\n" + "".join(f"{k},{' x '.join(map(str, p.shape))},{p.numel()}\n" for k, p in m.named_parameters()); atomic(f"{ROOT}/model_parameter_summary.csv", "\ufeff" + R + f"total,,{T.count_params(m)}\n")
atomic(f"{ROOT}/model_architecture_summary.md", f"""# Model architecture

The class `PassReceiverNet` in `step8_model.py` is used without any change. It has **{T.count_params(m):,} parameters**.

| Step | What it does | Output for one pass |
|---|---|---|
| Input | 13 time steps, 23 objects, 11 features | 13 x 23 x 11 |
| Shared GRU | one layer, input 11, hidden 64; the same weights for every object; last hidden state | 23 x 64 |
| Attention | one block, 4 heads of 16, no dropout | 23 x 64 |
| Residual and normalisation | LayerNorm(h + attention) | 23 x 64 |
| Head | Linear 64 to 64, ReLU, Linear 64 to 1, on the ten team-mate places only | 10 scores |
| Masked softmax | places without a player get a score of -1e9 | 10 probabilities |

There is **no feed-forward block after the attention and no dropout**. A figure or text that shows a complete transformer block does not describe this model.

## Geometric bias
For every pair of objects i and j, `[dx/50, dy/50, distance/50]` goes through Linear 3 to 16, ReLU, Linear 16 to 4. The four numbers are added to the attention scores of the four heads. The positions are those of the last time step.

**Known problem, kept on purpose.** The bias uses the *standardised* positions, not metres:

- Between two players dx is (x_i - x_j) / sd_x and dy is (y_i - y_j) / sd_y. The two axes have different scales, so the "distance" is a stretched distance, not a distance on the pitch.
- Between a player and the ball dx is x_i / sd_x,player - x_ball / sd_x,ball minus the difference of the two scaled means. It is not a distance: an object standing exactly on the ball does not in general give zero.
- The values are divided by 50 again although they are already of size 1. The inputs of the small network are therefore about 0.02 to 0.1, and the bias starts weak.

- Because these inputs are so small, the ReLU units of the small network hardly ever switch between two objects of the same pass at the start of training. The bias then starts as an almost linear function of dx, dy and the stretched distance. The tests show it: the gradient of `edge.0.bias` is practically zero in an untrained network.
- `edge.2.bias` (4 numbers) and `head.2.bias` (1 number) add the same value to all scores and are removed by the softmax. They have no effect on any prediction, so 35,904 of the 35,909 parameters can matter.

The network can partly learn around this, because the features also hold true distances to the ball and to the nearest opponent (features 10 and 11 are not standardised). Correcting it would create a different model. This phase keeps the original model; the manuscript should describe the bias as it is.

## Masks
Team-mate places without a player are hidden in the attention and in the output. The passer is not a candidate, because only places 1 to 10 are scored. Opponents and ball are not scored.

{chr(10).join('- `' + k + '`: ' + str(tuple(p.shape)) for k, p in m.named_parameters())}
""")
print(R)
