# Looped Trajectory-Level OEA

Given a window of observations, the model estimates a direct-root probability for each channel and an anomaly probability for each time step. A channel affected by propagation can therefore contribute to the system’s anomaly score while receiving a lower root score. Both tasks train from labels. Inference consumes observations, physical timestamps and validity masks.

## Inputs and tokenization

Let $X$ have shape $[B,T,N]$, with an observation mask of the same shape, row validity $[B,T]$, channel validity $[B,N]$ and a clock $[B,T]$. Right-pad the time axis to $P=\lceil T/8\rceil$ non-overlapping patches. Concatenate eight cleaned values, eight observed bits and eight valid-row bits to obtain $u_{ip}$. A valid patch $M_{ip}=1$ contains at least one valid observation of channel $i$. Invalid rows and channels contribute no observations. Mask invalid patch states to zero after every state update.

$$
F_{a,b}(u)=W_ru+b_r+W_2\,\mathrm{GELU}(W_1u+b_1)+b_2,\qquad
H^0_{ip}=M_{ip}F_{24,192}(u_{ip}).
$$

The nonlinear hidden width is $b$. Zero-initialize its last weight and bias. All other affine weights use Xavier uniform, biases start at zero, and LayerNorm uses unit scale and zero bias. Initialize each channel’s residual trajectory using one scalar over its valid patches and 192 features:

$$
E^0_i=\frac{H^0_i}{\|H^0_i\|_F/\sqrt{192\max(1,\sum_p M_{ip})}+10^{-6}} .
$$

For each patch, average real clock offsets from the first valid row, divide by eight times the median positive adjacent real-row gap in the prefix up to that patch, and apply sinusoidal frequencies with base 10,000. Use a unit gap when the prefix has no positive gap. This position encoding enters only the temporal Q/K inputs. [Tokenizer and prefix clock](../shifted_attention/model.py)

## Four blocks and two loops

The default stream width is 192, with six heads of width 32. Instantiate four independent blocks $B_0,B_1,B_2,B_3$, each with its own attention, normalization and FFN parameters. For $r=0,\dots,7$,

$$
(H^{r+1},E^{r+1})=B_{r\bmod 4}(H^r,E^r;M,\tau).
$$

The second pass starts at $(H^4,E^4)$. The full trajectory is differentiable, and the two terminal losses train both uses of each block. Each application recomputes its evidence.

1. **Time attention.** Within each channel, perform six-head scaled dot-product attention over valid patches $q\le p$. With $Y=\mathrm{LN}(H^r)$, project Q and K from $Y+\mathrm{PE}$ and V from $Y$. Add the output to $H^r$ to form $Z$.
2. **Cross-channel history.** Project Q and K from $\mathrm{LN}(Z)$ and V directly from $Z$, using bias-free linear maps. For a valid target $(i,p)$, the source set is $\mathcal J_{ip}=\{(j,q)\mid j\ne i,\ q<p,\ M_{jq}=1\}$. For each head separately, compute
   $$
   \alpha^r_{ip,jq}=\operatorname{softmax}_{(j,q)\in\mathcal J_{ip}}
      \bigl(Q^r_{ip}\cdot K^r_{jq}/\sqrt{32}\bigr),\qquad
   c^r_{ip}=\sum_{(j,q)\in\mathcal J_{ip}}\alpha^r_{ip,jq}V^r_{jq}.
   $$
   Each source token has its own logit in a joint denominator. An empty source set yields a zero context and zero attention gradient.
3. **Observation-state update.** In each head, project the recipient’s own current value onto its context,
   $$
   g^r_{ip}=\frac{\langle V^r_{ip},c^r_{ip}\rangle}{\|c^r_{ip}\|^2+\epsilon}c^r_{ip},\qquad
   U=Z+W_O\operatorname{concat}_h g^r_h,\qquad
   H^{r+1}=U+\mathrm{FFN}(\mathrm{LN}(U)).
   $$
   The cross-channel output map has no bias. The FFN is $192\to768\to192$ with GELU.
4. **Trajectory residual.** Use the same contexts and retain the ordering of head coordinates across applications. For one sample, channel and head, concatenate valid patches into trajectories $E,C$. Fit a single ridge coefficient over all valid patches and head coordinates, then subtract the fitted trajectory:
   $$
   \beta^r=\frac{\langle E^r,C^r\rangle_F}{\|C^r\|_F^2+\epsilon},\qquad
   E^{r+1}=E^r-\beta^r C^r,\quad \epsilon=10^{-6}.
   $$
   $H^{r+1}$ depends on $H^r$. $E^{r+1}$ depends on $H^r,E^r$. Consequently, fixing all $H$ states fixes all routing for that window. The residual regression is window-wide. The point decoder reads $H$ alone. At a single channel or first patch the missing cross-channel context contributes zero.

## Terminal readouts

| Output | Input and pooling axis | Decoder |
|---|---|---|
| Root score $[B,N]$ | Concatenate $H^8,E^8$. Four shared learned seeds pool the 384-wide valid patches of each channel across time. | Concatenate the four summaries and apply $F_{1536,384}$, LayerNorm and one affine score. |
| Anomaly score $[B,T]$ | Expand each $H^8$ patch with a $192\to8\cdot384$ affine map. Two seeds pool observed channels independently at each time step. | Concatenate both summaries and apply $F_{768,384}$, LayerNorm and one affine score. |

Each PMA uses six heads of width 64. For seeds $S$ and valid memory $U$, compute $Z=S+\mathrm{MHA}(\mathrm{LN}_q S,\mathrm{LN}_{kv}U,\mathrm{LN}_{kv}U)$, followed by $Z+\mathrm{FFN}(\mathrm{LN}_f Z)$. Its feed-forward width is 1,536. Seed entries start with standard deviation 0.02. The readouts mask empty pools and return their validity. The model returns independent logits for roots and points. The default tokenizer has 46,656 parameters, each encoder block has 592,704, the root decoder has 3,106,177 and the point decoder has 3,108,481. Reusing the four blocks across both passes gives 8,632,130 trainable parameters.

## Supervision, selection and calibration

Give the root BCE and point BCE unit weight. The root loss requires a real channel, a known root label, eligibility and at least one observation. The point loss requires a real row, a known anomaly label and at least one observed channel. Each loss divides its logit BCE sum by its own valid-element count across the entire update, including all microbatches and ranks. A task with no eligible labels contributes zero.

Train up to 24,000 optimizer updates with a global batch of 24, AdamW $(0.9,0.95)$, epsilon $10^{-8}$, linear-weight decay 0.05 and gradient clipping at norm 1. Use 3,000 linear warm-up updates to $3\times10^{-4}$, then cosine decay to $3\times10^{-5}$. The primary run uses seed 17. Under CUDA the trainer uses BF16 autocast. The OEA trajectory geometry and normalization statistics accumulate in FP32 during mixed-precision training.

The round-one generator edition has 1.68M training windows. The frozen validation split is divided by generator ancestry into 168,000 selection and 168,000 calibration windows. An ancestor’s descendants stay together. Compare checkpoints every 2,000 updates by the mean of per-window root mAP and pooled point AP, retaining the earlier checkpoint on ties. Eligible root AP windows must contain both an eligible positive and an eligible negative. Calibrate the optional alarm threshold using the 95th percentile of peak anomaly probabilities on known-healthy calibration windows. Evaluate the selected weights on the 336,000-window synthetic test split. The program records selection, calibration, test outputs and the exact ordered training-window digest. [Trainer](../shifted_attention/train.py) · [Source metrics and calibrator](../shifted_attention/validation.py)

## Exact execution and diagnostics

With full observation, each head visits $N(N-1)P(P-1)/2$ legal cross-channel pairs per sample and block application. Execution uses online softmax over tiles and recomputes tile weights during backpropagation. This bounds score-matrix storage. The arithmetic still grows quadratically with both channel and patch count. The default `history_backend="auto"` chooses the Triton kernel when CUDA, Triton, a supported floating dtype, head width and tile size are available. The torch backend is the portable tiled reference and supports float64 comparisons. The official head width is 32 and the default history tile size is 64. The block and point-decoder checkpoint switches enable activation rematerialization during training. [History kernels](../shifted_attention/history_attention.py) · [Serialized model defaults](architecture.json)

Use `model.eval().replay_window(values, observed, clock, channel_valid, row_valid)` to compare three forward paths at the same fixed $H$. The `dynamic` path uses the current contexts. In the second loop, `first_context` substitutes each block’s own first-loop context for its current context. The `first_routing` path uses that block’s first-loop Q/K with its second-loop V. Both interventions recompute $\beta$ on their own updated residual. The output is a dictionary keyed by these three path names, each containing the usual four output tensors. Their anomaly logits and validity are shared. A difference in root rank shows the effect of this internal intervention on the trained model. Establishing a benefit for localization requires labeled held-out events.

The benchmark predictor uses BF16 matrix multiplications with FP32 state on supported CUDA devices and FP32 on CPU. To inspect the evidence for a particular recipient, use `shifted_attention.diagnostics.trace_window(model.eval(), values, observed, clock, channel_valid, queries=[(0, 1, 2)], row_valid=row_valid)`. Each tuple is a zero-based batch, recipient channel and patch index. Each of the eight records contains the selected query’s probabilities per token, channel and lag, plus residual energy, signed same-block context cosines and root logits from the terminal readout applied at that depth. A zero-norm context yields an undefined cosine. Intermediate logits are diagnostics. Only the final depth receives labels. [Diagnostics](../shifted_attention/diagnostics.py)
