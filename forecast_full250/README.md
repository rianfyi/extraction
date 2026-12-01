# Full-250 natural-document forecast robustness check

This reruns the two completed natural-document cells on all 250 members and all
250 same-source non-members at each of the nine registered merge weights. It is
a post-outcome sample-size robustness check on the existing parent pairs, not a
new prospective pair replication.

| Cell | Full-logit AUC-MAE | 95% record-bootstrap CI | Scalar-NLL AUC-MAE | Full minus scalar 95% CI | Predict-1 AUC-MAE |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B | 0.013088 | [0.010372, 0.016045] | 0.065499 | [-0.062930, -0.042885] | 0.074105 |
| Llama-3.2-1B | 0.004204 | [0.002988, 0.005515] | 0.025632 | [-0.024649, -0.018409] | 0.270587 |

The full-logit method therefore remains below 0.05 on both complete samples and
beats scalar endpoint-NLL interpolation with paired intervals excluding zero.
The Qwen result is less optimistic than its earlier deterministic 60/60 subset
(0.006), while the non-saturated Llama curve remains very close (0.004 versus
0.003). The JSON summaries contain all nine actual and forecast values,
additional baselines, fingerprints, and 10,000-replicate intervals.
