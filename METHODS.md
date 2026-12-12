# Methods Documentation: CIEG-DT

## Model Architecture
The CIEGDT framework follows a multi-stage pipeline:
1. **Transformer Encoder**: Processes Arabic text to obtain token-level representations $H$.
2. **Evidence Extractor**: Learns label-specific token importance distributions $\alpha_{i,l}$.
3. **Graph Builder**: Constructs an instance-specific label graph $A_{inst}$ using evidence-aware label node features.
4. **Uncertainty Fusion**: Fuses $A_{inst}$ with a global co-occurrence graph $A_{global}$ based on the model's predictive entropy.
5. **Graph Refinement**: Propagates features through $L$ graph layers to refine label logit predictions.
6. **Dynamic Thresholding**: Predicts sample-specific thresholds $\tau_{i,l}$ for final prediction.

## Core Implementation Details & Limitations

### Evidence-Masked Intervention
“The intervention module is mask-based. It removes high-evidence tokens from the input and measures the model’s sensitivity to those removals. It does not generate fluent or semantically controlled Arabic counterfactual text.”

### Evidence Scores
“The evidence scores are latent model-derived evidence distributions. They are not supervised human rationales and should be interpreted as diagnostic evidence visualizations rather than guaranteed human-interpretable explanations.”

### Global Graph Prior & Bias
“The global graph is a training-set co-occurrence prior. It may encode dataset-specific label-frequency and co-occurrence biases. Therefore, graph regularization is treated as a soft prior and must be validated through ablations.”
We implement safeguards such as detaching the global graph during regularization and monitoring the `graph_loss_ratio_to_bce`.

### Dynamic Thresholding
“Dynamic thresholding is evaluated against a fixed 0.5 threshold. Test labels must never be used to tune thresholds.”
We implement a `regularize_to_base` flag to keep thresholds stable near 0.5 and report metrics for both methods.

### Scorer Modes
We support two evidence scoring mechanisms:
- **Direct Mode**: $S = W H + b$, mapping hidden states directly to label scores.
- **Projected Mode**: $S = W_2 (\text{GELU}(W_1 H + b_1)) + b_2$, allowing for a latent evidence dimension $d_{evid}$.

## Loss Function
The total loss is defined as:
$$ \mathcal{L}_{total} = \mathcal{L}_{BCE} + \lambda_g \mathcal{L}_{graph} + \lambda_e \mathcal{L}_{evid} + \lambda_{int} \mathcal{L}_{interv} + \lambda_\tau \mathcal{L}_{thr} + \lambda_c \mathcal{L}_{cal} $$
Each $\lambda$ is configurable via `configs/base.yaml`.
