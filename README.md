# OpenVaccine: Dual Pretrained Features and Model Ensemble

This project predicts five experimental measurements at each RNA nucleotide. Its pipeline combines pretrained RNA representations, three complementary prediction heads, and a machine-learning ensemble trained on out-of-fold (OOF) predictions.

## 1. Pretrained RNA models

### RibonanzaNet

RibonanzaNet is an RNA sequence and structure-aware pretrained encoder. In this project, it produces a 256-dimensional representation for each nucleotide. Its pretrained weights initialize the encoder, which is first frozen and then fine-tuned on the prediction task. The default training schedule freezes the encoder for three epochs before unfreezing it.

### ERNIE-RNA

ERNIE-RNA is a pretrained RNA language model. This project extracts its layer-11 nucleotide representations, with 768 features per nucleotide, and saves them as per-sequence `.npy` files. These embeddings are cached and remain fixed during downstream model training.

### Asymmetric feature fusion

With the default `--features concat`, the two representations are normalized separately and concatenated:

```text
RibonanzaNet: 256 features ── fine-tuned ─┐
                                          ├── 1024 features per nucleotide
ERNIE-RNA:    768 features ── cached/fixed┘
```

This is asymmetric use of the pretrained models: RibonanzaNet adapts to the supervised task, while ERNIE-RNA provides a fixed complementary representation. The combined representation is passed to each prediction head.

## 2. Three prediction architectures

All three heads receive a tensor shaped `[batch, sequence_length, input_features]` and predict five values per nucleotide, producing `[batch, sequence_length, 5]`. With `concat`, `input_features` is 1024.

### Linear

`model.linear` applies the same linear transformation independently at each nucleotide position:

```text
input features → Linear(input_features, 5) → five predictions
```

It is the simple per-position baseline. It does not add additional sequence or graph propagation inside the prediction head; contextual information may already be present in the pretrained embeddings.

### CNN

`model.cnn` first projects each nucleotide's input features to 128 hidden channels with a 1×1 convolution. It then applies ten residual convolution blocks, using dilation rates `1, 2, 4, 8, 16` twice. Each block uses LayerNorm, a width-5 dilated convolution, GELU, dropout, a width-3 convolution, and a residual connection. A final 1×1 convolution maps hidden channels to five outputs.

Dilated convolutions let the head combine information across a wide sequence context without pooling or changing sequence length.

### GNN

`model.gnn` first maps each nucleotide to a 256-dimensional node representation. Each of its three message-passing layers combines the current node with its left and right sequence neighbors. By default, it also aggregates:

- the nucleotide paired to it in the dot-bracket structure;
- a BPP-weighted sum of nucleotide representations, using the base-pair probability matrix.

The concatenated messages are transformed by a linear layer, LayerNorm, GELU, and dropout. The final MLP maps each node representation to five outputs. The default `graph="all"` uses both pairing and BPP relations; this head requires structure data and BPP matrices.

## 3. KMeans-Ridge-XGBoost ensemble

The `model.ensemble.kmeans_ridge_xgb` head combines the three base-model predictions in three steps. The ensemble is fitted separately for each target value, using the base models' OOF predictions as input features. It does not consume RNA sequences or pretrained embeddings directly.

### Step 1: describe each prediction profile

For one target and one nucleotide position, the ensemble takes the vector of predictions from the selected base models. It derives clustering features from:

- the mean prediction across models;
- the standard deviation across models;
- the difference between the first model prediction and each remaining model prediction.

These features describe the prediction pattern: whether models agree, disagree, or produce systematically different values. They are standardized before clustering.

### Step 2: cluster profiles and fit Ridge models

KMeans assigns each position to a prediction-profile cluster. The default number of clusters is four. For each cluster, a Ridge regression is fitted on the original base-model prediction vector to predict the target value.

Small clusters use a global Ridge fallback when they contain fewer than 50 positions or fewer than five distinct RNAs. This avoids fitting an unstable local model on too little data.

The resulting KMeans-Ridge prediction is therefore adaptive: different groups of prediction profiles can use different Ridge coefficients.

### Step 3: correct residuals with XGBoost

The XGBoost corrector learns the residual left by KMeans-Ridge:

```text
residual = observed target - KMeans-Ridge prediction
final prediction = KMeans-Ridge prediction + XGBoost residual correction
```

To create residual targets without directly fitting and evaluating on the same rows, the implementation generates inner-fold predictions within the outer training data. XGBoost is trained on those cross-fitted residuals and the base-model prediction vectors.

### Leakage-aware OOF evaluation

The base models first produce five-fold OOF predictions. For ensemble evaluation, each outer fold's meta-model is trained on clean OOF rows from the other folds and evaluated on the held-out fold. The final ensemble used for test prediction is then fitted using all eligible clean OOF rows. This separates ensemble evaluation from the data used to fit that fold's ensemble.

The selectable script is:

```text
model.ensemble.kmeans_ridge_xgb
```

Related alternatives include `model.ensemble.mean`, `model.ensemble.ridge`, `model.ensemble.ridge_xgb`, and `model.ensemble.kmeans_ridge`.

## 4. Quick start

Run commands from the directory containing `project/`. The default paths are relative to the current working directory.

### Prepare inputs

The default `concat` setup expects:

```text
raw/train.json
raw/test.json
raw/sample_submission.csv
raw/bpps/<RNA_ID>.npy
weights/RibonanzaNet.pt
cache/ernie/<RNA_ID>.npy
```

Generate ERNIE-RNA caches using its official repository and checkpoint. For example:

```bash
python project/cache_ernie.py \
  --repo ERNIE-RNA \
  --data-dir raw \
  --output-dir cache/ernie
```

### Run the full pipeline

```bash
python project/run.py --stage all \
  --output-dir runs/ensemble \
  --ensemble model.ensemble.kmeans_ridge_xgb
```

Or run each stage separately:

```bash
python project/run.py --stage train --output-dir runs/ensemble
python project/run.py --stage fit --output-dir runs/ensemble \
  --ensemble model.ensemble.kmeans_ridge_xgb
python project/run.py --stage predict --output-dir runs/ensemble
```

The default training heads are Linear, CNN, and GNN. To select a subset for the ensemble, pass `--ensemble-models`; for example:

```bash
python project/run.py --stage fit --output-dir runs/ensemble \
  --ensemble model.ensemble.kmeans_ridge_xgb \
  --ensemble-models model.linear model.gnn
```

The final submission is written to `runs/ensemble/submission.csv`. Model checkpoints, OOF predictions, ensemble configuration, and analysis files are saved under the experiment directory.
