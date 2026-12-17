# Comparison-Based Anomaly Detection of Semiconductor Devices

This repository provides the official implementation of
[*Comparison-Based Anomaly Detection of Semiconductor Devices With a Projection-Based Co-Attention
Module*](https://doi.org/10.1109/TSM.2026.3730269) by S. Oh and J. Kim, published in IEEE Transactions on
Semiconductor Manufacturing (vol. 39, no. 4, pp. 867–878, 2026).

A reference image and a test image are encoded by a Siamese ResNet18 encoder. The resulting difference
features are passed to a pixel-wise classification decoder in the first stage and to normalizing flows in the
second stage. The final anomaly map is obtained as the weighted sum of the two branches,
`A = (1 - w) * A_flow + w * A_classification`. Twin-PCA (`twin_pca`) is the proposed method, which uses
the projection-based co-attention, and Twin-vanilla (`twin_vanilla`) and Twin-CCA (`twin_cca`) are its
variants for comparison.

| `--method`     | Comparison of reference and test features |
|----------------|-------------------------------------------|
| `twin_vanilla` | difference map                            |
| `twin_cca`     | channel co-attention                      |
| `twin_pca`     | projection-based co-attention (proposed)  |

## Results

The tables below report the AUPR and F1-max (%) of the final anomaly maps obtained with the trained models.
The best value in each column is shown in bold. In the cross-domain setting, a model trained on one dataset
is evaluated on the other.

**Same domain**

| `--method`            | wafer                 | chip_side             | ball_side             |
|-----------------------|-----------------------|-----------------------|-----------------------|
| `twin_vanilla`        | 95.62 / 89.26         | 73.09 / 70.63         | 82.49 / 77.44         |
| `twin_cca`            | 96.65 / 91.89         | 77.43 / 74.33         | 84.65 / 79.30         |
| `twin_pca` (proposed) | **97.19** / **93.36** | **77.77** / **74.51** | **85.38** / **80.15** |

**Cross domain**

| `--method`            | chip_side → ball_side | ball_side → chip_side |
|-----------------------|-----------------------|-----------------------|
| `twin_vanilla`        | 81.33 / 77.86         | 43.67 / 45.99         |
| `twin_cca`            | 82.63 / 79.17         | **48.91** / 51.00     |
| `twin_pca` (proposed) | **83.34** / **79.36** | 47.01 / **52.29**     |

<details>
<summary>Results of each branch and the weights <code>w</code></summary>

**AUPR and F1-max of the classification branch**

| `--method`            | wafer         | chip_side     | ball_side     | chip → ball   | ball → chip   |
|-----------------------|---------------|---------------|---------------|---------------|---------------|
| `twin_vanilla`        | 95.04 / 88.81 | 70.80 / 68.60 | 79.71 / 73.65 | 78.99 / 75.72 | 41.10 / 43.35 |
| `twin_cca`            | 95.09 / 90.75 | 73.99 / 69.94 | 82.27 / 77.40 | 79.18 / 74.43 | 23.88 / 31.36 |
| `twin_pca` (proposed) | 96.39 / 93.17 | 75.45 / 72.13 | 83.60 / 78.09 | 80.94 / 77.52 | 34.14 / 38.56 |

**AUPR and F1-max of the normalizing flow branch**

| `--method`            | wafer         | chip_side     | ball_side     | chip → ball   | ball → chip   |
|-----------------------|---------------|---------------|---------------|---------------|---------------|
| `twin_vanilla`        | 89.69 / 83.96 | 25.87 / 26.69 | 46.54 / 46.78 | 49.51 / 48.68 | 19.35 / 23.87 |
| `twin_cca`            | 94.66 / 88.52 | 30.78 / 35.90 | 67.76 / 69.25 | 51.75 / 54.11 | 42.89 / 49.47 |
| `twin_pca` (proposed) | 94.58 / 89.53 | 33.61 / 37.52 | 71.12 / 70.14 | 55.98 / 55.46 | 47.01 / 52.29 |

**Weight `w` of the final anomaly map**

| `--method`            | wafer | chip_side | ball_side | chip → ball | ball → chip |
|-----------------------|-------|-----------|-----------|-------------|-------------|
| `twin_vanilla`        | 0.08  | 0.78      | 0.66      | 0.74        | 0.73        |
| `twin_cca`            | 0.08  | 0.70      | 0.61      | 0.67        | 0.02        |
| `twin_pca` (proposed) | 0.05  | 0.76      | 0.65      | 0.69        | 0.00        |

Unless `w` is specified with `--w`, it is determined by a grid search that maximizes the AUPR on the test set.
The values obtained without this option may therefore differ slightly from those reported above.

</details>

## Usage

### Installation

The required packages are installed as follows.

```bash
pip install -r requirements.txt
```

### Training and testing

Each method is trained in two stages and then evaluated as follows.

```bash
python main.py stage1 --method twin_pca --data chip_side    # classification branch
python main.py stage2 --method twin_pca --data chip_side    # normalizing flows
python main.py test   --method twin_pca --data chip_side    # test
python main.py test   --method twin_pca --data chip_side --test_data ball_side    # cross-domain test
python main.py benchmark --method twin_pca                  # model size, latency, GPU memory
```

When `--save_maps` is specified, one figure is saved for each test patch. Each figure presents, from left to
right, the reference image, test image, ground truth, score map, and prediction.

All settings and hyperparameters are defined in `config.py`. The data and output folders can be changed with
`--data_root`, `--syn_root`, and `--out_root`.

### Scripts

The scripts below perform both training stages, testing, and the cross-domain evaluation between `chip_side`
and `ball_side` in sequence. The first command runs a single method, whereas the second runs all three methods.
Both use GPU 0 and can be terminated with Ctrl+C.

```bash
bash scripts/paper/twin_pca.sh wafer
bash scripts/paper/run_all.sh
```

### Outputs

The results are saved in the following structure.

```
<out_root>/<data>/<method>/run<N>/
├── stage1_classification.pt, stage2_nf.pt    checkpoints
├── training logs
└── test_<data>/
    ├── results.txt                           AUPR and F1-max of each branch
    ├── w_search.csv                          grid search of w (without --w)
    ├── pr_curves.png, score_histogram.pdf
    └── maps/patches/{good,defect}/           figures (with --save_maps)
```

## Trained models and test results

The trained models of all methods and their test results can be downloaded from the links below.

| File | Size |
|------|------|
| [trained_models.zip](https://www.dropbox.com/scl/fi/algc45tho0osdudedl1yn/trained_models.zip?rlkey=dy9hy2a225kxsmj7ue1oy4mt8&st=0x1j1cu5&dl=1) | 17.6 MB |
| [test_results.zip](https://www.dropbox.com/scl/fi/lyoenki4433f90o4jys72/test_results.zip?rlkey=n1i7xm3drpjcz2nvc6lonqw58&st=ssz2lf32&dl=1) | 1.9 GB |

The first archive contains the two checkpoints of each method and dataset. The second archive contains the
numerical results, plots, and figures of all the tests reported above.

After `trained_models.zip` is extracted into the parent folder of this repository, the models can be evaluated
with the following command.

```bash
OUT=../trained_models STAGES="test cross" bash scripts/paper/run_all.sh
```

The seeds used to train these models are listed in `SEEDS` in `config.py` and are applied by the scripts.

## Data

The Semi-AD dataset is publicly available on [IEEE DataPort](https://doi.org/10.21227/6qwm-ta25). It can also
be downloaded from the links below.

| File | Size |
|------|------|
| [semi-AD.zip](https://www.dropbox.com/scl/fi/tpjw0ovu5w1qt2qg6vsgh/semi-AD.zip?rlkey=6jam5xgcgp9ggso42uujzwqio&st=seqj83s8&dl=1) | 4.9 GB |
| [semi-AD_syn.zip](https://www.dropbox.com/scl/fi/piizmmzehs46l82r6sfdb/semi-AD_syn.zip?rlkey=mfst8l9lv6lj8egavf6gzcyzq&st=p5xn1xmm&dl=1) | 8.2 GB |

Both files should be extracted into the parent folder of this repository, which is the default location of
`data_root` and `syn_root`. The datasets are organized as follows.

| `--data`    | dataset folder           | evaluated on                     |
|-------------|--------------------------|----------------------------------|
| `chip_side` | `IC_substrate/chip_side` | full chips stitched from patches |
| `ball_side` | `IC_substrate/ball_side` | full chips stitched from patches |
| `wafer`     | `Wafer/patterned`        | patches                          |

```
<data_root>/<dataset folder>/pair_set/{train,test}/<type>/*.png     reference | test | two masks
```

Here, `<type>` denotes either `good` or a defect type. Each image file contains the reference image, test image,
and their two masks arranged side by side. The first stage is trained with the stored synthetic sets in
`syn_root`, and new sets can be generated with `generate_synthetic_defects.py`.

## Citation

If this code or the dataset is useful for your research, please consider citing the following paper.

```bibtex
@article{oh2026comparison,
  title   = {Comparison-Based Anomaly Detection of Semiconductor Devices With a Projection-Based Co-Attention Module},
  author  = {Oh, Seungmi and Kim, Jeongtae},
  journal = {IEEE Transactions on Semiconductor Manufacturing},
  volume  = {39},
  number  = {4},
  pages   = {867--878},
  year    = {2026},
  month   = nov,
  doi     = {10.1109/TSM.2026.3730269}
}
```

## Acknowledgments

Parts of this code are based on the following open-source projects. We sincerely thank the authors for making
their work publicly available.

- [CFlow-AD](https://github.com/gudovskiy/cflow-ad)
- [CS-Flow](https://github.com/marco-rudolph/cs-flow)
- [DRAEM](https://github.com/VitjanZ/DRAEM)
