# Fromel dataset

## Main Information

The Fromel dataset ([Frömel et al., 2025](https://doi.org/10.1016/j.cell.2025.04.017)) is based on a **lentiviral massively parallel reporter assay (lentiMPRA)** applied to fully synthetic, systematically designed enhancer sequences, rather than sequences sampled from the natural genome. The study was designed to bottom-up dissect the *design principles* of cell-state-specific enhancers during hematopoietic differentiation, by placing individual and paired transcription factor binding sites (TFBS) on random DNA backgrounds and directly measuring the resulting transcriptional activity.

The dataset was designed to:
1. Characterize the **cell-state-specific activity** of synthetic enhancers built from binding sites of 38 key hematopoietic transcription factors (TFs)
2. Dissect how **binding site number, affinity, spacing, orientation and combinatorics** determine activator/repressor behavior
3. Compare enhancer grammar rules between **primary hematopoietic stem/progenitor cells (HSPCs)** and the **K562** leukemia cell line
4. Train models to predict cell-state-specific regulatory activity from sequence, including on held-out genomic, synthetic and computationally-generated enhancers

### Experimental Design

The study tested **64,400 fully synthetic DNA sequences** in a single lentiMPRA experiment, including:

*   **Library A:** Binding sites (1-6 repeats) for a single TF out of 38 factors, placed on random DNA at systematically varied spacing, orientation, arrangement and affinity
*   **Library B:** All pairwise combinations of 10 central hematopoietic TFs (lineage master regulators and "heptad" factors), with 1 or 3 sites per factor
*   **Library C:** A broader sweep of 861 pairwise TF combinations (42 TFs total), sampled more sparsely across the design space
*   **Additional HSPC libraries:** Further sequence sets used for training/validation and as held-out test collections, including natural **genomic** elements, additional **synthetic** combinatorial designs, and **computationally generated** enhancers optimized for cell-state specificity
*   **Random DNA controls:** Included throughout to establish baseline activity for calling activation/repression

Constructs were delivered via a lentiviral MPRA vector into primary **mouse hematopoietic stem/progenitor cells (HSPCs)**, differentiated *ex vivo* under pan-myeloid/erythroid conditions, and FACS-sorted into **seven distinct progenitor cell states**. All libraries were additionally screened in the human leukemia cell line **K562** for comparison between primary and cancer cell contexts.

### Dataset Composition

The processed dataset comprises two cell-type views:

*   **HSPC:** synthetic enhancer activity measured across **7 cell states** (`State_1M` … `State_7M`), assembled from multiple libraries (`libA`, `libB`, `libC`, `libF`, plus dedicated held-out test libraries `libD`, `libG`, `libH`)
*   **K562:** synthetic enhancer activity measured in a **single cell state** (`State_9K`), assembled from separate K562-specific library variants (differing by promoter/backbone context, e.g. `minP.tra`, `minP.int`, `minCMV.tra`)

The raw data is stored in **long format**, with one row per (sequence, cell state) pair; the dataset class **pivots** this into a **wide format**, so that each unique sequence becomes one sample with a vector of per-cell-state activity values as its target (7 values for HSPC, 1 value for K562).

Data is split into training, validation and test sets using **string-typed folds** (`'0'`-`'8'` = train, `'9'` = val, `'10'` = test), following the original study's cross-validation scheme. For HSPC, three additional **held-out test collections** are available outside the regular fold scheme: natural **genomic** enhancers, further **synthetic** combinatorial designs, and **computationally generated** enhancers.

See [Usage Example](https://github.com/autosome-ru/MPRA-MNIST/tree/main/mpramnist/Fromel2025) for detailed usage example and training.

## Tasks

### Regression

### Calculation of Regulatory Activity

The regression task involves predicting a vector of scalar values representing the **normalized enhancer activity** of each synthetic sequence, one value per assayed cell state (7 for HSPC, 1 for K562).

**Key steps from the original study:**
1. **Replicate measurements:** Barcoded reporter activity was measured across independent lentiviral integrations and replicate infections
2. **Normalization:** Raw RNA/DNA barcode read ratios were normalized per replicate (`norm.1.raw`, `norm.2.raw`)
3. **Adjustment:** Normalized values were further adjusted relative to random-DNA baseline activity per replicate (`norm.1.adj`, `norm.2.adj`)
4. **Averaging:** Replicate values were averaged to obtain per-(sequence, cell state) summary statistics (`mean.norm.raw`, `mean.norm.adj`), the latter used as the default regression target

### Data Representation

```
Seq	CRS	Library	clusterID	source	fold	norm.1.raw	norm.2.raw	norm.1.adj	norm.2.adj	mean.norm.raw	mean.norm.adj
---------------------------------------------------------------------------------------------------------
gctattgtgg...	LibA.Seq1	LibA	State_1M	HSPC.libA.DATA	10	-0.886256860751833	-0.613136354937255	-0.374034514460148	-0.126065349942513	-0.749696607844544	-0.244353683412811
gaagttattc...	LibA.Seq10	LibA	State_1M	HSPC.libA.DATA	2	-0.513434564514898	-0.0719703373848283	-0.0012122182232127	0.415100667609914	-0.292702450949863	0.21264047348187
ataaaacaaa...	LibA.Seq1000	LibA	State_1M	HSPC.libA.DATA	1	0.653250616674522	0.880745874623808	1.16547296296621	1.36781687961855	0.766998245649165	1.2723411700809
...
```

**Column descriptions:**
*   `Seq`: Full nucleotide sequence of the synthetic construct. Mixed-case entries mark inserted TF binding site motifs (upper-case) embedded in random background DNA (lower-case); the dataset can optionally upper-case everything via the `upper_seq` parameter
*   `CRS`: Unique candidate regulatory sequence identifier (e.g. `LibA.Seq1`)
*   `Library`: Library the sequence belongs to (e.g. `LibA`, `LibB`, `LibC`, ...), determining its design type (single-factor, factor-pair, held-out test set, etc.)
*   `clusterID`: FACS-sorted cell state this row's measurement corresponds to (e.g. `State_1M` … `State_7M` for HSPC, `State_9K` for K562). One raw row exists per (sequence, `clusterID`) pair; these are pivoted into separate target columns during loading
*   `source`: Full subdataset tag combining cell type, library and data/control status (e.g. `HSPC.libA.DATA`), used to group rows into the `SUBDATASETS` used for splitting
*   `fold`: Cross-validation fold as a string (`'0'`-`'8'` = train, `'9'` = val, `'10'` = test), or the `'test'` sentinel for the special held-out genomic/synthetic/generated HSPC test sets
*   `norm.1.raw`, `norm.2.raw`: Normalized reporter activity for replicate 1 / replicate 2
*   `norm.1.adj`, `norm.2.adj`: Baseline-adjusted normalized activity for replicate 1 / replicate 2
*   `mean.norm.raw`: Mean of `norm.1.raw` and `norm.2.raw`
*   `mean.norm.adj`: Mean of `norm.1.adj` and `norm.2.adj` — the default per-(sequence, cell state) regression target (`state_level_value`)

## Parameters

```python
Cell_Type = "HSPC" # or K562

train_dataset = FromelDataset(split="train", cell_type=Cell_Type, transform=train_transform, root="../data/",)
```

### **`split : list[int] | str | int`**

Defines which data split to use. Options:
- String: `'train'` (folds 0-8), `'val'` (fold 9), `'test'` (fold 10) — drawn from the regular train/valid subdataset for the given `cell_type`
- String: `'genome'`, `'synthetic'`, `'generated'` — special held-out test subdatasets, **HSPC only**, that use all rows of the corresponding library regardless of fold number
- int: Single fold number, drawn from the train/valid subdataset
- List[int]: List of specific fold numbers, drawn from the train/valid subdataset

### **`cell_type : str, default="HSPC"`**

Cell type for filtering the data. Must be one of: `'HSPC'`, `'K562'`. Determines the number of available targets (7 for HSPC, 1 for K562) and which subdatasets/libraries are used.

### **`upper_seq : bool, default=True`**

If `True`, all sequences are upper-cased. If `False`, sequences keep their original mixed-case format, where lower-case stretches typically mark background/spacer DNA and upper-case stretches mark inserted TF binding site motifs.

### **`targets : list[str] | str | None, optional`**

Which target column(s) (cell states) to expose. Only meaningful for `cell_type == 'HSPC'`, where it can be `None`/`'all'` (all 7 states) or a subset of `HSPC_TARGETS`. For `cell_type == 'K562'`, always resolves to `['State_9K']`.

### **`add_batch_info : bool, default=True`**

If `True` (HSPC only), attaches a categorical **batch** feature derived from the sequence's source library (see `HSPC_BATCHES`) as an extra scalar feature on each sample, so models can condition on/learn batch effects. Ignored for K562.

### **`state_level_value : str, default='mean.norm.adj'`**

Name of the raw TSV column holding the per-(sequence, state) scalar activity value that is spread across columns during the long-to-wide pivot, i.e. the value used as the regression target.

### **`root : optional`**

Root directory for data storage.

### **`transform : callable, optional`**

Transformation function applied to each sequence object (`seqobj`).

### **`target_transform : callable, optional`**

Transformation function applied to target values.

## Data Handling Considerations

1) **Cell Type Selection**: Use the `cell_type` parameter to select `'HSPC'` (7 cell-state targets) or `'K562'` (1 target). The two cell types draw from disjoint sets of libraries and are not jointly loaded.

2) **Long-to-Wide Pivoting**: The raw TSV stores one row per (sequence, cell state) pair. During `__init__`, rows sharing the same sequence (`Seq`/`CRS`/`Library`, plus `batch` for HSPC) are pivoted on `clusterID`, turning multiple rows into a single row with one target column per cell state. This is why a single dataset sample can return a **vector** of targets (shape `(7,)` for HSPC, `(1,)` for K562) from what looks like a single row of the source table.

3) **Held-out HSPC Test Sets**: Besides the regular fold-based `'train'`/`'val'`/`'test'` split, HSPC additionally supports three special evaluation sets not used for training: `'genome'` (natural genomic elements), `'synthetic'` (further systematic combinatorial designs) and `'generated'` (enhancers computationally generated for cell-state specificity). These use `split_parse` sentinel folds and select rows purely by `source`/library.

4) **Target Subset Selection**: Use the `targets` parameter to restrict HSPC training/evaluation to a subset of the 7 cell states, or leave it as `None`/`'all'` to use all of them. K562 always has exactly one target and ignores this parameter.

5) **Batch Information**: When `add_batch_info=True` (HSPC only), each sample carries an extra categorical `batch` feature (see `HSPC_BATCHES`) indicating the source library, encoded via `ScalarFeature`/`Categorial` in the returned `seqobj`.

6) **Sequence Case**: Use `upper_seq=False` if you want to preserve the mixed-case encoding that marks inserted TF motifs (upper-case) versus random background DNA (lower-case) in most sequences.

7) **Constant Flanks**: `FromelDataset.CONSTANT_LEFT_FLANK` / `CONSTANT_RIGHT_FLANK` and the LegNet shift-augmentation flanks `LEFT_FLANK` / `RIGHT_FLANK` are provided as class attributes, matching the conventions used across the MPRA-MNIST collection.

8) **Example Usage**: See [Usage Example](https://github.com/autosome-ru/MPRA-MNIST/tree/main/mpramnist/Fromel2025) for detailed usage example and training.

## Examples

### 1) Import Important Packages

```python
from mpramnist.Fromel2025.dataset import FromelDataset
from mpramnist.Fromel2025.trainer import LitModel_Fromel

import mpramnist.transforms as t

from torch.utils.data import DataLoader
```

### 2) Dataset Creation

```python
# Load training data for HSPC, all 7 cell states, with batch info
train_dataset = FromelDataset(
    split="train",
    cell_type="HSPC",
    transform=train_transform,
    root="../data/",
)

# Load only a subset of HSPC cell states
dataset = FromelDataset(
    split="train",
    cell_type="HSPC",
    targets=["State_1M", "State_2D", "State_3E"],
    transform=train_transform,
)

# Load K562 data (single target, no batch info)
dataset = FromelDataset(split="train", cell_type="K562", transform=train_transform)

# Load explicit fold numbers
dataset = FromelDataset(split=[1, 2, 3], cell_type="HSPC", transform=train_transform)

# Load HSPC held-out test collections
genome_test = FromelDataset(split="genome", cell_type="HSPC", transform=validation_transform)
synthetic_test = FromelDataset(split="synthetic", cell_type="HSPC", transform=validation_transform)
generated_test = FromelDataset(split="generated", cell_type="HSPC", transform=validation_transform)

val_dataset = FromelDataset(
    cell_type="HSPC",
    split="val", # or [9]
    transform=validation_transform, # validation transforms should not use shift and reverse-complement
    root="../data/",
)
```

### 3) Dataloader Creation

```python
val_loader = DataLoader(
    dataset=val_dataset, batch_size=1024, shuffle=False, num_workers=16
)
```

## Launch Parameters

```bash
#MPRALegNet
python3 Fromel_model_launch.py --model MPRALegNet --lr 0.005 --wd 2e-1 --result_dir ./fromel_legnet_12_epochs.tsv --batch_size 1024 --epoch_num 20 --runs 5 --cell_types HSPC --device 1
python3 Fromel_model_launch.py --model MPRALegNet --lr 0.005 --wd 2e-1 --result_dir ./fromel_legnet.tsv --batch_size 1024 --epoch_num 20 --runs 5 --cell_types K562
#Malinois
python3 Fromel_model_launch.py --model Malinois --lr 0.005 --wd 2e-1 --result_dir ./fromel_malinois.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model Malinois --lr 0.005 --wd 2e-1 --result_dir ./fromel_malinois.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
#MPRAnn
python3 Fromel_model_launch.py --model MPRAnn --lr 0.005 --wd 2e-1 --result_dir ./fromel_mprann.tsv --batch_size 1024 --epoch_num 20 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model MPRAnn --lr 0.005 --wd 2e-1 --result_dir ./fromel_mprann.tsv --batch_size 1024 --epoch_num 20 --runs 5 --cell_types K562
#PARM
python3 Fromel_model_launch.py --model PARM --lr 0.005 --wd 2e-1 --result_dir ./fromel_parm.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model PARM --lr 0.005 --wd 2e-1 --result_dir ./fromel_parm.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
#DREAM-RNN
python3 Fromel_model_launch.py --model DREAM-RNN --lr 0.0005 --wd 2e-2 --result_dir ./fromel_dream-rnn_20.tsv --batch_size 1024 --epoch_num 20 --runs 5 --cell_types HSPC
python3 Fromel_model_launch.py --model DREAM-RNN --lr 0.005 --wd 2e-1 --result_dir ./fromel_dream-rnn.tsv --batch_size 1024 --epoch_num 50 --runs 5 --cell_types K562
```

```bash
# ModernGENA-base
python Fromel_hf_model_launch.py --model moderngena-base --cell_type <HSPC|K562> --runs 5
# ModernGENA-large
python Fromel_hf_model_launch.py --model moderngena-large --cell_type HSPC --runs 5 --batch_size 128 --scheduler step_cosine --warmup_ratio 0.06
python Fromel_hf_model_launch.py --model moderngena-large --cell_type K562 --runs 5
# NTv3
python Fromel_hf_model_launch.py --model ntv3 --cell_type <HSPC|K562> --runs 5
# Caduceus-PS
python Fromel_hf_model_launch.py --model caduceus --cell_type <HSPC|K562> --runs 5
# DNABERT-2
python Fromel_hf_model_launch.py --model dnabert2 --cell_type <HSPC|K562> --runs 5 --epoch_num 20 --lr 3e-5 --scheduler step_cosine --warmup_ratio 0.1 --ema_decay 0.99
```

## Achieved Performance Using Basic Models

Pearson correlation, r

| Cell type | Promoter Type | Original performance | MPRALegnet | Mprann | Malinois | PARM | DREAM-RNN |
|-----------|:---------------:|:---------------:|:----------------:|:-------------------:|:--------------------:|:--------------------:|:--------------------:|
| HSPC | Synthetic | 0,5985210255 | 0,6217104685 | 0,6401711542 | 0,4739 | 0,5116 | -0,0058 |
| HSPC | Complex synthetic | 0,5127548973 | 0,5290360861 | 0,5479937443 | 0,5662 | 0,6268 | 0,0019 |
| HSPC | Genome | -0,02053 | 0,1031066064 | 0,005271940564 | 0,0495 | 0,0677 | 0,0169 |
| HSPC | Generated | 0,6440018327 | 0,68409 | 0,6647506665 | 0,6407 | 0,6988 | -0,018 |
| K562 | Synthetic | #N/A | 0,8542356168 | 0,8366548958 | 0,8045 | 0,8452 | 0,8037 |

| Cell type | Test set | Original performance | ModernGENA-base | ModernGENA-large | NTv3 | Caduceus-PS | DNABERT-2 |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| HSPC | Synthetic | 0.5985 | 0.5674 | 0.6061 | 0.5921 | 0.5458 | 0.5762 |
| HSPC | Complex synthetic | 0.5128 | 0.5003 | 0.5100 | 0.5087 | 0.4810 | 0.5026 |
| HSPC | Genome | -0.0205 | -0.0015 | 0.0888 | 0.0684 | 0.0732 | 0.0615 |
| HSPC | Generated | 0.6440 | 0.5990 | 0.6469 | 0.6145 | 0.5759 | 0.5998 |
| K562 | Synthetic | #N/A | 0.8069 | 0.8286 | 0.8341 | 0.8059 | 0.8027 |

## Citation

When using this dataset, please cite the original publication:

[Frömel et al. 2025](https://doi.org/10.1016/j.cell.2025.04.017)

Frömel, R., Rühle, J., Bernal Martinez, A., Szu-Tu, C., Pacheco Pastor, F., Martinez-Corral, R., Velten, L. Design principles of cell-state-specific enhancers in hematopoiesis. Cell 188(12), 3202-3218.e21 (2025). https://doi.org/10.1016/j.cell.2025.04.017

```bibtex
    @article{fromel2025design,
        title={Design principles of cell-state-specific enhancers in hematopoiesis},
        author={Fr{\"o}mel, Robert and R{\"u}hle, Julia and Bernal Martinez, Aina and Szu-Tu, Chelsea and Pacheco Pastor, Felix and Martinez-Corral, Rosa and Velten, Lars},
        journal={Cell},
        volume={188},
        number={12},
        pages={3202--3218.e21},
        year={2025},
        doi={10.1016/j.cell.2025.04.017}
    }
```
