# PlantStarrSeq dataset

## Main Information

The PlantStarrSeq dataset ([Jores et al., 2021](https://www.nature.com/articles/s41477-021-00932-y)) is based on **plant STARR-seq**, a massively parallel reporter assay for plants. It measures the activity of **core promoters** from three plant species in two independent assay systems.

The study was designed to:
1. Characterize the strength of **plant core promoters** on a genome-wide scale
2. Identify core promoter elements (e.g. TATA-box) and transcription factor binding sites that determine promoter strength
3. Examine how promoter strength depends on the **35S enhancer** and on **light**
4. Train models that predict promoter strength and use them to design synthetic promoters

### Experimental Design

*   **Promoters:** 170 bp core promoters (-165 to +5 relative to the annotated TSS) of all protein-coding and miRNA genes of *Arabidopsis thaliana* (At), maize (*Zea mays*, Zm) and sorghum (*Sorghum bicolor*, Sb)
*   **Reporter construct:** each promoter is cloned upstream of a reporter gene, followed by a species-specific 5' UTR and a random barcode in the reporter transcript. Every promoter is linked to many different barcodes (median 8)
*   **Separate species libraries:** the promoters of each species form a separate plasmid library that was measured on its own (own DNA input, own RNA output)
*   **Enhancer conditions:** each species library was cloned twice: with the CaMV **35S enhancer** (153 bp) upstream of the promoter and without an enhancer
*   **Assay systems:**
    *   **`leaf`**: transiently transformed tobacco (*Nicotiana benthamiana*) leaves, measured in the **dark** and in the **light**
    *   **`proto`**: maize protoplasts, measured in the **dark** only
*   **Readout:** barcodes are sequenced from the plasmid DNA library (input, DNA) and from the reporter mRNA (output, RNA, after reverse transcription). The RNA/DNA ratio of a barcode measures how much transcript its promoter produced
*   **Replicates:** two independent biological replicates for every system, species library and enhancer condition

### Dataset Composition

| system | promoters | At | Zm | Sb | conditions |
|---|---:|---:|---:|---:|---|
| `leaf` | 77,895 | 17,628 | 33,782 | 26,485 | 35SEnh / noEnh × dark / light |
| `proto` | 77,962 | 17,857 | 33,667 | 26,438 | 35SEnh / noEnh × dark |

Not every promoter passed the quality filters in every condition, so the number of promoters per experiment is slightly smaller, e.g. 72,221 for `leaf`, 35S enhancer, dark.

## Tasks

### Regression

The task is to predict a scalar **promoter strength** from the DNA sequence of the reporter construct. One dataset object corresponds to one experiment: one assay system, one enhancer condition and one light mode.

### Calculation of Promoter Activity

The activity scores were recomputed from the raw barcode counts published by the authors ([GitHub](https://github.com/tobjores/Synthetic-Promoter-Designs-Enabled-by-a-Comprehensive-Analysis-of-Plant-Core-Promoters)) with `build_PlantStarrSeq_tsv.py`, a Python port of the original R pipeline.

**Key steps:**

1. **Barcode assignment:** before the assay, each plasmid library was sequenced once (subassembly). Every sequencing cluster yields reads covering the promoter and reads covering the barcode of the same plasmid molecule, which links each barcode to its promoter. Because barcodes are random, the same barcode is occasionally attached to several promoter variants (synthesis or PCR errors) or to different promoters (barcode collisions, PCR chimeras). Such barcodes are discarded unless one assignment dominates: ≥ 10× more subassembly reads for variants of the same promoter and ≥ 20× more reads for different promoters.

2. **Read count filter:** only barcodes with **≥ 5 reads** in both DNA and RNA are used.

3. **Barcode enrichment:** for each replicate

    *enrichment = log₂( (RNA reads / total RNA reads) / (DNA reads / total DNA reads) )*

4. **Normalization to the 35S minimal promoter:** the median enrichment of control constructs with the 35S minimal promoter and without enhancer is subtracted from all barcodes of the same replicate.

5. **Aggregation:** only full-length promoters without synthesis errors are used. The median over the barcodes of a promoter gives its strength in a replicate, the mean over the two replicates gives the final score.

**Why normalize to the 35S minimal promoter?** Each combination of species library, enhancer condition and replicate is a separate measurement with its own sequencing depth, transformation efficiency and promoter composition. Dividing by the total read counts only centers each library on its own average, so the scores would contain a technical offset that differs between libraries. This matters for every condition, including the libraries without enhancer: one PlantStarrSeq experiment combines the separately measured At, Zm and Sb libraries, and its score averages two replicates. Without a common reference the model would partly learn library offsets instead of promoter strength. In addition, centering would erase the global boost of activity by the 35S enhancer. The same 35S minimal promoter control (without enhancer) was spiked into every library and provides a common zero point. After normalization **0 means "as strong as the 35S minimal promoter"**, and values from different species libraries, replicates and enhancer conditions are on the same scale.

**Difference from the published values:** the original R code reads the barcode count files with `readr::read_table`, which infers the column width from the first 1000 lines. When these lines only contain counts < 1000, larger counts lose their leading digit (e.g. 1097 → 97). This affects 40 of the 72 count files and mostly the strongest barcodes. Reproducing this truncation gives exactly the values of the authors (`RData/main_data.Rdata`), which confirms that the rest of the pipeline is identical. Because PlantStarrSeq uses the correctly read counts, its targets differ from the targets of Jores et al. for promoters with highly abundant barcodes.

### Why This Matters for Applications

*   **Plant synthetic biology:** predicting promoter strength from sequence allows designing promoters with a desired expression level for crop engineering
*   **Enhancer responsiveness:** the paired measurements with and without the 35S enhancer show which promoters respond to an enhancer, a property that matters when promoters are combined with enhancers in expression cassettes
*   **Light regulation:** the dark and light measurements in tobacco leaves capture light-dependent promoter activity
*   **Cross-species generalization:** promoters of a dicot (Arabidopsis) and two monocots (maize, sorghum) are measured in a dicot (tobacco) and a monocot (maize) system, which allows testing whether models generalize across species and systems

### Data Representation

The dataset is stored as one TSV file per assay system, one row per promoter.

#### PlantStarrSeq_leaf.tsv

```
gene                sp  type            chrom  start      end        strand  seq                enrichment_35SEnh_dark  enrichment_noEnh_dark  enrichment_35SEnh_light  enrichment_noEnh_light  n_exp_35SEnh_dark  n_exp_noEnh_dark  n_exp_35SEnh_light  n_exp_noEnh_light  fold
---------------------------------------------------------------------------------------------------------
Zm00001d042234      Zm  protein_coding  3      157126664  157126834  -       CATGTTCTTCCGCC...  -1.247                  -3.733                 -1.512                   -4.215                  2                  2                 2                   2                  6
SORBI_3001G465500   Sb  protein_coding  1      73929882   73930052   +       TTTAATGCTTTATG...  0.501                   -2.566                 -0.011                   -0.900                  2                  2                 2                   2                  7
SORBI_3002G349500   Sb  protein_coding  2      71412967   71413137   -       CTGGTGCGGTGGTG...  1.029                   -3.679                 0.972                    -4.352                  2                  2                 2                   2                  test
```

#### PlantStarrSeq_proto.tsv

```
gene                sp  type            chrom  start      end        strand  seq                enrichment_35SEnh_dark  enrichment_noEnh_dark  n_exp_35SEnh_dark  n_exp_noEnh_dark  fold
---------------------------------------------------------------------------------------------------------
SORBI_3009G086100   Sb  protein_coding  9      14586773   14586943   -       TCATAGAGAATGAA...  1.711                   -0.804                 2                  2                 5
AT1G61450           At  protein_coding  1      22672826   22672996   +       ACTACGTGAAATCT...  -0.506                  -3.112                 2                  2                 8
Zm00001d014912      Zm  protein_coding  5      67949246   67949416   -       AACCTAATAATTTA...  -0.016                  -2.246                 2                  2                 4
```

**Column descriptions:**
*   `gene`: gene ID. Genes with identical promoter sequences are merged (`A;B` or `A/B`)
*   `sp`: species of the promoter: `At`, `Zm`, `Sb`
*   `type`: `protein_coding` or `miRNA`
*   `chrom`, `start`, `end`, `strand`: promoter coordinates, **0-based**, half-open, in TAIR10 (At), B73 RefGen_v4 (Zm) and Sorghum bicolor NCBIv3 (Sb)
*   `seq`: assayed 170 bp promoter sequence
*   `enrichment_<35SEnh|noEnh>_<dark|light>`: promoter strength in the given enhancer condition and light mode; `NaN` if the promoter was not measured
*   `n_exp_<35SEnh|noEnh>_<dark|light>`: number of replicates (0, 1 or 2) the score is based on
*   `fold`: `1`-`10` or `test`

## Parameters

```python
train_dataset = PlantStarrSeqDataset(split="train", system="leaf", enhancer=True, mode="dark", transform=train_transform, root="../data/")
```

### **`split : Union[str, int, List[Union[int, str]]]`**

Defines which data split to use. Options:
- String: `'train'` (folds 1-9), `'val'` (fold 10), `'test'`
- int: Single fold number (`1-10`)
- List: List of fold numbers (`1-10`) and/or `'test'`, e.g. `[1, 2, 'test']`

### **`system : str`**

Assay system. Must be one of: `'leaf'` (tobacco leaves), `'proto'` (maize protoplasts)

### **`enhancer : bool, default=True`**

If `True`, use the measurements of constructs **with** the 35S enhancer; the input sequence then starts with the enhancer. If `False`, use the measurements of constructs **without** enhancer.

### **`mode : str, default='dark'`**

Light mode. Must be one of: `'dark'`, `'light'`. The `'light'` mode exists only for `system='leaf'`.

### **`min_experiments : int, default=1`**

Keep only promoters measured in at least this many replicates. Must be `1` or `2`.

### **`root : optional`**

Root directory for data storage

### **`transform : callable, optional`**

Transformation function applied to each sequence

### **`target_transform : callable, optional`**

Transformation function applied to target values

All parameters are validated; invalid values raise a `ValueError`.

## Data Handling Considerations

1) **Experiment Selection**: `system`, `enhancer` and `mode` together select one experiment, and the target is the corresponding `enrichment_<35SEnh|noEnh>_<dark|light>` column. The two systems are independent experiments with their own test sets, and the conditions are separate measurements, so they are not mixed in one dataset object. Promoters without a score in the selected condition are removed.

2) **Reporter Construct and 5' UTR**: the input sequence follows the measured construct, so the species-specific 5' UTR is always appended to the promoter: ZmUTR (68 bp) for At and Zm promoters, SbUTR (102 bp) for Sb promoters. With `enhancer=True` the 35S enhancer (153 bp) is prepended. The sequences are available as `PlantStarrSeqDataset.ENHANCER_35S`, `PlantStarrSeqDataset.UTR_ZM` and `PlantStarrSeqDataset.UTR_SB`. The random barcode is not included: each promoter was measured with many barcodes and the target is their median.

    | species | `enhancer=True` | `enhancer=False` |
    |---|---:|---:|
    | At, Zm | 391 bp | 238 bp |
    | Sb | 425 bp | 272 bp |

3) **Padding**: sequences in one dataset have two different lengths (because of the UTR), so batching for CNNs requires padding, e.g. `Padding(output_size=425)` before `Seq2Tensor`. Tokenizer-based models can use the raw sequences.

4) **No Reverse-Complement Augmentation**: the reporter construct is directional. The promoter drives transcription in one orientation, core promoter elements act at defined positions relative to the TSS, and only the forward orientation was measured. A reverse-complemented sequence is a different, unmeasured promoter, so **do not use `ReverseComplement`** for this dataset.

5) **Shift Augmentation**: shifting the construct inside the padded window preserves its order and orientation. Use `RandomPadding(output_size=...)` for training (random number of `N` on each side) and `Padding(output_size=...)` for validation and testing. `RandomPadding` distributes all free positions randomly, so the maximal shift equals `output_size` minus the sequence length: choose `output_size` as the longest construct of the experiment plus the desired shift range, e.g. 445 for `enhancer=True` and 292 for `enhancer=False`.

6) **Target Selection**: the default experiment (`enhancer=True`, `mode='dark'`) corresponds to the data used for the CNN in the original study. `min_experiments=2` keeps only promoters measured in both replicates and gives a less noisy target at the cost of fewer promoters.

7) **Splits**: the test set of each system is the same as in the original study (Jores et al. 2021). All other promoters are randomly divided into 10 folds by promoter (stratified by species); by default folds 1-9 are used for training and fold 10 for validation. A promoter has the same fold in all conditions of a system.

8) **Genomic Sequences**: the promoter sequences are stored in the TSV instead of being extracted from the reference genomes by coordinates. The reporter constructs were assembled by Golden Gate cloning with the type IIS restriction enzymes BsaI (`GGTCTC`) and BbsI (`GAAGAC`). Recognition sites inside a promoter would cut the promoter itself, so before oligo synthesis the authors removed them by single point mutations (about 14% of the promoters). The assayed sequences therefore differ from the reference genome at these positions. The coordinates are kept for genomic annotation and region-based analyses.

## Examples

### 1) Import Important Packages

```python
from mpramnist.Jores2021.dataset import PlantStarrSeqDataset

import mpramnist.transforms as t

from torch.utils.data import DataLoader
```

### 2) Initialize Transforms

```python
# longest construct + 20 bp for shifts:
# enhancer=True: 425 bp (Sb) + 20 = 445; enhancer=False: 272 bp (Sb) + 20 = 292
max_length = 445

# Training transform with shift augmentation
train_transform = t.Compose(
    [
        t.RandomPadding(output_size=max_length),  # random shift of the construct inside the window
        t.Seq2Tensor(),
    ]
)

# Validation / test transform: deterministic padding, no augmentation
val_transform = t.Compose(
    [
        t.Padding(output_size=max_length),
        t.Seq2Tensor(),
    ]
)
# Do not add t.ReverseComplement: the reporter construct is directional
```

### 3) Dataset Creation

```python
# Tobacco leaves, with 35S enhancer, dark (default experiment)
train_dataset = PlantStarrSeqDataset(split="train", system="leaf", transform=train_transform, root="../data/")
val_dataset = PlantStarrSeqDataset(split="val", system="leaf", transform=val_transform, root="../data/")
test_dataset = PlantStarrSeqDataset(split="test", system="leaf", transform=val_transform, root="../data/")

# Maize protoplasts, without enhancer (shorter constructs: use a window of 292 bp)
train_dataset = PlantStarrSeqDataset(
    split="train",
    system="proto",
    enhancer=False,
    transform=t.Compose([t.RandomPadding(output_size=292), t.Seq2Tensor()]),
    root="../data/",
)

# Tobacco leaves in the light, only promoters measured in both replicates
train_dataset = PlantStarrSeqDataset(
    split=[1, 2, 3, 4, 5, 6, 7, 8, 9],  # or 'train'
    system="leaf",
    mode="light",
    min_experiments=2,
    transform=train_transform,
    root="../data/",
)

# Promoter annotation of the selected rows
train_dataset.df[["gene", "sp", "chrom", "start", "end", "strand"]]
```

### 4) Dataloader Creation

```python
train_loader = DataLoader(
    dataset=train_dataset, batch_size=1024, shuffle=True, num_workers=16
)
val_loader = DataLoader(
    dataset=val_dataset, batch_size=1024, shuffle=False, num_workers=16
)
```

## Citation

When using this dataset, please cite the original publication:

[Jores et al. 2021](https://www.nature.com/articles/s41477-021-00932-y)

Jores, T., Tonnies, J., Wrightsman, T. et al. Synthetic promoter designs enabled by a comprehensive analysis of plant core promoters. Nature Plants 7, 842–855 (2021). https://doi.org/10.1038/s41477-021-00932-y

```bibtex
    @article{jores2021synthetic,
        title={Synthetic promoter designs enabled by a comprehensive analysis of plant core promoters},
        author={Jores, T. and Tonnies, J. and Wrightsman, T. and Buckler, E. S. and Cuperus, J. T. and Fields, S. and Queitsch, C.},
        journal={Nature Plants},
        volume={7},
        pages={842--855},
        year={2021},
        doi={10.1038/s41477-021-00932-y}
    }
```
