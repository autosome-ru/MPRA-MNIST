# Barbadilla-Martinez dataset

## Main Information 

The Barbadilla-Martinez dataset [(Barbadilla-Martínez et al., 2026)](https://www.nature.com/articles/s41586-025-10093-z) contains **massively parallel reporter assay (MPRA) measurements of autonomous promoter activity** in human cells. In the original study the data were used to train **PARM** (Promoter Activity Regulatory Model), a convolutional neural network that predicts cell-type-specific promoter activity from the DNA sequence alone, and then to dissect the regulatory grammar of human promoters (transcription factor binding sites, their positional preferences and motif–motif interactions).

### Experimental Design

Short fragments of human genomic DNA (88–600 bp) are cloned upstream of a **barcoded GFP reporter** in the p101 plasmid and transfected into cells (episomal readout). Each fragment is therefore tested in isolation, and its own ability to drive transcription (its *autonomous promoter activity*) is read out from the reporter RNA. The activity of every fragment is defined from the amount of reporter cDNA relative to the abundance of the same fragment in the plasmid pool, averaged over replicates.

Only fragments that overlap by at least one nucleotide the **−300 … +100 bp window around a transcription start site (TSS)** are used. The TSS set consists of **30,607 GENCODE TSSs** that are active in at least one cell type or tissue according to FANTOM5.

The dataset contains three groups of libraries:

- **Focused library v1** (`AGS`, `HAP1`).
- **Focused library v2** (`K562`, `HepG2`, `HEK293`, `HCT116`, `LNCaP`, `MCF7`, `U2OS`) and several perturbation experiments with matching controls (`K562_HeatShock`, `K562_PMA, HepG2_Nutlin3a` and their *_Control_* counterparts).
- **Genome-wide library** (`K562_genomewide`, `HepG2_genomewide`), generated earlier by the same group.

### Focused libraries

The focused library was built from human genomic DNA (donor genome HG02601). The DNA was fragmented, size-selected (~200–400 bp), ligated to cloning adapters and enriched for promoter regions by **hybridization capture** with a custom panel targeting the −300 … +100 bp windows of the 30,607 TSSs. Enriched fragments were cloned into the linear barcoded p101 vector by Gibson assembly. Barcode–fragment associations were established by inverse PCR (iPCR), and the input plasmid pool (pDNA) was sequenced separately.

~**91**% of the fragments overlap a promoter window
~**8.5** million unique, sufficiently represented fragments
on average ~**300-fold** coverage of every TSS
only ~10 million cells per replicate are needed, which makes it possible to scale the assay to many cell types

### Genome-wide library

The genome-wide libraries are random fragments of the human genome (probed in K562 and HepG2) with on average ~240 overlapping fragments per genomic position. The fragments come from the genomes of four donors (`GM18983`, `HG03464`, `HG02601`, `HG01241`), so the individual fragments may carry SNPs relative to the reference genome. In the study, ~10.4 million fragments that overlap the TSS windows were selected for training. Activity is normalized by the fragment abundance measured by iPCR.

See [Usage Example](https://github.com/autosome-ru/MPRA-MNIST/blob/main/mpramnist/BarbadillaMartinez2026/BarbadillaMartinez_example.ipynb) for detailed usage example and training

## Tasks

### Regression

The regression task is to predict the **promoter activity** of a DNA fragment. The target is `Log2RPM_<cell_type>`, the log2-transformed, reads-per-million–normalized activity of the fragment in the given cell line. When several cell lines of the same library are requested, the target is a vector with one value per cell line (multi-task regression).

Key steps from the original study:

**Fragment–barcode association**: barcodes are linked to fragments by iPCR.
**Activity measurement**: reporter cDNA counts per fragment are collected in replicate experiments.
**Normalization**: cDNA counts are normalized by the abundance of the fragment in the input pool (iPCR for the genome-wide libraries, pDNA for the focused libraries) and averaged over replicates.
**Filtering**: fragments with a low input count are removed (see [Data Handling Considerations](#data-handling-considerations)).

### Data Representation 

The tables contain only genomic coordinates; the sequences are extracted from the **hg19** reference genome when an item is requested.

### Focused library v1 (AGS, HAP1)

```
pDNA_pHY3_T2	    chr	        start	        end	        strand	    ...	Log2RPM_HAP1    ...	    Log2RPM_AGS	...
6.000000	        chr8	    37653995	    37654176	    +	    ...    0.000000	    ...     0.154151	...
7.000000	        chr4	    114238680	    114238827	    -	    ...    0.000000	    ...     0.133531	...
6.000000	        chr11	    46848179	    46848549	    +	    ...    2.169925	    ...     2.100061	...
13.000000	        chr4	    21699153	    21699421	    -	    ...    0.000000	    ...     0.074108	...
```

#### Column descriptions:

- `pDNA_pHY3_T2`: number of reads of the fragment in the input plasmid pool. The column name depends on the library (see the table below). It is used to filter out poorly represented fragments.
- `chr`, `start`, `end`, `strand`: location of the fragment in **hg19**. start is 1-based in the files and is converted to 0-based by the dataset class.
- `Log2RPM_<cell_type>`: target value, activity in the given cell line.
- `Log2Norm_<cell_type>`, LnNorm_<cell_type>: alternative normalized activity values (log2 and natural log). They are present in the tables, but are not used as a target by default.
- `FEAT`: promoter (TSS) the fragment is assigned to, in the form `<index>_<gene>_<Ensembl transcript ID>`, e.g. `0_ADGRA2_ENST00000315215.11`.
- `FEATstart`, `FEATend`: coordinates of the −300 … +100 bp window (401 bp) of this feature.
- `FEATsense`: orientation of the fragment relative to the direction of transcription of the feature (True = same sense).
- `FEATtype`: type of the feature, 0 = promoter, 1 = enhancer (see `feature_types`).

### Focused library v2

Has the same structure; `pDNA_T1_T2_sum` (pDNA reads summed over the input samples T1 and T2) is used instead of `pDNA_pHY3_T2`, and there is one `Log2RPM_*` column per cell line / condition.

### Genome-wide library

Has the same structure; the input abundance column is `iPCR`. In addition it contains:

`genome`: donor genome the fragment was derived from (GM18983, HG03464, HG02601, HG01241, encoded as 0–3).
`SNPrelpos`: comma-separated positions (0-based, relative to the fragment start) of the SNPs located in the fragment.
`SNPbase`: comma-separated alleles of these SNPs.

| Library |	Cell lines |	Input column |	Minimum input count |
|---|:---:|:---:|:---:|
| `focused_v1` |	AGS, HAP1 |	`pDNA_pHY3_T2` |	10 |
| `focused_v2` |	K562, HepG2, HEK293, HCT116, LNCaP, MCF7, U2OS, K562 (heat shock / PMA) with controls, HepG2 (Nutlin-3a) with control |`pDNA_T1_T2_sum` |	10 |
| `genomewide` |	K562_genomewide, HepG2_genomewide |	`iPCR` |	0 |

## Parameters 

```python
train_dataset = BarbadillaMartinezDataset(
    split="train",
    cell_type="HAP1",
    transform=train_transform,
    root="../data/",
)
```

### **`split : str | List[str]`**

Defines which data split to use. Options:

- String: `'train'`, `'val'`, `'test'` (predefined sets of folds)
- List[int]: list of specific fold numbers (`0-4`)
- int: single fold number (`0-4`)

In the original study the 30,607 promoters were divided into folds in such a way that overlapping promoters always fall into the same fold, which prevents leakage between the splits. One fold is reserved for the final assessment and the remaining ones are rotated in cross-validation.

`0, 1, 2, 3` folds - train

`4` fold - val

`test` - test

### **`cell_type : Union[str, List[str]]`, default='AGS'**

Cell line(s) to use. Options:

- str: a single cell line, e.g. `'HepG2'`
- List[str]: several cell lines. **All of them must belong to the same library**, otherwise an exception is raised
- str `'all_<library>'`: all cell lines of one library, i.e. `'all_focused_v1'`, `'all_focused_v2'` or `'all_genomewide'`

The list of available cell lines is returned by `BarbadillaMartinezDataset.get_available_cell_types()`.

### **`feature_types : List[str]`, default=['promoter']**

Types of the features to keep (column FEATtype). Available types: `'promoter'` (0) and `'enchancer'` (1) (the spelling of the key is the same as in the code).

### **`normalization_threshold : Optional[int]`, default=None**

Minimum read count in the input column (`pDNA_pHY3_T2`, `pDNA_T1_T2_sum` or `iPCR`) required to keep a fragment. By default, library-specific thresholds from the table above are used (10, 10 and 0).

### **`genomes : Union[str, List[str]]`, default='all'**

*Genome-wide library only*. Donor genomes whose fragments are used: `'all'`, or one or several of `'GM18983'`, `'HG03464'`, `'HG02601'`, `'HG01241'`.

### **`filter_ambiguous : bool`, default=True**

*Genome-wide library only*. If `True`, fragments that carry SNPs with ambiguous (`non A/C/G/T`) bases are removed.

### **`filter_heterozygotes : bool`, default=True**

*Genome-wide library only*. If `True`, fragments that have different alleles at the same SNP position are removed. If `False`, such positions are encoded with the corresponding **IUPAC** ambiguity code in the sequence.

### **`transform : callable`, optional**

Transformation function applied to each sequence.

### **`target_transform : callable`, optional**

Transformation function applied to target values.

### **`root : str`, optional**

Root directory for data storage.

## Data Handling Considerations

1) **Library and Cell Line Selection**: Cell lines of different libraries (`focused_v1`, `focused_v2`, `genomewide`) are measured on different fragment sets, so they cannot be combined in one dataset object. Cell lines of the same library share the fragments and are returned as a multi-output target.
2) **Reference Genome**: Sequences are extracted from **hg19** on the fly (the genome is downloaded on first use). Coordinates are **0-based** after loading. Fragments on the `-` strand are returned as reverse complement, i.e. on the strand given in the `strand` column.
3) **Filtering by Input Abundance**: Fragments with low abundance in the input pool give noisy activity estimates. They are removed using the library-specific thresholds listed above (can be changed with ``normalization_treshold``).
4) **Variable Sequence Length**: Fragment lengths vary between 88 and 600 bp. The original PARM model pads the sequences with `N` up to 600 bp (one-hot encoding with `N = [0, 0, 0, 0]`) and randomizes how many `N` are placed to the left and to the right of the fragment to avoid positional bias. Pad the sequences to a fixed length before batching them.
5) **Constant Flanks**: To account for motifs that may be created on the fragment edges, the original model adds **7-nt sequences of the plasmid backbone** on both sides of every fragment. These are `BarbadillaMartinezDataset.LEFT_FLANK` (`CAGTGAT`) and `BarbadillaMartinezDataset.RIGHT_FLANK` (`CACGACG`). The class also stores the backbone template in `BarbadillaMartinezDataset.PLASMID`, where the fragment position is marked by `<__ENHANCER_SEQ__>`; it can be used to take a longer plasmid context.
6) **Orientation**: Promoter activity depends on the orientation of the fragment in the reporter, therefore reverse-complement augmentation, which is common in other MPRA datasets, is **not** used in the examples below (the original study does not describe it).
7) **Genome-wide Library and SNPs**: Fragments of the genome-wide library come from four donors, so SNPs listed in `SNPrelpos` / `SNPbase` are applied to the reference sequence before it is returned. The same genomic region can therefore appear several times with different sequences (one per donor genome).
8) **Splits**: Use folds instead of random splits. Overlapping promoters are assigned to the same fold, and random splitting of fragments would put nearly identical sequences into train and test.
9) **Example Usage**: See [Usage Example](https://github.com/autosome-ru/MPRA-MNIST/blob/main/mpramnist/BarbadillaMartinez2026/BarbadillaMartinez_example.ipynb) for detailed usage example and training

## Examples

**1) Import Important Packages**
```python
from mpramnist.BarbadillaMartinez2026.dataset import BarbadillaMartinezDataset

import mpramnist.transforms as t

from torch.utils.data import DataLoader
```
**2) Initialize transforms**
```python
# flanks of the plasmid backbone from the original study
left_flank = BarbadillaMartinezDataset.LEFT_FLANK     # CAGTGAT
right_flank = BarbadillaMartinezDataset.RIGHT_FLANK   # CACGACG

transform = t.Compose(
    [
        t.AddFlanks(left_flank, right_flank),  # add backbone flanks
        # pad sequences with N up to the fixed length here (PARM: 600 bp)
        t.Padding(600),
        t.RightCrop(600, 600),
        t.Seq2Tensor(),
    ]
)

# To take a longer plasmid context:
length = 20
plasmid = BarbadillaMartinezDataset.PLASMID.upper()
insert_start = plasmid.find("<__ENHANCER_SEQ__>")
insert_end = insert_start + len("<__ENHANCER_SEQ__>")

left_flank = plasmid[insert_start - length : insert_start]
right_flank = plasmid[insert_end : insert_end + length]
```
**3) Dataset Creation**
```python
# Single cell line
dataset = BarbadillaMartinezDataset(split='train', cell_type='HAP1', transform=transform)

# Several cell lines of the same library (multi-output target)
dataset = BarbadillaMartinezDataset(split='train', cell_type=['AGS', 'HAP1'], transform=transform)

# All cell lines of a library
dataset = BarbadillaMartinezDataset(split='train', cell_type='all_focused_v2', transform=transform)

# Genome-wide library, fragments from selected donor genomes only,
# heterozygous SNPs encoded with IUPAC codes
dataset = BarbadillaMartinezDataset(
    split='train',
    cell_type='K562_genomewide',
    genomes=['HG02601', 'GM18983'],
    filter_heterozygotes=False,
    transform=transform,
)

# Custom folds
val_dataset = BarbadillaMartinezDataset(
    split=[4],             # or 'val'
    cell_type='HepG2',
    transform=transform,
    root="../data/",
)
```
**4) Dataloader Creation**
```python
val_loader = DataLoader(
    dataset=val_dataset, batch_size=1024, shuffle=False, num_workers=16
)
```

## Launch Parameters

```bash
#MPRALegNet
python3 BarbadillaMartinez_model_launch.py --model MPRALegNet --wd 2e-2  --result_dir ./Barb_legnet_focused_v1.tsv --epoch_num 5 --cell_types AGS HAP1
python3 BarbadillaMartinez_model_launch.py --model MPRALegNet --wd 2e-2 --result_dir ./Barb_legnet_focused_v2.tsv --epoch_num 5 --cell_types HepG2 K562 MCF7 U2OS HCT116 HEK293 LNCaP
python3 BarbadillaMartinez_model_launch.py --model MPRALegNet --wd 2e-2 --result_dir ./Barb_legnet_genomewide.tsv --epoch_num 5 --cell_types HepG2_genomewide K562_genomewide

#Malinois
python3 BarbadillaMartinez_model_launch.py --model Malinois --result_dir ./Barb_malinois_focused_v1.tsv --epoch_num 5 --cell_types AGS HAP1
python3 BarbadillaMartinez_model_launch.py --model Malinois --result_dir ./Barb_malinois_focused_v2.tsv --epoch_num 5 --cell_types HepG2 K562 MCF7 U2OS HCT116 HEK293 LNCaP
python3 BarbadillaMartinez_model_launch.py --model Malinois --result_dir ./Barb_malinois_genomewide.tsv --epoch_num 5 --cell_types HepG2_genomewide K562_genomewide

#MPRAnn
python3 BarbadillaMartinez_model_launch.py --model MPRAnn --wd 2e-2 --result_dir ./Barb_mprann_focused_v1.tsv --epoch_num 5 --cell_types AGS HAP1
python3 BarbadillaMartinez_model_launch.py --model MPRAnn --wd 2e-2 --result_dir ./Barb_mprann_focused_v2.tsv --epoch_num 5 --cell_types HepG2 K562 MCF7 U2OS HCT116 HEK293 LNCaP
python3 BarbadillaMartinez_model_launch.py --model MPRAnn --wd 2e-2 --result_dir ./Barb_mprann_genomewide.tsv --epoch_num 5 --cell_types HepG2_genomewide K562_genomewide

#PARM
python3 BarbadillaMartinez_model_launch.py --model PARM --result_dir ./Barb_parm_focused_v1.tsv --epoch_num 5 --cell_types AGS HAP1
python3 BarbadillaMartinez_model_launch.py --model PARM --result_dir ./Barb_parm_focused_v2.tsv --epoch_num 5 --cell_types HepG2 K562 MCF7 U2OS HCT116 HEK293 LNCaP
python3 BarbadillaMartinez_model_launch.py --model PARM --result_dir ./Barb_parm_genomewide.tsv --epoch_num 5 --cell_types HepG2_genomewide K562_genomewide

#DREAM-RNN
python3 BarbadillaMartinez_model_launch.py --model DREAM-RNN --result_dir ./Barb_dream-rnn_focused_v1.tsv --epoch_num 5 --cell_types AGS HAP1
python3 BarbadillaMartinez_model_launch.py --model DREAM-RNN --result_dir ./Barb_dream-rnn_focused_v2.tsv --epoch_num 5 --cell_types HepG2 K562 MCF7 U2OS HCT116 HEK293 LNCaP
python3 BarbadillaMartinez_model_launch.py --model DREAM-RNN --result_dir ./Barb_dream-rnn_genomewide.tsv --epoch_num 5 --cell_types HepG2_genomewide K562_genomewide

#ReporterNet
python3 BarbadillaMartinez_model_launch.py --model ReporterNet --result_dir ./Barb_reporternet_focused_v1.tsv --epoch_num 1 --cell_types AGS HAP1
python3 BarbadillaMartinez_model_launch.py --model ReporterNet --result_dir ./Barb_reporternet_focused_v2.tsv --epoch_num 1 --cell_types HepG2 K562 MCF7 U2OS HCT116 HEK293 LNCaP
python3 BarbadillaMartinez_model_launch.py --model ReporterNet --result_dir ./Barb_reporternet_genomewide.tsv --epoch_num 1 --cell_types HepG2_genomewide K562_genomewide

#Lyra
python3 BarbadillaMartinez_model_launch.py --model Lyra --result_dir ./Barb_lyra_focused_v1.tsv --epoch_num 5 --cell_types AGS HAP1 --batch_size 512
python3 BarbadillaMartinez_model_launch.py --model Lyra --result_dir ./Barb_lyra_focused_v2.tsv --epoch_num 5 --cell_types HepG2 K562 MCF7 U2OS HCT116 HEK293 LNCaP --batch_size 512
python3 BarbadillaMartinez_model_launch.py --model Lyra --result_dir ./Barb_lyra_genomewide.tsv --epoch_num 5 --cell_types HepG2_genomewide K562_genomewide --batch_size 512
```

## Achieved Performance Using Basic Models

Pearson correlation, r

| Cell type | Experiment | Original performance | MPRALegnet | Mprann | Malinois | PARM | DREAM_RNN | ReporterNet | Lyra |
|-----------|:---------------:|:---------------:|:----------------:|:-------------------:|:--------------------:|:--------------------:| :--------------------:|:--------------------:|:--------------------:|
| AGS | Focused v1 | 0,93 | 0,951661 | 0,926447 | 0,9288 | 0,9482 | 0,9271 | ? | ? |
| HAP1 | Focused v1 | 0,93 | 0,95578 | 0,940324 | 0,9343 | 0,9498 | 0,9351 | ? | ? |
| HepG2 | Focused v2 | 0,91 | 0,933652 | 0,909658 | 0,9019 | 0,9256 | 0,8867 | ? | ? |
| K562 | Focused v2 | 0,93 | 0,949594 | 0,92888 | 0,9268 | 0,9458 | 0,9143 | ? | ? |
| MCF7 | Focused v2 | 0,85 | 0,90721 | 0,87123 | 0,8922 | 0,9179 | 0,8839 | ? | ? |
| U2OS | Focused v2 | 0,86 | 0,908959 | 0,879971 | 0,8854 | 0,9112 | 0,8701 | ? | ? |
| HCT116 | Focused v2 | 0,89 | 0,922598 | 0,885624 | 0,9035 | 0,9258 | 0,8898 | ? | ? |
| HEK293 | Focused v2 | 0,91 | 0,934728 | 0,914232 | 0,9122 | 0,9331 | 0,8975 | ? | ? |
| LNCaP | Focused v2 | 0,84 | 0,887756 | 0,84962 | 0,8694 | 0,8999 | 0,8529 | ? | ? |
| HepG2 | Genome-wide | 0,89 | 0,918224 | 0,889625 | 0,8584 | 0,8991 | 0,8692 | ? | ? |
| K562 | Genome-wide | 0,93 | 0,943673 | 0,92749 | 0,9074 | 0,9352 | 0,9163 | ? | ? |


## Citation

When using this dataset, please cite the original publication:

[Barbadilla-Martínez et al. 2026](https://www.nature.com/articles/s41586-025-10093-z)

Barbadilla-Martínez, L., Klaassen, N. H. M., Franceschini-Santos, V. H. et al. Regulatory grammar in human promoters uncovered by MPRA-based deep learning. Nature (2026). https://doi.org/10.1038/s41586-025-10093-z

```bibtex
    @article{barbadillamartinez2026regulatory,
        title={Regulatory grammar in human promoters uncovered by MPRA-based deep learning},
        author={Barbadilla-Martínez, L. and Klaassen, N. H. M. and Franceschini-Santos, V. H. and others},
        journal={Nature},
        year={2026},
        doi={10.1038/s41586-025-10093-z}
    }
```