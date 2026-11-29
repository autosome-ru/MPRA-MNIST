import os
from typing import List, Union

import numpy as np
import pandas as pd

from mpramnist.mpradataset import MpraDataset


class PlantStarrSeqDataset(MpraDataset):
    """
    Plant STARR-seq promoter dataset (Jores et al. 2021, Nature Plants 7, 842-855).

    Core promoters (-165..+5 relative to the TSS, 170 bp) of Arabidopsis thaliana (At),
    maize (Zm) and sorghum (Sb) were assayed by plant STARR-seq in two independent
    systems: transiently transformed tobacco leaves (``leaf``; plants kept in the dark
    or in the light) and maize protoplasts (``proto``; dark only). Every species library
    was cloned with and without the CaMV 35S enhancer (-199..-47, 153 bp) upstream of
    the promoter, followed by a species-specific 5' UTR.

    One dataset object holds one experiment: one system, one enhancer condition and
    one light mode. The systems and conditions are separate measurements and are not
    mixed.

    Target
    ------
    Promoter strength (log2 enrichment): log2(RNA/DNA) per barcode (>= 5 reads in DNA
    and RNA), normalized to the median of the 35S minimal promoter control without
    enhancer of the same replicate, median over the promoter's barcodes, mean over the
    two replicates. 0 means "as strong as the 35S minimal promoter".

    Sequence
    --------
    The input sequence follows the measured reporter construct:

    - ``enhancer=True``:  35S enhancer (153 bp) + promoter (170 bp) + 5' UTR
    - ``enhancer=False``: promoter (170 bp) + 5' UTR

    The 5' UTR is ZmUTR (68 bp) for At and Zm promoters and SbUTR (102 bp) for Sb
    promoters, so the length depends on the species:

    =======  ==============  ===============
    species  enhancer=True   enhancer=False
    =======  ==============  ===============
    At, Zm   391             238
    Sb       425             272
    =======  ==============  ===============

    Batching sequences of different lengths needs padding, e.g.
    ``Compose([Padding(output_size=425), Seq2Tensor()])``. The barcode is not part of
    the sequence: each promoter was measured with many random barcodes and the target
    is their median.

    Splits
    ------
    - test: the same test set as in the original study (Jores et al. 2021)
    - folds 1-10: all other promoters of the system, randomly split by promoter
      (stratified by species). Default: train = folds 1-9, val = fold 10.
    A promoter has the same fold in every condition of a system.

    Parameters
    ----------
    split : str | int | List[Union[int, str]]
        'train' (folds 1-9), 'val' (fold 10), 'test', a fold number 1-10, or a list of
        fold numbers and/or 'test'.
    system : str
        Assay system: 'leaf' (tobacco leaves) or 'proto' (maize protoplasts).
    enhancer : bool, default True
        True: constructs with the 35S enhancer; False: constructs without it.
    mode : str, default 'dark'
        Light mode: 'dark' or 'light'. 'light' exists only for the leaf system.
    min_experiments : int, default 1
        Keep promoters measured in at least this many replicates (1 or 2).
    transform : callable, optional
        Transformation applied to each sequence object.
    target_transform : callable, optional
        Transformation applied to the target.
    root : str, optional
        Root directory of the data. Default: ``~/.cache/mpramnist/data``.

    Raises
    ------
    ValueError
        If any parameter has an invalid type or value.

    Examples
    --------
    >>> from mpramnist.transforms import Compose, Padding, Seq2Tensor
    >>> transform = Compose([Padding(output_size=425), Seq2Tensor()])
    >>> train = PlantStarrSeqDataset(split="train", system="leaf", transform=transform)
    >>> test = PlantStarrSeqDataset(split="test", system="proto", enhancer=False,
    ...                             transform=transform)
    >>> light = PlantStarrSeqDataset(split="val", system="leaf", mode="light",
    ...                              transform=transform)
    """

    FLAG = "PlantStarrSeq"

    SYSTEMS = ["leaf", "proto"]
    MODES = {"leaf": ["dark", "light"], "proto": ["dark"]}
    N_FOLDS = 10

    # CaMV 35S enhancer (-199 to -47), Jores et al. 2021, Supplementary Table 8
    ENHANCER_35S = (
        "AGATCTCTCTGCCGACAGTGGTCCCAAAGATGGACCCCCACCCACGAGGAGCATCGTGGAAAAAGAAGAC"
        "GTTCCAACCACGTCTTCAAAGCAAGTGGATTGATGTGACATCTCCACTGACGTAAGGGATGACGCACAAT"
        "CCCACTATCCTTC"
    )
    # 5' UTRs of the reporter constructs, Jores et al. 2021, Supplementary Table 8
    UTR_ZM = "CCCGTCCGAACTCCGAACCCCAGAACAGAGCAAAGCCTCCTCGGCCTCCCTGTCCCCAGCCTTCCCCG"  # Zm00001d041672
    UTR_SB = (  # SORBI_3010G047100
        "TACCACCCTCGTCTCGCTCCAATTCCCCACCGCAAATCCAGAGCCTTCCATTTCAAACACTTCGGAGCAACATC"
        "TCCCTTCTCCCCAGCCCAATCACCCGCC"
    )
    UTR = {"At": UTR_ZM, "Zm": UTR_ZM, "Sb": UTR_SB}

    def __init__(
        self,
        split: Union[str, int, List[Union[int, str]]],
        system: str,
        enhancer: bool = True,
        mode: str = "dark",
        min_experiments: int = 1,
        transform=None,
        target_transform=None,
        root=None,
    ):
        # check the arguments first: MpraDataset.__init__ creates <root>/PlantStarrSeq
        if system not in self.SYSTEMS:
            raise ValueError(f"system must be one of {self.SYSTEMS}, got {system!r}.")
        if not isinstance(enhancer, bool):
            raise ValueError(f"enhancer must be True or False, got {enhancer!r}.")
        if mode not in self.MODES[system]:
            raise ValueError(f"mode for system '{system}' must be one of {self.MODES[system]}, got {mode!r}.")
        if not _is_int(min_experiments) or min_experiments not in (1, 2):
            raise ValueError(f"min_experiments must be 1 or 2, got {min_experiments!r}.")
        for name, fn in [("transform", transform), ("target_transform", target_transform)]:
            if fn is not None and not callable(fn):
                raise ValueError(f"{name} must be callable or None, got {fn!r}.")
        if root is not None and not isinstance(root, (str, os.PathLike)):
            raise ValueError(f"root must be a path or None, got {root!r}.")
        folds = self.split_parse(split)

        super().__init__(split, root)
        self.split = folds
        self.system = system
        self.enhancer = enhancer
        self.mode = mode
        self.transform = transform
        self.target_transform = target_transform
        self.prefix = self.FLAG + "_"
        self.condition = f"{'35SEnh' if enhancer else 'noEnh'}_{mode}"
        self.name_for_split_info = f"{self.prefix}{system}_{self.condition}_"

        file_name = f"{self.prefix}{system}.tsv"
        self.download(self._data_path, file_name)
        df = pd.read_csv(os.path.join(self._data_path, file_name), sep="\t", dtype={"fold": str, "chrom": str})

        target = f"enrichment_{self.condition}"
        df = df[
            df["fold"].isin(folds)
            & df[target].notna()
            & (df[f"n_exp_{self.condition}"] >= min_experiments)
        ].reset_index(drop=True)
        self.df = df

        # measured construct: [35S enhancer] + promoter + species-specific 5' UTR
        seq = df["seq"] + df["sp"].map(self.UTR)
        if enhancer:
            seq = self.ENHANCER_35S + seq
        self.ds = {"seq": seq.to_numpy(dtype=object), "targets": df[target].to_numpy(dtype=np.float32)}

    def split_parse(self, split: Union[str, int, List[Union[int, str]]]) -> List[str]:
        """
        Convert split into the fold labels of the TSV.

        'train' -> ['1', ..., '9'], 'val' -> ['10'], 'test' -> ['test'],
        5 -> ['5'], [1, 2, 'test'] -> ['1', '2', 'test'].
        """
        defaults = {"train": list(range(1, self.N_FOLDS)), "val": [self.N_FOLDS], "test": ["test"]}
        if isinstance(split, str) and split in defaults:
            split = defaults[split]
        elif _is_int(split):
            split = [split]
        if not isinstance(split, list) or not split:
            raise ValueError(
                f"split must be 'train', 'val', 'test', a fold 1-{self.N_FOLDS} or a non-empty list of folds, "
                f"got {split!r}."
            )

        folds = []
        for fold in split:
            if fold != "test" and not (_is_int(fold) and 1 <= fold <= self.N_FOLDS):
                raise ValueError(f"fold must be an int 1-{self.N_FOLDS} or 'test', got {fold!r}.")
            if str(fold) not in folds:
                folds.append(str(fold))
        return folds


def _is_int(value) -> bool:
    """True for int values, False for bool (bool is a subclass of int)."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
