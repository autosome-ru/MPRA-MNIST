"""
Build the PlantStarrSeq TSV files (Jores et al. 2021, Nature Plants 7, 842-855).

The script re-implements, in pandas, the original R pipeline from
https://github.com/tobjores/Synthetic-Promoter-Designs-Enabled-by-a-Comprehensive-Analysis-of-Plant-Core-Promoters
    analysis/filter_subassembly.R          -> filter_subassembly()
    analysis/read+process_barcode_counts.R -> barcode_enrichment(), promoter_strength()
    analysis/modelling.R                   -> test split (CNN_test_<system>.tsv)

Output: one TSV per assay system (the two systems are separate experiments):
    PlantStarrSeq_leaf.tsv   tobacco leaves (Nicotiana benthamiana), dark + light
    PlantStarrSeq_proto.tsv  maize protoplasts, dark only

One row = one promoter. Columns:
    gene, sp, type, chrom, start, end, strand   promoter annotation (BED, 0-based)
    seq                                         assayed 170 bp promoter sequence
    enrichment_<35SEnh|noEnh>_<dark|light>      promoter strength per condition
                                                (NaN if not measured)
    n_exp_<35SEnh|noEnh>_<dark|light>           number of replicates (0, 1 or 2)
    fold                                        "1".."10" or "test"
Light conditions exist only for the leaf system.

Enrichment (per barcode, per replicate, per light condition):
    e_bc = log2( (RNA_bc / sum RNA) / (DNA_bc / sum DNA) )
           over barcodes with >= 5 reads in both DNA (input) and RNA (output)
    e_bc -= median(e_bc of the 35S minimal promoter control without enhancer)
    replicate value = median over barcodes of the promoter (WT, full-length only)
    enrichment      = mean over the available replicates (1 or 2)

Note on the published values: the original R code reads the `uniq -c` count files
with readr::read_table, which infers column widths from the first 1000 lines. When
those lines only hold counts < 1000 (or < 10000), larger counts lose their leading
digit(s) (e.g. 1097 -> 97). This affects 40 of the 72 count files and therefore
Supplementary Table 2, the CNN_*.tsv tables and the Zenodo h5sd files. Emulating the
truncation reproduces the authors' RData/main_data.Rdata exactly (max |diff| ~1e-14),
so the rest of this port is exact. This script reads the counts correctly, so its
enrichment values intentionally differ from the published ones for barcodes with
high read counts (and, through the control median, for whole proto noEnh Zm/Sb
replicates). The --verify comparison with CNN_*.tsv is therefore not exact.

Folds: genes from CNN_test_<system>.tsv -> "test"; all other genes of the system
are split into folds 1..10 (stratified by species, fixed seed). A gene keeps the
same fold in every enhancer / light condition.

Usage:
    python build_PlantStarrSeq_tsv.py --out-dir <dir> [--raw-dir <dir>] [--verify]
"""

import argparse
import os
import time
import urllib.request

import numpy as np
import pandas as pd

REPO = (
    "https://raw.githubusercontent.com/tobjores/"
    "Synthetic-Promoter-Designs-Enabled-by-a-Comprehensive-Analysis-of-Plant-Core-Promoters/main"
)

SYSTEMS = ["leaf", "proto"]
SPECIES = ["At", "Zm", "Sb"]
ENHANCERS = [True, False]
REPS = [1, 2]
READ_CUTOFF = 5
N_FOLDS = 10
FOLD_SEED = 42
PROMOTER_LENGTH = 170

SPECIES_FULL = {"At": "Arabidopsis", "Zm": "Maize", "Sb": "Sorghum"}
# library-specific subassembly and control files (analysis/filter_subassembly.R)
SUBASSEMBLY_FILE = {
    "At": "subassembly_pPSup_AtPRO_ZmUTR_variant.tsv.gz",
    "Zm": "subassembly_pPSup_plPRO_variant.tsv.gz",
    "Sb": "subassembly_pPSup_plPRO_variant.tsv.gz",
}
CONTROLS_FILE = {"At": "controls_ZmUTR.tsv", "Zm": "controls_ZmUTR.tsv", "Sb": "controls_SbUTR.tsv"}
NORM_CONTROL = "control-withPRO-noENH"  # 35S minimal promoter without enhancer


def enh_tag(enhancer: bool) -> str:
    return "35SEnh" if enhancer else "noEnh"


def conditions(system: str):
    return ["dark", "light"] if system == "leaf" else ["dark"]


# ── download ────────────────────────────────────────────────────────────────


def count_file(system, sp, enhancer, rep, kind):
    """Relative repo path of a barcode count file (kind: inp / dark / light)."""
    if kind == "inp" and system == "proto" and sp == "At" and rep == 2:
        rep = 1  # proto At Rep2 has no own input; the R code reuses Rep1 input
    roman = "I" if rep == 1 else "II"
    name = f"barcodes_pPSup_{sp}PRO_{enh_tag(enhancer)}_{roman}_{kind}.count.gz"
    return f"data/barcode_counts/{system}/{sp}_Rep{rep}/{name}"


def raw_files(verify: bool):
    files = [f"data/subassembly/{f}" for f in set(SUBASSEMBLY_FILE.values()) | set(CONTROLS_FILE.values())]
    for full in SPECIES_FULL.values():
        files.append(f"data/promoter_annotation/{full}_all_promoters_unique.tsv")
        files.append(f"data/promoter_annotation/{full}_protein_coding_promoters.bed")
        files.append(f"data/promoter_annotation/{full}_miRNA_promoters.bed")
    for system in SYSTEMS:
        files.append(f"CNN/CNN_test_{system}.tsv")
        if verify:
            files.append(f"CNN/CNN_train_{system}.tsv")
        for sp in SPECIES:
            for enhancer in ENHANCERS:
                for rep in REPS:
                    for kind in ["inp"] + conditions(system):
                        files.append(count_file(system, sp, enhancer, rep, kind))
    return sorted(set(files))


def download_all(raw_dir: str, verify: bool, retries: int = 3) -> None:
    files = raw_files(verify)
    for i, rel in enumerate(files, 1):
        dest = os.path.join(raw_dir, rel)
        if os.path.exists(dest):
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        for attempt in range(1, retries + 1):
            try:
                urllib.request.urlretrieve(f"{REPO}/{rel}", dest + ".part")
                os.replace(dest + ".part", dest)
                break
            except Exception as err:  # network hiccups on raw.githubusercontent
                if attempt == retries:
                    raise RuntimeError(f"Failed to download {rel}: {err}") from err
                time.sleep(5 * attempt)
        print(f"[download {i}/{len(files)}] {rel}", flush=True)


# ── annotation & subassembly ────────────────────────────────────────────────


def load_annotation(raw_dir: str, sp: str) -> pd.DataFrame:
    full = SPECIES_FULL[sp]
    path = os.path.join(raw_dir, "data/promoter_annotation", f"{full}_all_promoters_unique.tsv")
    return pd.read_csv(path, sep="\t", dtype={"mutations": str}, keep_default_na=False, na_values=[""])


def load_coordinates(raw_dir: str, sp: str) -> pd.DataFrame:
    """Promoter coordinates (-165..+5 around the TSS), BED, 0-based half-open."""
    full = SPECIES_FULL[sp]
    frames = []
    for kind in ["protein_coding", "miRNA"]:
        path = os.path.join(raw_dir, "data/promoter_annotation", f"{full}_{kind}_promoters.bed")
        frames.append(
            pd.read_csv(path, sep="\t", header=None, dtype={0: str},
                        names=["chrom", "start", "end", "gene_id", "score", "strand"])
        )
    bed = pd.concat(frames, ignore_index=True)
    return bed.drop_duplicates("gene_id").set_index("gene_id")[["chrom", "start", "end", "strand"]]


def _first_and_second(df: pd.DataFrame, keys, count_col: str):
    """For groups sorted by count (desc): first row, second count, group size."""
    g = df.groupby(keys, sort=False, dropna=False)
    first = g.nth(0).set_index(keys)
    second = g[count_col].nth(1)
    second.index = df.loc[second.index, keys].set_index(keys).index
    size = g.size()
    return first, second.reindex(first.index), size.reindex(first.index)


def filter_subassembly(raw_dir: str, sp: str) -> pd.DataFrame:
    """Port of analysis/filter_subassembly.R for one genomic promoter library.

    Returns one row per barcode: barcode, gene, variant, FL.
    Controls get gene = NaN and variant = 'control-<withPRO|noPRO>-<withENH|noENH>'.
    """
    sub = pd.read_csv(os.path.join(raw_dir, "data/subassembly", SUBASSEMBLY_FILE[sp]), sep="\t")
    annot = load_annotation(raw_dir, sp)[["gene"]]
    sub = sub.merge(annot, on="gene", how="inner")  # keeps only this species' promoters

    ctrl = pd.read_csv(os.path.join(raw_dir, "data/subassembly", CONTROLS_FILE[sp]), sep="\t")
    pro = ctrl["promoter"].map({"none": "noPRO", "35S": "withPRO"})
    enh = ctrl["enhancer"].map({"none": "noENH", "35S": "withENH"})
    ctrl = pd.DataFrame({"barcode": ctrl["barcode"], "variant": "control-" + pro + "-" + enh})

    sub = pd.concat([sub, ctrl], ignore_index=True)

    n_per_bc = sub["barcode"].map(sub["barcode"].value_counts())
    okay = sub[n_per_bc == 1].drop(columns="assembly.count")
    fix = sub[n_per_bc > 1].copy()

    # step 1: same barcode + same promoter, several variants/fragments
    # -> keep the most common one if it is >= 10x the second most common
    fix["_gene"] = fix["gene"].fillna("__control__")
    fix = fix.sort_values(["barcode", "_gene", "assembly.count"],
                          ascending=[True, True, False], kind="stable", na_position="last")
    keys = ["barcode", "_gene"]
    g = fix.groupby(keys, sort=False, dropna=False)
    first, second, _ = _first_and_second(fix, keys, "assembly.count")
    nuniq = g[["variant", "start", "stop"]].nunique(dropna=False).reindex(first.index)
    dominant = (first["assembly.count"] >= 10 * second).fillna(False).to_numpy()
    step1 = pd.DataFrame(index=first.index)
    step1["gene"] = first["gene"]
    step1["variant"] = np.where((nuniq["variant"] == 1) | dominant, first["variant"], "multiple")
    for col in ["start", "stop"]:
        step1[col] = np.where((nuniq[col] == 1) | dominant, first[col], np.nan)
    step1["most_common"] = first["assembly.count"]
    step1 = step1.reset_index()

    # step 2: same barcode, several promoters
    # -> keep the most common promoter if it is >= 20x the second most common
    step1 = step1.sort_values(["barcode", "most_common"], ascending=[True, False],
                              kind="stable", na_position="last")
    first, second, size = _first_and_second(step1, ["barcode"], "most_common")
    keep = ((size == 1) | (first["most_common"] >= 20 * second).fillna(False)).to_numpy()
    step2 = first.loc[keep, ["gene", "variant", "start", "stop"]].reset_index()

    res = pd.concat([okay[["barcode", "gene", "variant", "start", "stop"]], step2], ignore_index=True)
    res = res[res["variant"] != "multiple"]
    res["FL"] = (res["start"] == 1) & (res["stop"] == PROMOTER_LENGTH)
    return res[["barcode", "gene", "variant", "FL"]].reset_index(drop=True)


# ── enrichment ──────────────────────────────────────────────────────────────


def read_counts(path: str) -> pd.DataFrame:
    return pd.read_csv(path, sep=r"\s+", header=None, names=["count", "barcode"], compression="gzip")


def barcode_enrichment(raw_dir, system, sp, enhancer, rep, cond, subassembly) -> pd.DataFrame:
    """Normalized per-barcode enrichment for WT full-length promoters (controls dropped)."""
    inp = read_counts(os.path.join(raw_dir, count_file(system, sp, enhancer, rep, "inp")))
    out = read_counts(os.path.join(raw_dir, count_file(system, sp, enhancer, rep, cond)))

    df = out.merge(inp, on="barcode", suffixes=("_out", "_inp"))
    df = df.merge(subassembly, on="barcode")
    df = df[(df["count_inp"] >= READ_CUTOFF) & (df["count_out"] >= READ_CUTOFF)]

    # library-size normalization over all barcodes passing the cutoff
    df = df.assign(enrichment=np.log2(
        (df["count_out"] / df["count_out"].sum()) / (df["count_inp"] / df["count_inp"].sum())
    ))

    is_ctrl = df["variant"].str.contains("control", regex=False, na=False)
    df = df[is_ctrl | ((df["variant"] == "WT") & df["FL"])]

    ctrl_vals = df.loc[df["variant"] == NORM_CONTROL, "enrichment"]
    if ctrl_vals.empty:
        raise RuntimeError(f"No {NORM_CONTROL} barcodes in {system}/{sp}/{enh_tag(enhancer)}/Rep{rep}/{cond}")
    df = df.assign(enrichment=df["enrichment"] - ctrl_vals.median())

    return df.loc[~df["variant"].str.contains("control", regex=False, na=False), ["gene", "barcode", "enrichment"]]


def promoter_strength(raw_dir: str, system: str) -> pd.DataFrame:
    """Per gene x enhancer x light: replicate medians and their mean."""
    rows = []
    for sp in SPECIES:
        subassembly = filter_subassembly(raw_dir, sp)
        for enhancer in ENHANCERS:
            for cond in conditions(system):
                per_rep = []
                for rep in REPS:
                    bc = barcode_enrichment(raw_dir, system, sp, enhancer, rep, cond, subassembly)
                    agg = bc.groupby("gene")["enrichment"].agg(["median", "size"])
                    agg.columns = [f"enrichment_rep{rep}", f"n_bc_rep{rep}"]
                    per_rep.append(agg)
                df = pd.concat(per_rep, axis=1).reset_index()
                rep_cols = [f"enrichment_rep{r}" for r in REPS]
                df["enrichment"] = df[rep_cols].mean(axis=1)  # mean over available replicates
                df["n_experiments"] = df[rep_cols].notna().sum(axis=1)
                for r in REPS:
                    df[f"n_bc_rep{r}"] = df[f"n_bc_rep{r}"].fillna(0).astype(int)
                df["sp"] = sp
                df["enhancer"] = enhancer
                df["light"] = cond
                rows.append(df)
                print(f"  {system} {sp} {enh_tag(enhancer)} {cond}: {len(df):,} promoters", flush=True)
    return pd.concat(rows, ignore_index=True)


# ── folds & export ──────────────────────────────────────────────────────────


def assign_folds(genes: pd.DataFrame, test_genes: set) -> pd.Series:
    """genes: unique (gene, sp). Test genes -> 'test', others -> '1'..'10' stratified by sp."""
    fold = pd.Series("", index=genes["gene"].to_numpy(), dtype=object)
    rng = np.random.default_rng(FOLD_SEED)
    for sp in SPECIES:
        pool = np.sort(genes.loc[(genes["sp"] == sp) & ~genes["gene"].isin(test_genes), "gene"].to_numpy())
        pool = pool[rng.permutation(len(pool))]
        fold[pool] = [str(i % N_FOLDS + 1) for i in range(len(pool))]
    fold[fold.index.isin(test_genes)] = "test"
    return fold


def build_system(raw_dir: str, out_dir: str, system: str) -> str:
    print(f"[{system}] computing enrichment", flush=True)
    strength = promoter_strength(raw_dir, system)

    # wide format: one row per promoter, one column per enhancer x light condition
    strength["cond"] = strength["enhancer"].map(enh_tag) + "_" + strength["light"]
    wide = strength.pivot(index=["gene", "sp"], columns="cond", values=["enrichment", "n_experiments"])
    cond_names = [f"{enh_tag(enh)}_{mode}" for mode in conditions(system) for enh in ENHANCERS]
    df = pd.DataFrame(index=wide.index)
    for cond in cond_names:
        df[f"enrichment_{cond}"] = wide[("enrichment", cond)]
    for cond in cond_names:
        df[f"n_exp_{cond}"] = wide[("n_experiments", cond)].fillna(0).astype(int)
    df = df.reset_index()

    annot = pd.concat([load_annotation(raw_dir, sp).assign(sp=sp) for sp in SPECIES], ignore_index=True)
    annot = annot.rename(columns={"sequence": "seq"})
    df = df.merge(annot[["gene", "sp", "type", "seq"]], on=["gene", "sp"], how="left")
    assert df["seq"].notna().all(), "promoter without sequence"

    # coordinates of the first gene when identical promoters were merged ("A;B" or "A/B")
    coords = pd.concat([load_coordinates(raw_dir, sp) for sp in SPECIES])
    first_gene = df["gene"].str.split(r"[;/]", regex=True).str[0]
    df = pd.concat([df, coords.reindex(first_gene.to_numpy()).reset_index(drop=True)], axis=1)
    assert df["chrom"].notna().all(), "promoter without coordinates"

    test_genes = set(pd.read_csv(os.path.join(raw_dir, "CNN", f"CNN_test_{system}.tsv"), sep="\t")["gene"])
    df["fold"] = df["gene"].map(assign_folds(df[["gene", "sp"]], test_genes))

    cols = (
        ["gene", "sp", "type", "chrom", "start", "end", "strand", "seq"]
        + [f"enrichment_{c}" for c in cond_names]
        + [f"n_exp_{c}" for c in cond_names]
        + ["fold"]
    )
    df = df[cols].sort_values(["sp", "gene"]).reset_index(drop=True)
    df["start"] = df["start"].astype(int)
    df["end"] = df["end"].astype(int)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"PlantStarrSeq_{system}.tsv")
    df.to_csv(path, sep="\t", index=False, float_format="%.6g")
    measured = {c: int(df[f"enrichment_{c}"].notna().sum()) for c in cond_names}
    print(f"[{system}] wrote {path}: {len(df):,} promoters, measured per condition: {measured}", flush=True)
    return path


# ── verification against the published CNN tables ──────────────────────────


def verify(raw_dir: str, out_dir: str) -> None:
    for system in SYSTEMS:
        ours = pd.read_csv(os.path.join(out_dir, f"PlantStarrSeq_{system}.tsv"), sep="\t", dtype={"fold": str})
        ours = ours.rename(columns={"enrichment_35SEnh_dark": "enrichment"}).dropna(subset=["enrichment"])
        for part in ["train", "test"]:
            ref = pd.read_csv(os.path.join(raw_dir, "CNN", f"CNN_{part}_{system}.tsv"), sep="\t")
            m = ref.merge(ours, on="gene", suffixes=("_ref", ""))
            diff = (m["enrichment_ref"] - m["enrichment"]).abs()
            print(f"[verify] {system} {part}: ref={len(ref):,} matched={len(m):,} "
                  f"pearson={np.corrcoef(m['enrichment_ref'], m['enrichment'])[0, 1]:.6f} "
                  f"max|diff|={diff.max():.2e} n(|diff|>1e-4)={(diff > 1e-4).sum():,} "
                  f"seq_equal={(m['sequence'] == m['seq']).mean():.4f}", flush=True)
            if part == "test":
                print(f"[verify] {system} test genes with fold != test: "
                      f"{(m['fold'] != 'test').sum()}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True, help="where PlantStarrSeq_<system>.tsv are written")
    ap.add_argument("--raw-dir", default=None, help="cache for the raw GitHub files (default: <out-dir>/raw)")
    ap.add_argument("--verify", action="store_true", help="compare 35SEnh/dark with CNN_{train,test}_<system>.tsv")
    args = ap.parse_args()

    raw_dir = args.raw_dir or os.path.join(args.out_dir, "raw")
    download_all(raw_dir, args.verify)
    for system in SYSTEMS:
        build_system(raw_dir, args.out_dir, system)
    if args.verify:
        verify(raw_dir, args.out_dir)


if __name__ == "__main__":
    main()
