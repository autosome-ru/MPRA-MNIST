"""
Score Kircher2019 variants with Hugging Face DNA models fine-tuned on AgarwalSingle.

Flags
-----
--model          backbone: moderngena-base, moderngena-large, ntv3, caduceus, dnabert2
--cell_type      AgarwalSingle cell line of the checkpoints: HepG2 or K562; required
--models_dir     checkpoint root; default <this dir>/kircher_models
                 (checkpoints are read from {models_dir}/{model}/{cell_type}/fold*_best.pt)
--folds          fold numbers to use; default every fold*_best.pt found
--elements       Kircher elements, scored as one group; default the README groups
                 of --cell_type (HepG2: SORT1, LDLR, F9; K562: PKLR)
--out_dir        output folder; default <this dir>/kircher_results/{model}_{cell_type}
--device         CUDA index; default 0
--batch_size     default 256
--root           data directory; default <repo>/data
--pad_mask       NTv3 only: build the pool mask from pad_token_id, as the current
                 AgarwalSingle launcher does in training. This is the default; the
                 flag is kept so older job scripts keep working.
--no_pad_mask    NTv3 only: all-ones pool mask, for checkpoints trained with the
                 launcher before the padding-mask fix (e.g. the old kircher_models).
--no_rc          forward strand only (default: average forward and reverse complement)

What it does
------------
This is the inference half of ``Kircher_model_launch.py``: there is no
training here. The models were fine-tuned by
``Agarwal2025/AgarwalSingle_hf_model_launch.py`` (one checkpoint per k-fold
act, ``fold{f}_best.pt``). For every Kircher variant the 200-bp reference and
alternative sequences (variant in the centre, hg38) get AgarwalSingle's
constant flanks, which gives the same 230-bp input the models were trained
on. As in ``Kircher_model_launch.py``, the forward-strand and
reverse-complement predictions are averaged, and the effect is
``mean_alt - mean_ref``. Pearson r between that effect and the measured
``Value`` is reported per element group, for each fold checkpoint and for
the fold ensemble (mean effect over folds).

The model, tokenizer, pool and AMP settings are imported from
``../Agarwal2025/AgarwalSingle_hf_model_launch.py`` so they match training.
One model per process: NTv3 disables cuDNN process-wide.

Outputs (in --out_dir)
----------------------
pearson.tsv      model, cell_type, group, elements, n, fold, pearson
                 (fold = 1..9, "mean_of_folds", "ensemble")
predictions.tsv  one row per variant: element, target, effect per fold, ensemble

Example
-------
    cd MPRA-MNIST/mpramnist/Kircher2019
    HF_TOKEN=... python Kircher_hf_inference.py --model ntv3 --cell_type HepG2 --device 0
"""

import argparse
import glob
import importlib.util
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
AGARWAL_LAUNCHER = os.path.join(HERE, "..", "Agarwal2025", "AgarwalSingle_hf_model_launch.py")


def import_agarwal_launcher():
    """Import the AgarwalSingle HF launcher as a module (it adds the repo root to sys.path)."""
    spec = importlib.util.spec_from_file_location("agarwal_hf", os.path.abspath(AGARWAL_LAUNCHER))
    module = importlib.util.module_from_spec(spec)
    sys.modules["agarwal_hf"] = module
    spec.loader.exec_module(module)
    return module


ag = import_agarwal_launcher()
import mpramnist.transforms as t  # noqa: E402  (repo root is on sys.path after the import above)
from mpramnist.Agarwal2025.dataset import AgarwalSingleDataset  # noqa: E402
from mpramnist.Kircher2019.dataset import KircherDataset  # noqa: E402

KIRCHER_ELEMENT_LEN = 200
README_GROUPS = {
    "HepG2": {"SORT1": ["SORT1", "SORT1-flip", "SORT1.2"], "LDLR": ["LDLR", "LDLR.2"], "F9": ["F9"]},
    "K562": {"PKLR": ["PKLR-24h", "PKLR-48h"]},
}
# Rotary caches are rebuilt by the model; they are not weights and their
# length depends on the last sequence seen, so they are not loaded.
SKIP_KEY = re.compile(r"\.(cos|sin)_cached$")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kircher2019 inference for AgarwalSingle HF checkpoints.")
    p.add_argument("--model", required=True, choices=list(ag.MODEL_SPECS))
    p.add_argument("--cell_type", required=True, choices=list(README_GROUPS))
    p.add_argument("--models_dir", default=os.path.join(HERE, "kircher_models"))
    p.add_argument("--folds", type=int, nargs="+", default=None)
    p.add_argument("--elements", nargs="+", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--root", default=ag.DEFAULT_DATA_ROOT)
    mask = p.add_mutually_exclusive_group()
    mask.add_argument("--pad_mask", dest="pad_mask", action="store_true", default=True,
                      help="NTv3: pool mask from pad_token_id (default, as in training).")
    mask.add_argument("--no_pad_mask", dest="pad_mask", action="store_false",
                      help="NTv3: all-ones pool mask (checkpoints from before the padding-mask fix).")
    p.add_argument("--no_rc", action="store_true")
    args = p.parse_args()
    if args.out_dir is None:
        args.out_dir = os.path.join(HERE, "kircher_results", f"{args.model}_{args.cell_type}")
    return args


def find_checkpoints(folder: str, folds) -> dict[int, str]:
    found = {}
    for path in glob.glob(os.path.join(folder, "fold*_best.pt")):
        fold = int(re.search(r"fold(\d+)_best\.pt$", path).group(1))
        if folds is None or fold in folds:
            found[fold] = path
    if not found:
        raise SystemExit(f"No fold*_best.pt in {folder} (folds={folds}).")
    if folds is not None and sorted(found) != sorted(set(folds)):
        raise SystemExit(f"Missing folds in {folder}: wanted {sorted(set(folds))}, found {sorted(found)}.")
    return dict(sorted(found.items()))


def load_kircher(elements: list[str], root: str) -> pd.DataFrame:
    """One row per variant: element, ref/alt 230-bp strings with Agarwal flanks, target."""
    left = AgarwalSingleDataset.CONSTANT_LEFT_FLANK
    right = AgarwalSingleDataset.CONSTANT_RIGHT_FLANK
    frames = []
    for element in elements:
        ds = KircherDataset(length=KIRCHER_ELEMENT_LEN, elements=element, root=root)
        frames.append(pd.DataFrame({
            "element": element,
            "target": ds.ds["targets"].astype(np.float64),
            "ref": [left + str(s) + right for s in ds.ds["seq"]],
            "alt": [left + str(s) + right for s in ds.ds["seq_alt"]],
        }))
    return pd.concat(frames, ignore_index=True)


class Encoder:
    """Tokenizes strings exactly like the training collate (padding, truncation, pad multiple)."""

    def __init__(self, tokenizer, spec, pad_mask: bool):
        self.tokenizer, self.spec, self.pad_mask = tokenizer, spec, pad_mask

    def __call__(self, sequences: list[str]) -> dict[str, torch.Tensor]:
        enc = self.tokenizer(
            sequences, padding=True, truncation=True, max_length=self.spec.max_length,
            pad_to_multiple_of=self.spec.pad_to_multiple_of, return_tensors="pt",
        )
        out = {"input_ids": enc["input_ids"]}
        if self.spec.uses_attention_mask:
            if "attention_mask" in enc:
                mask = enc["attention_mask"]
            elif self.pad_mask and self.tokenizer.pad_token_id is not None:
                mask = (enc["input_ids"] != self.tokenizer.pad_token_id).long()
            else:
                mask = torch.ones_like(enc["input_ids"])  # --no_pad_mask: launcher before the padding-mask fix
            out["attention_mask"] = mask
        return out


@torch.no_grad()
def predict(model, encoder, spec, sequences: list[str], batch_size: int, device) -> np.ndarray:
    preds = []
    for i in range(0, len(sequences), batch_size):
        batch = {k: v.to(device) for k, v in encoder(sequences[i:i + batch_size]).items()}
        with ag._amp_ctx(spec, device):
            logits = model(**batch)["logits"]
        preds.append(logits.float().cpu().numpy())
    return np.concatenate(preds)


def load_weights(model, path: str) -> None:
    state = {k: v for k, v in ag._load_state_dict(path, torch.device("cpu")).items() if not SKIP_KEY.search(k)}
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not SKIP_KEY.search(k)]
    if missing or result.unexpected_keys:
        raise SystemExit(f"{path} does not match the model.\nmissing: {missing}\nunexpected: {result.unexpected_keys}")


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    args = parse_args()
    spec = ag.MODEL_SPECS[args.model]
    ag.apply_runtime_quirks(spec)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")

    ckpt_dir = os.path.join(args.models_dir, args.model, args.cell_type)
    checkpoints = find_checkpoints(ckpt_dir, args.folds)
    groups = {"custom": args.elements} if args.elements else README_GROUPS[args.cell_type]
    all_elements = [e for els in groups.values() for e in els]

    print("=" * 60)
    print(f"  model       : {args.model} ({spec.hub_id})")
    print(f"  cell_type   : {args.cell_type}")
    print(f"  checkpoints : {ckpt_dir} folds {list(checkpoints)}")
    print(f"  groups      : {groups}")
    print(f"  rc average  : {not args.no_rc}")
    print(f"  pool mask   : {'pad_token_id' if args.pad_mask else 'tokenizer mask / all ones'}")
    print(f"  device      : {device}")
    print(f"  out_dir     : {args.out_dir}")
    print("=" * 60)

    data = load_kircher(all_elements, args.root)
    print(f"variants: {len(data)}  ({data.element.value_counts().to_dict()})")
    strands = {"ref": data.ref.tolist(), "alt": data.alt.tolist()}
    if not args.no_rc:
        strands["ref_rc"] = [t.reverse_complement(s) for s in strands["ref"]]
        strands["alt_rc"] = [t.reverse_complement(s) for s in strands["alt"]]

    tokenizer, model = ag.build_tokenizer_and_model(spec)
    model.to(device).eval()
    encoder = Encoder(tokenizer, spec, args.pad_mask)

    effects = {}
    for fold, path in checkpoints.items():
        load_weights(model, path)
        model.eval()
        p = {name: predict(model, encoder, spec, seqs, args.batch_size, device) for name, seqs in strands.items()}
        ref = (p["ref"] + p["ref_rc"]) / 2 if not args.no_rc else p["ref"]
        alt = (p["alt"] + p["alt_rc"]) / 2 if not args.no_rc else p["alt"]
        effects[fold] = alt - ref
        print(f"fold {fold}: all-variant r = {pearson(effects[fold], data.target.values):.4f}")

    pred = data[["element", "target"]].copy()
    for fold, eff in effects.items():
        pred[f"effect_fold{fold}"] = eff
    pred["effect_ensemble"] = np.mean(np.stack(list(effects.values())), axis=0)

    rows = []
    for group, elements in groups.items():
        sub = pred[pred.element.isin(elements)]
        fold_r = {fold: pearson(sub[f"effect_fold{fold}"].values, sub.target.values) for fold in effects}
        base = {"model": args.model, "cell_type": args.cell_type, "group": group,
                "elements": ",".join(elements), "n": len(sub)}
        rows += [{**base, "fold": fold, "pearson": r} for fold, r in fold_r.items()]
        rows.append({**base, "fold": "mean_of_folds", "pearson": float(np.mean(list(fold_r.values())))})
        rows.append({**base, "fold": "ensemble", "pearson": pearson(sub.effect_ensemble.values, sub.target.values)})

    os.makedirs(args.out_dir, exist_ok=True)
    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(args.out_dir, "pearson.tsv"), sep="\t", index=False)
    pred.to_csv(os.path.join(args.out_dir, "predictions.tsv"), sep="\t", index=False)
    print("\n" + result[result.fold.isin(["mean_of_folds", "ensemble"])].to_string(index=False))
    print(f"\nwritten: {args.out_dir}/pearson.tsv, predictions.tsv")


if __name__ == "__main__":
    main()
