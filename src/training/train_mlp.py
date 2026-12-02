from __future__ import annotations
import argparse, csv, json, random, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from tqdm import tqdm

def find_src_root(path):
    for parent in path.resolve().parents:
        if (parent / "data_loader" / "data_loader.py").is_file():
            return parent
    raise FileNotFoundError("Tidak menemukan src/data_loader/data_loader.py.")

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_ROOT = find_src_root(Path(__file__))
PROJECT_ROOT = SRC_ROOT.parent
for p in (SRC_ROOT, SCRIPT_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from data_loader.data_loader import create_dataloaders

from models.dual_branch_mlp import DualBranchMLP


DATASETS = ("CREMAD", "RAVDESS")
STRATEGIES = ("random", "speaker_independent")

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def run_epoch(model, loader, criterion, device, optimizer=None, desc="batches"):
    training = optimizer is not None
    model.train(training)
    total_loss = total_correct = total = 0
    ys, preds = [], []
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch in tqdm(loader, desc=desc, leave=False, dynamic_ncols=True):
            *features, labels = batch
            features = [x.to(device, non_blocking=True) for x in features]
            labels = labels.to(device, non_blocking=True)
            if training: optimizer.zero_grad(set_to_none=True)
            logits = model(*features, classify=True)
            loss = criterion(logits, labels)
            if training:
                loss.backward(); optimizer.step()
            n = labels.size(0)
            total_loss += loss.item() * n
            total_correct += (logits.argmax(1) == labels).sum().item()
            total += n
            if not training:
                ys.extend(labels.cpu().tolist())
                preds.extend(logits.argmax(1).cpu().tolist())
    if total == 0: raise ValueError(f"DataLoader {desc} kosong.")
    return total_loss / total, total_correct / total, np.asarray(ys), np.asarray(preds)

def main(args):
    set_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA diminta tetapi tidak tersedia.")
    print(f"Device: {device} | Dataset: {args.dataset} | Split: {args.strategy}")

    train_loader, eval_loader, test_loader, meta = create_dataloaders(
        feature_types=["MFCC", "MFMC"], feature_mode="full",
        dataset=args.dataset, strategy=args.strategy,
        batch_size=args.batch_size, split_root=args.split_root,
        feature_root=args.feature_root, num_workers=args.num_workers)

    class_names = meta["class_names"]
    input_dim = int(meta["scaler"]["MFCC"]["mean"].shape[0])
    model = DualBranchMLP(input_dim=input_dim, num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate,
                                 weight_decay=args.weight_decay)

    history = []
    for epoch in tqdm(range(1, args.epochs + 1), desc="MLP epochs", unit="epoch"):
        run_epoch(model, train_loader, criterion, device, optimizer, "train")
        tr_loss, tr_acc, _, _ = run_epoch(model, train_loader, criterion, device, desc="train-eval")
        ev_loss, ev_acc, _, _ = run_epoch(model, eval_loader, criterion, device, desc="validation")
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_accuracy=tr_acc,
                            eval_loss=ev_loss, eval_accuracy=ev_acc))
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss {tr_loss:.4f} acc {tr_acc:.4f} "
              f"| eval loss {ev_loss:.4f} acc {ev_acc:.4f}")

    _, _, y_true, y_pred = run_epoch(model, test_loader, criterion, device, desc="test")
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    args.result_dir.mkdir(parents=True, exist_ok=True)
    with (args.result_dir / "mlp_training_history.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch","train_loss","train_accuracy","eval_loss","eval_accuracy"])
        w.writeheader(); w.writerows(history)

    report = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
        target_names=class_names, output_dict=True, zero_division=0)
    with (args.result_dir / "mlp_classification_report.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class","precision","recall","f1-score","support"])
        w.writeheader()
        for name in class_names + ["macro avg", "weighted avg"]:
            row = report[name]
            w.writerow({"class":name, "precision":row["precision"], "recall":row["recall"],
                        "f1-score":row["f1-score"], "support":row["support"]})
        w.writerow({"class":"accuracy","precision":"","recall":"","f1-score":acc,"support":len(y_true)})
    np.savetxt(args.result_dir / "mlp_confusion_matrix.csv",
               confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))),
               delimiter=",", fmt="%d")

    metrics = dict(experiment="dual_branch_mlp", model="DualBranchMLP",
        feature_types=["MFCC","MFMC"], feature_mode="full", dataset=meta["dataset"],
        strategy=meta["strategy"], class_names=class_names,
        train_size=meta["train_size"], eval_size=meta["eval_size"], test_size=meta["test_size"],
        epochs_completed=args.epochs, test_accuracy=float(acc), test_macro_f1=float(macro),
        test_weighted_f1=float(weighted), batch_size=args.batch_size,
        optimizer="Adam", learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        seed=args.seed, device=str(device))
    (args.result_dir / "mlp_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    checkpoint = dict(experiment="dual_branch_mlp", model_name="DualBranchMLP",
        model_state_dict=model.state_dict(), input_dim=input_dim, num_classes=len(class_names),
        class_names=class_names, feature_types=["MFCC","MFMC"], feature_mode="full",
        scaler={k:{"mean":meta["scaler"][k]["mean"].tolist(),
                   "std":meta["scaler"][k]["std"].tolist()} for k in ("MFCC","MFMC")},
        dataset=meta["dataset"], strategy=meta["strategy"], epochs_completed=args.epochs,
        batch_size=args.batch_size, optimizer="Adam", learning_rate=args.learning_rate,
        weight_decay=args.weight_decay, seed=args.seed)
    args.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.checkpoint_path)
    print(f"\nTest accuracy: {acc:.4f} | Macro-F1: {macro:.4f} | Weighted-F1: {weighted:.4f}")
    print(f"Checkpoint: {args.checkpoint_path}\nResults: {args.result_dir}")

def parse_args():
    p = argparse.ArgumentParser(description="Train dual-branch MLP SER baseline.")
    p.add_argument("--dataset", choices=DATASETS, default="CREMAD")
    p.add_argument("--strategy", choices=STRATEGIES, default="random")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=("auto","cpu","cuda"), default="auto")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--split-root", type=Path, default=PROJECT_ROOT/"dataset"/"splits")
    p.add_argument("--feature-root", type=Path, default=PROJECT_ROOT/"dataset"/"features"/"statistic")
    p.add_argument("--checkpoint-path", type=Path, default=None)
    p.add_argument("--result-dir", type=Path, default=None)
    a = p.parse_args()
    if a.epochs < 1 or a.batch_size < 1: p.error("epochs dan batch-size harus >= 1.")
    if a.learning_rate <= 0 or a.weight_decay < 0: p.error("learning-rate harus > 0; weight-decay >= 0.")
    if a.checkpoint_path is None:
        a.checkpoint_path = SRC_ROOT/"models"/"checkpoints"/"dual_branch_mlp"/a.dataset/a.strategy/"dual_branch_mlp.pth"
    if a.result_dir is None:
        a.result_dir = PROJECT_ROOT/"results"/"baseline_training"/"dual_branch_mlp"/a.dataset/a.strategy
    return a

if __name__ == "__main__":
    main(parse_args())
