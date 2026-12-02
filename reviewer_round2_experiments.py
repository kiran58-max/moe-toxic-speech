# =====================================================================
#  MoE toxic speech paper - Reviewer (Haw Su Cheng) round 2 experiments
#  ONE resumable Colab script. Run on a GPU runtime (T4 is fine).
#
#  HOW TO RUN
#   1. Runtime > Change runtime type > T4 GPU.
#   2. Paste this whole file into ONE cell and run it.
#   3. It saves every finished run to Google Drive (folder moe_round2).
#      If Colab disconnects, just run the cell again: finished runs are
#      skipped and it continues where it stopped.
#   4. At the end it prints a "SUMMARY FOR CLAUDE" block and saves
#      moe_round2/summary.json. Send me that block (or the json file).
#
#  WHAT IT RUNS (same data, same 5 folds, same seed 42 as the paper)
#   Part C (2 min) : data audit (HatEval source splits, duplicates,
#                    sample IDs + fold assignments) and the TF-IDF+SVM
#                    baseline refit inside each fold.
#   Part A (~3-4 h): heads on the top-2-unfrozen backbone, 6 epochs:
#       std          linear head, one LR 2e-5 (original protocol)
#       std_difflr   linear head, head LR 1e-4 (same tuning as MoE)
#       moe4         Dense MoE, K=4, hidden 64 (original)
#       mlp_matched  ungated MLP + residual, hidden 256 (parameter-matched)
#       uniform4     4 experts, fixed equal weights 1/4 (no router)
#       globalgate4  4 experts, learned gate that ignores the input
#       moe16        Dense MoE, K=16, hidden 256 (per-fold for TOST)
#   Part B (~2-3 h): freezing check for std and moe4:
#       frozen backbone (only the head trains) and full fine-tuning
#       (top-2 is already in Part A)
#  Every run also saves per-class precision/recall/F1 and the
#  confusion matrix, inference time per tweet (batch 16 and batch 1)
#  and total parameters, and every gated model saves routing statistics.
# =====================================================================

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "datasets"], check=False)

import os, json, time, random, re, platform
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, TensorDataset
from transformers import DistilBertModel, DistilBertTokenizer
import transformers, sklearn
from datasets import load_dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from scipy import stats

# ---------------------------------------------------------------------
# 0. SETTINGS
# ---------------------------------------------------------------------
PARTS = ["C", "A", "B"]          # remove "B" if you are short of time
SEED = 42
EPOCHS = 6
BATCH_SIZE = 16
MAX_LEN = 128
LR_BACKBONE = 2e-5
LR_HEAD = 1e-4

try:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/moe_round2"
except Exception:
    OUT = "./moe_round2"
os.makedirs(OUT, exist_ok=True)
RESULTS = os.path.join(OUT, "runs.jsonl")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def reset_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

env = {
    "python": platform.python_version(), "torch": torch.__version__,
    "transformers": transformers.__version__, "sklearn": sklearn.__version__,
    "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
}
print("ENVIRONMENT:", env)
json.dump(env, open(os.path.join(OUT, "environment.json"), "w"), indent=2)

def done_keys():
    keys = set()
    if os.path.exists(RESULTS):
        for line in open(RESULTS):
            try: keys.add(json.loads(line)["key"])
            except Exception: pass
    return keys

def save(rec):
    with open(RESULTS, "a") as f: f.write(json.dumps(rec) + "\n")

# ---------------------------------------------------------------------
# 1. DATA (identical sampling to the paper; extra columns only record
#    where each row came from, they do not change which rows are drawn)
# ---------------------------------------------------------------------
def load_data():
    url = "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv"
    dav = pd.read_csv(url)
    dav["binary_label"] = dav["class"].apply(lambda x: 0 if x == 2 else 1)
    dav["source_id"] = "davidson_row_" + dav.index.astype(str)
    dav_s = dav.sample(n=5000, random_state=SEED).reset_index(drop=True)

    he = load_dataset("cardiffnlp/tweet_eval", "hate")
    tr = pd.DataFrame(he["train"]); tr["source_split"] = "train"; tr["source_id"] = "tweeteval_hate_train_" + tr.index.astype(str)
    te = pd.DataFrame(he["test"]);  te["source_split"] = "test";  te["source_id"] = "tweeteval_hate_test_" + te.index.astype(str)
    he_all = pd.concat([tr, te])
    he_s = he_all.sample(n=5000, random_state=SEED).reset_index(drop=True)
    return {
        "Davidson": {"texts": dav_s["tweet"].values, "labels": dav_s["binary_label"].values,
                     "ids": dav_s["source_id"].values, "split": np.array(["all"] * 5000),
                     "pool_size": len(dav)},
        "HatEval": {"texts": he_s["text"].values, "labels": he_s["label"].values,
                    "ids": he_s["source_id"].values, "split": he_s["source_split"].values,
                    "pool_size": len(he_all), "validation_split_size": len(he["validation"])},
    }

def norm_text(t):
    t = str(t).lower()
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"\brt\b", " ", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

DATA = load_data()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
FOLDS = {ds: list(skf.split(d["texts"], d["labels"])) for ds, d in DATA.items()}

# ---------------------------------------------------------------------
# 2. PART C: data audit + TF-IDF/SVM inside each fold
# ---------------------------------------------------------------------
audit = {}
if "C" in PARTS:
    for ds, d in DATA.items():
        texts, labels = d["texts"], d["labels"]
        fold_of = np.zeros(len(texts), dtype=int)
        for f, (_, va) in enumerate(FOLDS[ds]): fold_of[va] = f + 1
        pd.DataFrame({"row": np.arange(len(texts)), "source_id": d["ids"], "source_split": d["split"],
                      "label": labels, "fold": fold_of}).to_csv(os.path.join(OUT, f"sample_ids_folds_{ds}.csv"), index=False)
        raw = pd.Series(texts).astype(str).str.strip()
        nrm = pd.Series([norm_text(t) for t in texts])
        exact_dup = int(raw.duplicated().sum())
        near_dup = int(nrm.duplicated().sum())
        cross = 0; conflict = 0
        for tr, va in FOLDS[ds]:
            trset = set(nrm.iloc[tr]); cross += int(sum(t in trset for t in nrm.iloc[va]))
        g = pd.DataFrame({"n": nrm, "y": labels}).groupby("n")["y"].nunique()
        conflict = int((g > 1).sum())
        audit[ds] = {"pool_size": int(d["pool_size"]), "exact_duplicates_in_sample": exact_dup,
                     "normalized_near_duplicates_in_sample": near_dup,
                     "val_items_with_near_duplicate_in_train_total_over_folds": cross,
                     "near_duplicate_groups_with_conflicting_labels": conflict,
                     "source_split_counts": pd.Series(d["split"]).value_counts().to_dict()}
        if "validation_split_size" in d: audit[ds]["tweeteval_validation_split_not_used"] = int(d["validation_split_size"])
        # SVM baseline, vectorizer fitted on the training fold only
        for f, (tr, va) in enumerate(FOLDS[ds]):
            key = f"{ds}|svm|top2|{f}"
            if key in done_keys(): continue
            vec = TfidfVectorizer(max_features=2000)   # word unigrams, lowercase, default tokenizer, no stop-words, min_df=1
            Xtr = vec.fit_transform(texts[tr]); Xva = vec.transform(texts[va])
            svm = SVC(kernel="linear", class_weight="balanced", C=1.0)   # no hyperparameter search
            svm.fit(Xtr, labels[tr]); pred = svm.predict(Xva)
            p, r, f1c, sup = precision_recall_fscore_support(labels[va], pred, labels=[0, 1], zero_division=0)
            save({"key": key, "dataset": ds, "model": "svm", "freeze": "-", "fold": f,
                  "acc": accuracy_score(labels[va], pred) * 100,
                  "macro_f1": precision_recall_fscore_support(labels[va], pred, average="macro", zero_division=0)[2] * 100,
                  "precision": (p * 100).tolist(), "recall": (r * 100).tolist(), "f1": (f1c * 100).tolist(),
                  "support": sup.tolist(), "confusion": confusion_matrix(labels[va], pred, labels=[0, 1]).tolist()})
    json.dump(audit, open(os.path.join(OUT, "data_audit.json"), "w"), indent=2)
    print("DATA AUDIT:", json.dumps(audit, indent=2))

# ---------------------------------------------------------------------
# 3. MODELS
# ---------------------------------------------------------------------
class Net(nn.Module):
    """DistilBERT [CLS] -> head. head in {linear, moe, mlp}; gate in {router, uniform, global}."""
    def __init__(self, head="linear", K=4, hid=64, gate="router", freeze="top2"):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        for name, p in self.bert.named_parameters():
            if freeze == "frozen": p.requires_grad = False
            elif freeze == "full": p.requires_grad = True
            else: p.requires_grad = ("layer.5" in name or "layer.4" in name)
        self.head, self.gate, self.K = head, gate, K
        if head == "moe":
            self.experts = nn.ModuleList([nn.Sequential(nn.Linear(768, hid), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hid, 768)) for _ in range(K)])
            if gate == "router":   self.router = nn.Linear(768, K)
            elif gate == "global": self.gate_logits = nn.Parameter(torch.zeros(K))
        elif head == "mlp":
            self.mlp = nn.Sequential(nn.Linear(768, hid), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hid, 768))
        self.classifier = nn.Linear(768, 2)

    def head_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("bert.")]

    def forward(self, ids, mask):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0, :]
        w = None
        if self.head == "moe":
            if self.gate == "router":   w = torch.softmax(self.router(h), dim=-1)
            elif self.gate == "uniform": w = torch.full((h.size(0), self.K), 1.0 / self.K, device=h.device)
            else:                        w = torch.softmax(self.gate_logits, dim=-1).unsqueeze(0).expand(h.size(0), -1)
            e = torch.stack([ex(h) for ex in self.experts], dim=1)
            h = h + torch.sum(w.unsqueeze(-1) * e, dim=1)
        elif self.head == "mlp":
            h = h + self.mlp(h)
        return self.classifier(h), w

MODELS = {   # name: (constructor kwargs, differential LR?)
    "std":         (dict(head="linear"), False),
    "std_difflr":  (dict(head="linear"), True),
    "moe4":        (dict(head="moe", K=4, hid=64, gate="router"), True),
    "mlp_matched": (dict(head="mlp", hid=256), True),
    "uniform4":    (dict(head="moe", K=4, hid=64, gate="uniform"), True),
    "globalgate4": (dict(head="moe", K=4, hid=64, gate="global"), True),
    "moe16":       (dict(head="moe", K=16, hid=256, gate="router"), True),
}

tok = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

def run(ds, fold, name, freeze):
    kwargs, difflr = MODELS[name]
    d = DATA[ds]; tr, va = FOLDS[ds][fold]
    ytr, yva = d["labels"][tr], d["labels"][va]
    enc_tr = tok(list(d["texts"][tr]), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    enc_va = tok(list(d["texts"][va]), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    reset_seed()
    tr_loader = DataLoader(TensorDataset(enc_tr["input_ids"], enc_tr["attention_mask"], torch.tensor(ytr)), batch_size=BATCH_SIZE, shuffle=True)
    va_loader = DataLoader(TensorDataset(enc_va["input_ids"], enc_va["attention_mask"], torch.tensor(yva)), batch_size=BATCH_SIZE)
    cw = torch.tensor([len(ytr) / (2.0 * (ytr == 0).sum()), len(ytr) / (2.0 * (ytr == 1).sum())], dtype=torch.float)
    model = Net(freeze=freeze, **kwargs).to(device)
    n_head = sum(p.numel() for p in model.head_params()) - (768 * 2 + 2)   # added head params, excluding the 2-way classifier
    if difflr:
        opt = AdamW([{"params": model.bert.parameters(), "lr": LR_BACKBONE},
                     {"params": model.head_params(), "lr": LR_HEAD}])          # torch default weight_decay=0.01
    else:
        opt = AdamW(model.parameters(), lr=LR_BACKBONE)
    crit = nn.CrossEntropyLoss(weight=cw.to(device))
    for _ in range(EPOCHS):                                                    # constant LR, no warm-up, no early stopping
        model.train()
        for ids, mask, y in tr_loader:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            opt.zero_grad(); logits, _ = model(ids, mask); crit(logits, y).backward(); opt.step()
    model.eval(); preds, W = [], []
    if device.type == "cuda": torch.cuda.synchronize()
    t_inf = time.perf_counter()
    with torch.no_grad():
        for ids, mask, y in va_loader:
            logits, w = model(ids.to(device), mask.to(device))
            preds.append(logits.argmax(1).cpu().numpy())
            if w is not None: W.append(w.cpu().numpy())
    if device.type == "cuda": torch.cuda.synchronize()
    infer_ms = (time.perf_counter() - t_inf) * 1000 / len(yva)          # inference time per tweet, batch 16, incl. transfer
    # batch-1 latency on 200 validation tweets (what a single moderation request would see)
    lat = []
    with torch.no_grad():
        for i in range(min(220, len(yva))):
            x_ids = enc_va["input_ids"][i:i+1].to(device); x_m = enc_va["attention_mask"][i:i+1].to(device)
            if device.type == "cuda": torch.cuda.synchronize()
            t1 = time.perf_counter(); model(x_ids, x_m)
            if device.type == "cuda": torch.cuda.synchronize()
            if i >= min(20, len(yva) // 4): lat.append((time.perf_counter() - t1) * 1000)          # first 20 are warm-up
    pred = np.concatenate(preds)
    p, r, f1c, sup = precision_recall_fscore_support(yva, pred, labels=[0, 1], zero_division=0)
    rec = {"dataset": ds, "model": name, "freeze": freeze, "fold": fold, "added_head_params": int(n_head),
           "acc": accuracy_score(yva, pred) * 100,
           "macro_f1": precision_recall_fscore_support(yva, pred, average="macro", zero_division=0)[2] * 100,
           "precision": (p * 100).tolist(), "recall": (r * 100).tolist(), "f1": (f1c * 100).tolist(),
           "support": sup.tolist(), "confusion": confusion_matrix(yva, pred, labels=[0, 1]).tolist(),
           "infer_ms_per_tweet_b16": infer_ms, "latency_ms_b1_median": float(np.median(lat)) if lat else None,
           "total_params": int(sum(p.numel() for p in model.parameters()))}
    if W:
        W = np.concatenate(W); u = W.mean(0)
        rec["util"] = u.tolist()
        rec["H_agg_fold"] = float(-(u * np.log(u + 1e-12)).sum())
        rec["H_perex_fold"] = float((-(W * np.log(W + 1e-12)).sum(1)).mean())
    del model; torch.cuda.empty_cache()
    return rec

jobs = []
if "A" in PARTS: jobs += [(ds, f, m, "top2") for ds in DATA for m in MODELS for f in range(5)]
if "B" in PARTS: jobs += [(ds, f, m, fr) for ds in DATA for fr in ("frozen", "full") for m in ("std", "moe4") for f in range(5)]

t0 = time.time(); finished = 0
for (ds, f, m, fr) in jobs:
    key = f"{ds}|{m}|{fr}|{f}"
    if key in done_keys(): continue
    ts = time.time(); rec = run(ds, f, m, fr); rec["key"] = key; save(rec); finished += 1
    left = sum(1 for j in jobs if f"{j[0]}|{j[2]}|{j[3]}|{j[1]}" not in done_keys())
    print(f"{key}: acc {rec['acc']:.2f}  macroF1 {rec['macro_f1']:.2f}  ({(time.time()-ts)/60:.1f} min)  runs left: {left}  "
          f"ETA ~{left*(time.time()-t0)/finished/60:.0f} min")

# ---------------------------------------------------------------------
# 4. SUMMARY
# ---------------------------------------------------------------------
df = pd.DataFrame([json.loads(l) for l in open(RESULTS)])
def tost(a, b, D=1.0, corrected=False):
    d = np.array(a) - np.array(b); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    if corrected: se *= np.sqrt((1 / n + 1 / (n - 1)) * n)   # Nadeau-Bengio correction for overlapping CV training sets (test/train = 1/(k-1))
    if se == 0: return m, se, 0.0
    p = max(1 - stats.t.cdf((m + D) / se, n - 1), stats.t.cdf((m - D) / se, n - 1))
    return m, se, p
def min_margin(a, b, corrected=False):
    for D in np.arange(0.01, 10, 0.01):
        if tost(a, b, D, corrected)[2] < 0.05: return round(float(D), 2)
    return None

summary = {"environment": env, "audit": audit, "models": {}, "tost": {}}
for (ds, m, fr), g in df.groupby(["dataset", "model", "freeze"]):
    g = g.sort_values("fold")
    cm = np.array(g["confusion"].tolist()).sum(0)
    s = {"n_folds": len(g), "acc_folds": g["acc"].round(2).tolist(), "f1_folds": g["macro_f1"].round(2).tolist(),
         "acc_mean": round(g["acc"].mean(), 2), "acc_sd": round(g["acc"].std(ddof=1), 2),
         "f1_mean": round(g["macro_f1"].mean(), 2), "f1_sd": round(g["macro_f1"].std(ddof=1), 2),
         "per_class_P_R_F1_mean": {c: [round(np.mean([x[i] for x in g[k]]), 2) for k in ("precision", "recall", "f1")] for i, c in enumerate(("Normal", "Toxic"))},
         "confusion_summed_over_folds[[TN,FP],[FN,TP]]": cm.tolist()}
    if "added_head_params" in g and g["added_head_params"].notna().any(): s["added_head_params"] = int(g["added_head_params"].iloc[0])
    if "infer_ms_per_tweet_b16" in g and g["infer_ms_per_tweet_b16"].notna().any():
        s["infer_ms_per_tweet_b16_mean"] = round(g["infer_ms_per_tweet_b16"].mean(), 3)
        s["latency_ms_b1_median_mean"] = round(g["latency_ms_b1_median"].mean(), 3)
        s["total_params"] = int(g["total_params"].iloc[0])
    if "util" in g and g["util"].notna().any():
        U = np.array(g["util"].tolist()); um = U.mean(0)
        s["util_mean_over_folds"] = um.round(3).tolist()
        s["H_agg_mean_of_folds"] = round(g["H_agg_fold"].mean(), 3)
        s["H_of_mean_util"] = round(float(-(um * np.log(um)).sum()), 3)
        s["H_perex_mean_of_folds"] = round(g["H_perex_fold"].mean(), 3)
    summary["models"][f"{ds}|{m}|{fr}"] = s
for ds in DATA:
    base = df[(df.dataset == ds) & (df.freeze == "top2")]
    for ref in ("std", "std_difflr", "moe4"):
        R = base[base.model == ref].sort_values("fold")
        if len(R) < 5: continue
        for m in base.model.unique():
            M = base[base.model == m].sort_values("fold")
            if m == ref or len(M) < 5: continue
            for metric, col in (("acc", "acc"), ("macro_f1", "macro_f1")):
                md, se, p = tost(M[col].values, R[col].values)
                summary["tost"][f"{ds}|{m}_vs_{ref}|{metric}"] = {"mean_diff": round(md, 3), "se": round(se, 3),
                                                                   "max_p_at_1pp": round(p, 4), "min_equiv_margin": min_margin(M[col].values, R[col].values),
                                                                   "max_p_at_1pp_corrected": round(tost(M[col].values, R[col].values, 1.0, True)[2], 4),
                                                                   "min_equiv_margin_corrected": min_margin(M[col].values, R[col].values, True)}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("\n" + "=" * 30 + " SUMMARY FOR CLAUDE (copy everything below) " + "=" * 30)
print(json.dumps(summary, indent=1))
