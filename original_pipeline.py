import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim import AdamW
from transformers import DistilBertModel, DistilBertTokenizer
from datasets import load_dataset
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pandas as pd
import numpy as np
import random
import sys

# ==========================================
# 1. REPRODUCIBILITY & ENVIRONMENT
# ==========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 2. MODEL ARCHITECTURES
# ==========================================
class StandardBert(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        for name, param in self.bert.named_parameters():
            param.requires_grad = True if ("layer.5" in name or "layer.4" in name) else False
        self.classifier = nn.Linear(768, 2)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        return self.classifier(out)

class BertMoE(nn.Module):
    def __init__(self, num_experts=4):
        super().__init__()
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')
        for name, param in self.bert.named_parameters():
            param.requires_grad = True if ("layer.5" in name or "layer.4" in name) else False

        self.experts = nn.ModuleList([nn.Sequential(
            nn.Linear(768, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 768)
        ) for _ in range(num_experts)])

        self.router = nn.Sequential(nn.Linear(768, num_experts), nn.Softmax(dim=-1))
        self.classifier = nn.Linear(768, 2)

    def forward(self, input_ids, attention_mask):
        out = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]
        routing_weights = self.router(out)
        expert_outputs = torch.stack([expert(out) for expert in self.experts], dim=1)
        combined = torch.sum(routing_weights.unsqueeze(-1) * expert_outputs, dim=1)

        # FIX: Added Residual Connection to prevent bottleneck!
        final_rep = out + combined

        return self.classifier(final_rep), routing_weights

# ==========================================
# 3. DATA LOADING
# ==========================================
def load_datasets():
    datasets_dict = {}
    print("Loading Davidson...")
    url = "https://raw.githubusercontent.com/t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv"
    df_dav = pd.read_csv(url)
    df_dav['binary_label'] = df_dav['class'].apply(lambda x: 0 if x == 2 else 1)
    df_dav_sampled = df_dav.sample(n=5000, random_state=SEED).reset_index(drop=True)
    datasets_dict['Davidson'] = {'texts': df_dav_sampled['tweet'].values, 'labels': df_dav_sampled['binary_label'].values}

    print("Loading HatEval...")
    hateval = load_dataset("cardiffnlp/tweet_eval", "hate")
    df_hat = pd.concat([pd.DataFrame(hateval['train']), pd.DataFrame(hateval['test'])])
    df_hat_sampled = df_hat.sample(n=5000, random_state=SEED).reset_index(drop=True)
    datasets_dict['HatEval'] = {'texts': df_hat_sampled['text'].values, 'labels': df_hat_sampled['label'].values}

    return datasets_dict

# ==========================================
# 4. TRAINING & EVALUATION PIPELINE
# ==========================================
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
EPOCHS = 6 # FIX: Increased from 3 to 6
BATCH_SIZE = 16

def compute_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    _, _, f1_mac, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    return acc, f1_mac

def train_std(model_class, train_loader, val_loader, class_weights):
    model = model_class().to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            b_input_ids, b_mask, b_labels = [t.to(device) for t in batch]
            optimizer.zero_grad()
            outputs = model(b_input_ids, b_mask)
            loss = criterion(outputs, b_labels)
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in val_loader:
            b_input_ids, b_mask, b_labels = [t.to(device) for t in batch]
            outputs = model(b_input_ids, b_mask)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(b_labels.cpu().numpy())

    return compute_metrics(all_labels, all_preds)

def train_moe(model_class, train_loader, val_loader, class_weights):
    model = model_class().to(device)

    # FIX: Higher learning rate for the randomly initialized router/experts
    optimizer = AdamW([
        {'params': model.bert.parameters(), 'lr': 2e-5},
        {'params': model.experts.parameters(), 'lr': 1e-4},
        {'params': model.router.parameters(), 'lr': 1e-4},
        {'params': model.classifier.parameters(), 'lr': 1e-4}
    ])
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    for epoch in range(EPOCHS):
        model.train()
        for batch in train_loader:
            b_input_ids, b_mask, b_labels = [t.to(device) for t in batch]
            optimizer.zero_grad()
            outputs, _ = model(b_input_ids, b_mask)
            loss = criterion(outputs, b_labels)
            loss.backward()
            optimizer.step()

    model.eval()
    all_preds, all_labels = [], []
    all_routing_weights = []
    with torch.no_grad():
        for batch in val_loader:
            b_input_ids, b_mask, b_labels = [t.to(device) for t in batch]
            outputs, routing_w = model(b_input_ids, b_mask)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(b_labels.cpu().numpy())
            all_routing_weights.append(routing_w.cpu().numpy())

    metrics = compute_metrics(all_labels, all_preds)

    # Diagnostics: Mean utilization per expert
    routing_mat = np.concatenate(all_routing_weights, axis=0)
    mean_util = np.mean(routing_mat, axis=0)
    entropy = -np.sum(mean_util * np.log(mean_util + 1e-9))

    return metrics, mean_util, entropy

# ==========================================
# 5. EXECUTE 5-FOLD CV
# ==========================================
datasets = load_datasets()
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for ds_name, data in datasets.items():
    print(f"\n{'='*40}\nSTARTING DATASET: {ds_name}\n{'='*40}")
    texts, labels = data['texts'], data['labels']

    results = {'Std_Acc':[], 'MoE_Acc':[], 'MoE_Utils':[], 'MoE_Ent':[]}

    for fold, (train_idx, val_idx) in enumerate(skf.split(texts, labels)):
        print(f"\n--- Fold {fold+1}/5 ---")
        train_texts, val_texts = texts[train_idx], texts[val_idx]
        train_labels, val_labels = labels[train_idx], labels[val_idx]

        train_encodings = tokenizer(train_texts.tolist(), truncation=True, padding=True, max_length=128, return_tensors='pt')
        val_encodings = tokenizer(val_texts.tolist(), truncation=True, padding=True, max_length=128, return_tensors='pt')

        train_dataset = TensorDataset(train_encodings['input_ids'], train_encodings['attention_mask'], torch.tensor(train_labels))
        val_dataset = TensorDataset(val_encodings['input_ids'], val_encodings['attention_mask'], torch.tensor(val_labels))

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
        class_weights = torch.tensor([len(train_labels)/(2.0*sum(train_labels==0)), len(train_labels)/(2.0*sum(train_labels==1))], dtype=torch.float)

        # 1. Standard DistilBERT
        std_metrics = train_std(StandardBert, train_loader, val_loader, class_weights)
        results['Std_Acc'].append(std_metrics[0])

        # 2. DistilBERT-MoE
        moe_metrics, mean_util, entropy = train_moe(BertMoE, train_loader, val_loader, class_weights)
        results['MoE_Acc'].append(moe_metrics[0])
        results['MoE_Utils'].append(mean_util)
        results['MoE_Ent'].append(entropy)

        print(f"Std Fold {fold+1}: Acc={std_metrics[0]:.4f}")
        print(f"MoE Fold {fold+1}: Acc={moe_metrics[0]:.4f}")
        print(f"-> MoE Utilization: {[f'{u:.3f}' for u in mean_util]} (Entropy: {entropy:.3f})")

    print(f"\n*** FINAL {ds_name} ***")
    print(f"Std -> Acc: {np.mean(results['Std_Acc']):.4f} (±{np.std(results['Std_Acc']):.4f})")
    print(f"MoE -> Acc: {np.mean(results['MoE_Acc']):.4f} (±{np.std(results['MoE_Acc']):.4f})")
    print(f"Avg Expert Utilization: {[f'{u:.3f}' for u in np.mean(results['MoE_Utils'], axis=0)]}")