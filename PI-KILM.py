import matplotlib.pyplot as plt
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from types import MethodType
from transformers import GPT2Config, GPT2Model, GPT2Tokenizer
import argparse
from GPT2_arch import AccustumGPT2Model, apply_side_adapter
from math import sqrt
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import glob
import os

def load_data_and_labels_from_csv(csv_file, ecm_file):
    """
    csv_file: {Charging_mean, Charging_length, Charging_slope, Charging_entropy, SOH}
    Prompt: physical information
    return: time_series_features, ecm_text, labels
    """
    # load time-series data
    df = pd.read_csv(csv_file)
    time_series_features = df.iloc[:, :4].values  # Charging_mean, Charging_length, Charging_slope, Charging_entropy

    if 'SOH' in df.columns:
        labels = df['SOH'].values
    else:
        labels = df.iloc[:, -1].values 
    labels = [float(label) for label in labels]

    with open(ecm_file, "r", encoding="utf-8") as f:
        ecm_text_lines = f.readlines()

    ecm_text = []
    i = 0
    while i < len(ecm_text_lines):
        content_lines = []
        while i < len(ecm_text_lines) and len(content_lines) < 4:
            line = ecm_text_lines[i].strip()
            if line: 
                content_lines.append(line)
            i += 1

        if len(content_lines) == 4:
            combined_text = "".join(content_lines)
            ecm_text.append(combined_text)

    if len(time_series_features) != len(ecm_text) or len(time_series_features) != len(labels):
        print(f"CSV: {len(time_series_features)}, ECM: {len(ecm_text)}, Labels: {len(labels)}")
        min_len = min(len(time_series_features), len(ecm_text), len(labels))
        time_series_features = time_series_features[:min_len]
        ecm_text = ecm_text[:min_len]
        labels = labels[:min_len]

    return time_series_features, ecm_text, labels

def load_multiple_datasets(csv_files, ecm_files):
    """
    load multiple datasets
    """
    all_time_series = []
    all_ecm_text = []
    all_labels = []

    for csv_file, ecm_file in zip(csv_files, ecm_files):
        time_series, ecm_text, labels = load_data_and_labels_from_csv(csv_file, ecm_file)
        all_time_series.append(time_series)
        all_ecm_text.extend(ecm_text)
        all_labels.extend(labels)

    all_time_series = np.vstack(all_time_series)

    if len(all_time_series) != len(all_ecm_text) or len(all_time_series) != len(all_labels):
        raise ValueError("The number of rows is inconsistent!")

    return all_time_series, all_ecm_text, all_labels

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class physics_enhancement_layer(nn.Module):
    def __init__(self, d_model=768, n_heads=8, d_keys=768, d_llm=768, attention_dropout=0.1):
        super(physics_enhancement_layer, self).__init__()
        d_keys = d_keys or (d_model // n_heads)
        # d_keys = 768,  n_heads=8

        self.query_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.key_projection = nn.Linear(d_model, d_keys * n_heads)
        self.value_projection = nn.Linear(d_model, d_keys * n_heads)

        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding, return_attention=False):
        x = target_embedding
        B, L, _ = target_embedding.shape    # [B, 4, 768]
        B, S, _ = source_embedding.shape    # [B, 1, 768]
        H = self.n_heads

        # Project features of different modalities onto a unified semantic space
        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(B, S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(B, S, H, -1)
        # print('target shape', target_embedding.shape)
        # print('source_embedding shape', source_embedding.shape)
        # print('value_embedding shape', value_embedding.shape)

        out, attn_weights = self.fuse(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        if return_attention:
            return self.out_projection(out) + x, attn_weights
            
        return self.out_projection(out) + x

    def fuse(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape  # [B, 4, 8, 96]

        scale = 1. / sqrt(E)

        # Calculate the dot product of Query and Key
        scores = torch.einsum("blhe,bshe->bhls", target_embedding, source_embedding)
        # scores.shape [B, 8, 4, S]

        # Attention weight matrix
        A = self.dropout(torch.softmax(scale * scores, dim=-1))

        reprogramming_embedding = torch.einsum("bhls,bshe->blhe", A, value_embedding)

        # [B, 8, 4, S] -> [B, 4, S]
        attn_weights = A.mean(dim=1)  

        return reprogramming_embedding, attn_weights


class SDataset(Dataset):
    def __init__(self, data, label, TS):
        self.prompt = data
        self.label = label
        self.ts = TS

    def __len__(self):
        return len(self.prompt)

    def __getitem__(self, idx):
        prompt = self.prompt[idx]
        label = self.label[idx]
        ts = self.ts[idx]

        return {
            "prompt": prompt,
            "labels": label,
            "TS": ts
        }

class estimator(nn.Module):
    def __init__(self, num_variables, feature_dim, hidden_dim, output_dim):
        super(estimator, self).__init__()

        self.biGRU = nn.GRU(input_size=feature_dim,
                            hidden_size=hidden_dim,
                            bidirectional=True,
                            batch_first=True)

        # Estimator: 256 -> 16 -> 1
        self.fc = nn.Sequential(
            nn.Linear(2 * hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, output_dim)
        )

    def forward(self, x):
        gru_out, _ = self.biGRU(x)
        pooled_out = torch.max(gru_out, dim=1)[0]   # [B, 2*hidden_dim] = [B, 256]
        output = self.fc(pooled_out)                # [B, 1]
        return output

class PIKILM(nn.Module):
    def __init__(self, configs, pool_strategy='last'):
        """
        Args:
            configs
            pool_strategy: 
                - 'last'
                - 'mean'
                - 'max'
        """
        super(PIKILM, self).__init__()
        self.d_llm = 768
        self.pool_strategy = pool_strategy  

        self.gpt2_config = GPT2Config.from_pretrained(r'gpt-2')
        self.model = AccustumGPT2Model.from_pretrained(
            r'gpt-2',
            local_files_only=True,
            config=self.gpt2_config
        )
        self.tokenizer = GPT2Tokenizer.from_pretrained(
            r'gpt-2',
            legacy=False,
            local_files_only=True,
        )

        # ==============================================================================
        # Side-Adapter based knowledge injection
        # ==============================================================================
        self.gpt2 = self.model.to(device)

        for param in self.gpt2.parameters():
            param.requires_grad = False  # GPT-2 remains frozen

        if getattr(configs, 'train_ln_wpe', False):
            for name, param in self.gpt2.named_parameters():
                if 'ln' in name or 'wpe' in name:
                    param.requires_grad = True

        # Inject side adapter into layers 8-12，r ≪ D = H×(d_k+d_v) 
        self.side_adapters = apply_side_adapter(
            self.gpt2,
            num_prompt_tokens=configs.side_m,
            r=configs.side_r,
            first_layer=configs.side_start_layer,
            last_layer=configs.side_end_layer,
        )

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token
        
        self.feature_embed = nn.Linear(1, configs.ts_channel).to(device)
        self.length_to_feature = nn.Linear(configs.ts_seq_len, configs.ts_channel).to(device)

        # Time Series Encoder
        self.ts_encoder_layer = nn.TransformerEncoderLayer(d_model=configs.ts_channel, nhead=8, batch_first=True,
                                                           norm_first=True, dropout=0.1).to(device)
        self.ts_encoder = nn.TransformerEncoder(self.ts_encoder_layer, num_layers=1).to(device)

        # Prompt Encoder
        self.prompt_encoder_layer = nn.TransformerEncoderLayer(d_model=configs.d_llm, nhead=8, batch_first=True,
                                                               norm_first=True, dropout=0.1).to(device)
        
        self.prompt_encoder = nn.TransformerEncoder(self.prompt_encoder_layer, num_layers=1).to(device)

        # physical information enhancement
        self.fuse_Layer = physics_enhancement_layer(d_model=configs.ts_channel, n_heads=8)


        self.Dimension_reduction = nn.Conv1d(configs.d_llm, configs.redimension, 1)
        # ==============================================================================
        # Side-Adapter parametes
        # ==============================================================================
        side_params = sum(p.numel() for adapter in self.side_adapters
                          for p in adapter.parameters())
        print(f"m={configs.side_m}, r={configs.side_r}, "
              f" Number of Trainable parameters ={side_params:,}")
        
        self.last_cross_attention_weights = None


    def forward(self, prompt, x):
        prompt = self.tokenizer(prompt, return_tensors='pt', padding='max_length', truncation=True, max_length=256)
        prompt = prompt.input_ids
        prompt = prompt.to(device)  # [32, 256]
        prompt_embeddings = self.gpt2.get_input_embeddings()(prompt)  # [32, 256]
        prompt_embeddings, _ = self.gpt2(inputs_embeds=prompt_embeddings)  # [B, E, N] = [32, 256, 768]
        # print('prompt_embeddings shape',prompt_embeddings.shape)

        prompt_embeddings = self.prompt_encoder(prompt_embeddings)   # [B, N, E]= [32, 256, 768]

        # prompt_embeddings = prompt_embeddings.permute(0, 2, 1)  # [B, E, N]
        prompt_embedding_pooled = self.norm_prompt(prompt_embeddings)   # [B, N, E]= [32, 256, 768]
        # print('prompt_embedding_pooled shape',prompt_embedding_pooled.shape)

        x = x.unsqueeze(2).to(device)   
        x = self.feature_embed(x)      # [B, 4, 768] 
        enc_ts = self.ts_encoder(x)  # [B, 4, 768] 
        enc_ts = self.norm_ecm(enc_ts)  # [B, 4, 768]

        # ========== Pysical information enhancement ==========
        x_cross, attn_weights = self.fuse_Layer(
            enc_ts, prompt_embedding_pooled, prompt_embedding_pooled,
            return_attention=True
        )   # x_cross: [B, 4, 768]

        x = self.estimator(x_cross)

        return x

def print_trainable_parameters(model):
    print("\n✅ Trainable Parameters:")
    total = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name:60s} | shape: {param.shape} | type: {param.dtype}")
            total += param.numel()
    print(f"\n🔢 Total trainable parameters: {total}")

parser = argparse.ArgumentParser()
parser.add_argument('--ts_seq_len', type=int, default=1)
parser.add_argument('--ts_channel', type=int, default=768)
parser.add_argument('--batch_size', type=int, default=1)
parser.add_argument('--epochs', type=int, default=20)
parser.add_argument('--learning_rate', type=float, default=0.0001)
parser.add_argument('--d_llm', type=int, default=768)
parser.add_argument('--redimension', type=int, default=32)

# ============================== Side-Adapter Hyperparameters ==============================
parser.add_argument('--side_m', type=int, default=256,
                    help='Consistent with the max length of the text prompt')
parser.add_argument('--side_r', type=int, default=64,
                    help='Bottleneck dimensionality reduction')
parser.add_argument('--side_start_layer', type=int, default=8,
                    help='Inject the starting transformer block (8≤i≤12)')
parser.add_argument('--side_end_layer', type=int, default=12,
                    help='end of injected transformer block')
parser.add_argument('--train_ln_wpe', type=lambda s: s.lower() == 'true', default=False,
                    help='additionally unfreeze LayerNorm and position encoding')
args = parser.parse_args()

# ==============================================================================
# Data file configuratio
# ==============================================================================
# Explanation:
# - Time series branch data:including Chargeing'mean, Chargeing-time, Chargeing_stlope, Chargeing_ontropy
# - Prompt data：including domain information; physical knowledge, ECM parameters
# - Training label: including SOH values
# ==============================================================================

# NCA dataset
nca_csv_files = [
    "Charge_dataset/NCA/CY25-025_1-#2_x.csv"
]
nca_ecm_files = [
    "Prompt_ECM/TONGJI_NCA/CY25-025_1-#2_x_ECM.txt"
]
# NCM dataset
ncm_csv_files = [
    "Charge_dataset/NCM/CY25-05_1-#8_x.csv"
]
ncm_ecm_files = [
    "Prompt_ECM/TONGJI_NMC/CY25-05_1-#8_x_ECM.txt"
]
# NCA-NCM dataset
nca_ncm_csv_files = [
    "Charge_dataset/NCA-NCM/CY25-05_1-#1_x.csv"
]
nca_ncm_ecm_files = [
    "Prompt_ECM/TONGJI_NCA_NMC/CY25-05_1-#1_x_ECM.txt"
]

# Test dataset
# NCA
test_nca_csv_files = [
    "Charge_dataset/NCA/CY25-025_1-#5_x.csv"
]
test_nca_ecm_files = [
    "Prompt_ECM/TONGJI_NCA/CY25-025_1-#5_x_ECM.txt"
]
# NCM
test_ncm_csv_files = [
    "Charge_dataset/NCM/CY25-05_1-#13_x.csv"
]
test_ncm_ecm_files = [
    "Prompt_ECM/TONGJI_NMC/CY25-05_1-#13_x_ECM.txt"
]
# NCA-NCM test dataset
test_nca_ncm_csv_files = [
    "Charge_dataset/NCA-NCM/CY25-05_1-#3_x.csv"
]
test_nca_ncm_ecm_files = [
    "Prompt_ECM/TONGJI_NCA_NMC/CY25-05_1-#3_x_ECM.txt"
]

# ==============================================================================
# Data loading
# ==============================================================================
# load NCA dataset
nca_time_series, nca_ecm_text, nca_labels = load_multiple_datasets(nca_csv_files, nca_ecm_files)

# load NCM dataset
ncm_time_series, ncm_ecm_text, ncm_labels = load_multiple_datasets(ncm_csv_files, ncm_ecm_files)

# # load NCA-NAM dataset
nca_ncm_time_series, nca_ncm_ecm_text, nca_ncm_labels = load_multiple_datasets(nca_ncm_csv_files, nca_ncm_ecm_files)

all_time_series = np.vstack([nca_time_series, ncm_time_series, nca_ncm_time_series])
all_ecm_text = nca_ecm_text + ncm_ecm_text + nca_ncm_ecm_text
all_labels = nca_labels + ncm_labels + nca_ncm_labels

TS = [torch.tensor(ts_features, dtype=torch.float32) for ts_features in all_time_series]

data = all_ecm_text 
label = all_labels 

train_dataset = SDataset(data, label, TS)
dataloader = DataLoader(train_dataset, args.batch_size, shuffle=True)

model=PIKILM(args).to(device)
print_trainable_parameters(model)

criterion = torch.nn.MSELoss()
optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.learning_rate)

num_epochs = args.epochs
label_encoder = LabelEncoder()

for epoch in range(num_epochs):
    total_loss = 0
    print(f"\n🟢 Epoch {epoch + 1}/{num_epochs} training...")
    for batch_idx, batch in enumerate(dataloader):
        prompt = batch["prompt"]
        labels = batch["labels"]
        ts = batch["TS"]
        optimizer.zero_grad()
        outputs = model(prompt, ts)
        labels = [float(i) for i in labels]
        labels = torch.tensor(labels).view(-1, 1).to(device)
        loss = criterion(outputs,labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        print(f"  🔁 Epoch {epoch + 1} | Batch {batch_idx + 1}/{len(dataloader)} | Loss: {loss.item():.4f}")

    avg_loss = total_loss / len(dataloader)
    print(f"Epoch {epoch + 1} - Loss: {total_loss / len(dataloader):.4f}")

# ==============================================================================
# Save model
# ==============================================================================
import os
from datetime import datetime
os.makedirs('Saved_model', exist_ok=True)

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
model_filename = f'Saved_model/PIKILM_model_{timestamp}.pth'
torch.save(model.state_dict(), model_filename)
print(f"\n✅ model is saved to: {model_filename}")

# ==============================================================================
# model test
# ==============================================================================
# Merge all test datasets
test_nca_time_series, test_nca_ecm_text, test_nca_labels = load_multiple_datasets(
    test_nca_csv_files, test_nca_ecm_files
)
test_ncm_time_series, test_ncm_ecm_text, test_ncm_labels = load_multiple_datasets(
    test_ncm_csv_files, test_ncm_ecm_files
)
test_nca_ncm_time_series, test_nca_ncm_ecm_text, test_nca_ncm_labels = load_multiple_datasets(
    test_nca_ncm_csv_files, test_nca_ncm_ecm_files
)

test_all_time_series = np.vstack([test_nca_time_series, test_ncm_time_series, test_nca_ncm_time_series])
test_all_ecm_text = test_nca_ecm_text + test_ncm_ecm_text + test_nca_ncm_ecm_text
test_all_labels = test_nca_labels + test_ncm_labels + test_nca_ncm_labels

test_TS = [torch.tensor(ts_features, dtype=torch.float32) for ts_features in test_all_time_series]
test_data = test_all_ecm_text
test_label = test_all_labels

test_dataset = SDataset(test_data, test_label, test_TS)
test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# ==============================================================================
# load trained model
# ==============================================================================
model_files = glob.glob('Saved_model/PIKILM_model_*.pth')
if model_files:
    latest_model_file = max(model_files, key=os.path.getctime)
    print(f"find the latest model: {latest_model_file}")
else:
    latest_model_file = 'Saved_model/PIKILM_model.pth'
    print(f"Use default file: {latest_model_file}")

model_test = PIKILM(args).to(device)
model_test.load_state_dict(torch.load(latest_model_file))
model_test.eval()
print("✅ Model loading completed")

# ==============================================================================
# model evaluation
# ==============================================================================
test_loss = 0
predictions = []
ground_truths = []

with torch.no_grad():
    for batch_idx, batch in enumerate(test_dataloader):
        prompt = batch["prompt"]
        labels = batch["labels"]
        ts = batch["TS"]

        outputs = model_test(prompt, ts)

        labels = [float(i) for i in labels]
        labels = torch.tensor(labels).view(-1, 1).to(device)

        loss = criterion(outputs, labels)
        test_loss += loss.item()

        predictions.append(outputs.cpu().numpy())
        ground_truths.append(labels.cpu().numpy())

        if (batch_idx + 1) % 100 == 0:
            print(f"Process {batch_idx + 1}/{len(test_dataloader)} sample")

avg_test_loss = test_loss / len(test_dataloader)
print(f"\n📊 MSE: {avg_test_loss:.6f}")

predictions = np.concatenate(predictions, axis=0).flatten()  
ground_truths = np.concatenate(ground_truths, axis=0).flatten() 

# ==============================================================================
# calculate metrics
# ==============================================================================
from sklearn.metrics import mean_squared_error, mean_absolute_error

# RMSE
rmse = np.sqrt(mean_squared_error(ground_truths, predictions))
# MAE
mae = mean_absolute_error(ground_truths, predictions)
# MAX
max_ae = np.max(np.abs(ground_truths - predictions))
print("\n" + "="*80)
print("📊 Model Evaluation Results")
print("="*80)
print(f"  Root Mean Squared Error (RMSE): {rmse:.6f}")
print(f"  Mean Absolute Error (MAE):      {mae:.6f}")
print(f"  Maximum Absolute Error (MAX):   {max_ae:.6f}")
print("="*80)

# ==============================================================================
# Visualize prediction results
# ==============================================================================
print("\nGenerating visualization plots...")

# Create figure
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Predictions vs ground truth (line plot)
ax1 = axes[0, 0]
ax1.plot(ground_truths, label='Ground Truth', alpha=0.8, linewidth=1.5)
ax1.plot(predictions, label='Predictions', alpha=0.8, linewidth=1.5, linestyle='--')
ax1.set_xlabel('Sample Index', fontsize=12)
ax1.set_ylabel('SOH Value', fontsize=12)
ax1.set_title('PI-KILM Predictions vs Ground Truth', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# 2. Scatter plot (predictions vs ground truth)
ax2 = axes[0, 1]
ax2.scatter(ground_truths, predictions, alpha=0.5, s=10)
ax2.plot([ground_truths.min(), ground_truths.max()],
         [ground_truths.min(), ground_truths.max()],
         'r--', lw=2, label='Ideal Prediction Line')
ax2.set_xlabel('Ground Truth SOH', fontsize=12)
ax2.set_ylabel('Predicted SOH', fontsize=12)
ax2.set_title('Predictions vs Ground Truth Scatter Plot', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.axis('equal')

# 3. Error distribution histogram
ax3 = axes[1, 0]
errors = predictions - ground_truths
ax3.hist(errors, bins=50, alpha=0.7, color='blue', edgecolor='black')
ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')
ax3.set_xlabel('Prediction Error (Prediction - Ground Truth)', fontsize=12)
ax3.set_ylabel('Frequency', fontsize=12)
ax3.set_title('Prediction Error Distribution', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3)

# 4. Relative error percentage
ax4 = axes[1, 1]
relative_errors = (errors / ground_truths) * 100
ax4.plot(relative_errors, alpha=0.7, linewidth=1)
ax4.axhline(y=0, color='red', linestyle='--', linewidth=2, label='Zero Error Line')
ax4.axhline(y=5, color='orange', linestyle=':', linewidth=1.5, label='±5% Error Line')
ax4.axhline(y=-5, color='orange', linestyle=':', linewidth=1.5)
ax4.set_xlabel('Sample Index', fontsize=12)
ax4.set_ylabel('Relative Error (%)', fontsize=12)
ax4.set_title('Relative Error Percentage', fontsize=14, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('Saved_model/PIKILM_test_results.png', dpi=300, bbox_inches='tight')
print("✅ Visualization plot saved to Saved_model/PIKILM_test_results.png")
plt.show()

# ==============================================================================
# Save test results
# ==============================================================================
print("\nSaving test results...")
import pandas as pd
results_df = pd.DataFrame({
    'Ground_Truth_SOH': ground_truths,
    'Predicted_SOH': predictions,
    'Absolute_Error': errors,
    'Relative_Error_Percentage': relative_errors
})
results_df.to_csv('Saved_model/PIKILM_test_results.csv', index=False, encoding='utf-8-sig')
print("✅ Test results saved to Saved_model/PIKILM_test_results.csv")

print("\n" + "="*80)
print("🎉 Testing completed! All results saved to the Saved_model folder")
print("="*80)