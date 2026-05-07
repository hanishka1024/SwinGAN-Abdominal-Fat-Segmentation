import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from torch.utils.data import DataLoader

# Import directly from your existing files
from model.swin_gan import SwinTransformerGAN
from train import AATTCTDataset, get_subject_splits

# --- CONFIGURATION ---
DATA_ROOT = "data/AATTCT-IDS" 
CHECKPOINT_PATH = "checkpoints/best.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def dice_coeff(pred, target):
    intersection = (pred * target).sum()
    return (2. * intersection) / (pred.sum() + target.sum() + 1e-7)

def run_evaluation():
    # 1. Setup Data using your train.py splits
    print(f"--- Initializing Evaluation on {DEVICE} ---")
    _, _, test_ids = get_subject_splits(DATA_ROOT, seed=42)
    dataset = AATTCTDataset(DATA_ROOT, test_ids)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    if len(dataset) == 0:
        print("Error: No data found. check your data_root path.")
        return

    # 2. Load Model
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Error: {CHECKPOINT_PATH} not found. Train the model first!")
        return

    model = SwinTransformerGAN(embed_dim=96).to(DEVICE)
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()

    # 3. Evaluation Loop
    y_true_all, y_pred_all = [], []
    v_dice, s_dice = [], []

    print(f"Processing {len(dataset)} test slices...")
    with torch.no_grad():
        for imgs, masks in tqdm(loader):
            imgs = imgs.to(DEVICE)
            masks = masks.to(DEVICE)

            # Get predictions
            logits = model(imgs)
            preds = (torch.sigmoid(logits) > 0.5).float()

            # VAT (Channel 0) and SAT (Channel 1) Dice
            v_dice.append(dice_coeff(preds[:, 0], masks[:, 0]).item())
            s_dice.append(dice_coeff(preds[:, 1], masks[:, 1]).item())

            # For Classification Report (Flatten and sample to save memory)
            y_true_all.append(masks.cpu().numpy().flatten()[::100])
            y_pred_all.append(preds.cpu().numpy().flatten()[::100])

    # 4. Results Generation
    y_true = np.concatenate(y_true_all)
    y_pred = np.concatenate(y_pred_all)

    print("\n" + "="*50)
    print("   B.TECH MAJOR PROJECT: ABDOFAT FINAL METRICS")
    print("="*50)
    print(f"MEAN VAT DICE: {np.mean(v_dice):.4f}")
    print(f"MEAN SAT DICE: {np.mean(s_dice):.4f}")
    print(f"ACCURACY:      {accuracy_score(y_true, y_pred):.4f}")
    print("-" * 50)
    print("CLASSIFICATION REPORT:")
    print(classification_report(y_true, y_pred, target_names=["Background", "Fat"]))

    # 5. Plot Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["BG", "Fat"], yticklabels=["BG", "Fat"])
    plt.title('Abdominal Fat Segmentation: Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.savefig('evaluation_results.png')
    print("\nConfusion Matrix saved as 'evaluation_results.png'")
    plt.show()

if __name__ == "__main__":
    run_evaluation()