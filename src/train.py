"""
train.py - Treina a U-Net para segmentar facies sismicas sinteticas.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from unet_model import UNet

class SeismicDataset(Dataset):
    def __init__(self, images, masks):
        # As imagens numpy devem ser (N, H, W) e precisamos converter para (N, C, H, W)
        self.images = torch.from_numpy(images).float().unsqueeze(1) / 255.0
        self.masks = torch.from_numpy(masks).long()
        
    def __len__(self):
        return len(self.images)
        
    def __getitem__(self, idx):
        return self.images[idx], self.masks[idx]

def calculate_iou(preds, labels, num_classes):
    """Calcula o Mean Intersection over Union (mIoU)."""
    preds = torch.argmax(preds, dim=1)
    iou_list = []
    
    for cls in range(num_classes):
        pred_inds = preds == cls
        target_inds = labels == cls
        intersection = (pred_inds[target_inds]).long().sum().item()
        union = pred_inds.long().sum().item() + target_inds.long().sum().item() - intersection
        if union == 0:
            iou_list.append(float('nan'))
        else:
            iou_list.append(float(intersection) / float(max(union, 1)))
            
    # Ignorar classes nao presentes
    valid_ious = [iou for iou in iou_list if not np.isnan(iou)]
    return np.mean(valid_ious)

def train_unet():
    print("=" * 50)
    print(" TREINO DA U-NET (SEISMIC FACIES CLASSIFICATION)")
    print("=" * 50)
    
    # 1. Carregar Dados
    X_train = np.load('data/processed/X_train.npy')
    y_train = np.load('data/processed/y_train.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_test = np.load('data/processed/y_test.npy')
    
    print(f"Treino: {X_train.shape[0]} amostras | Teste: {X_test.shape[0]} amostras")
    
    train_dataset = SeismicDataset(X_train, y_train)
    test_dataset = SeismicDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # 2. Configurar Modelo e Hiperparametros
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"A utilizar device: {device}")
    
    model = UNet(n_channels=1, n_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    epochs = 10
    best_iou = 0.0
    
    train_losses = []
    test_ious = []
    
    # 3. Loop de Treino
    os.makedirs('models', exist_ok=True)
    
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        
        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        # Avaliacao
        model.eval()
        epoch_iou = 0
        
        with torch.no_grad():
            for images, masks in test_loader:
                images = images.to(device)
                masks = masks.to(device)
                outputs = model(images)
                epoch_iou += calculate_iou(outputs, masks, 4)
                
        avg_iou = epoch_iou / len(test_loader)
        test_ious.append(avg_iou)
        
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Val mIoU: {avg_iou:.4f}")
        
        # Guardar melhor modelo
        if avg_iou > best_iou:
            best_iou = avg_iou
            torch.save(model.state_dict(), 'models/best_unet.pth')
            
    print(f"\nTreino concluido. Melhor mIoU: {best_iou:.4f}")
    print("Modelo guardado em: models/best_unet.pth")
    
    # 4. Graficos de Treino
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, color='#F94C10', lw=2)
    plt.title('Training Loss (Cross Entropy)')
    plt.xlabel('Epoch')
    
    plt.subplot(1, 2, 2)
    plt.plot(test_ious, color='#2ECC71', lw=2)
    plt.title('Validation mIoU')
    plt.xlabel('Epoch')
    
    os.makedirs('reports', exist_ok=True)
    plt.tight_layout()
    plt.savefig('reports/training_curves.png')
    plt.close()
    
    print("Graficos guardados em: reports/training_curves.png")

if __name__ == '__main__':
    train_unet()
