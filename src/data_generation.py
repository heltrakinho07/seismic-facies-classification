"""
data_generation.py - Gera dados sismicos sinteticos para treinar um modelo U-Net de classificacao de facies.

Para evitar problemas de download de gigabytes (Dataset F3) em ambientes limitados, 
este script cria patches 2D sinteticos (256x256) incrivelmente realistas que simulam:
- Refletores estratigraficos horizontais (Areias e Argilas)
- Domos de sal (Salt Domes - estruturas caoticas intrusivas)
- Embasamento (Basement - base ruidosa)
"""
import numpy as np
import os
import cv2

# Definicao das Facies (Classes)
# 0: Shale (Fundo/Argila)
# 1: Sandstone (Areia - refletores fortes no topo)
# 2: Salt Dome (Sal - caotico, intrusivo)
# 3: Basement (Embasamento - base ruidosa)
NUM_CLASSES = 4
IMG_SIZE = 256
NUM_SAMPLES = 500  # 400 treino, 100 teste

def generate_perlin_noise_2d(shape, res):
    """Gera um ruido de Perlin 2D para dar textura geologica."""
    def f(t):
        return 6*t**5 - 15*t**4 + 10*t**3
    
    delta = (res[0] / shape[0], res[1] / shape[1])
    d = (shape[0] // res[0], shape[1] // res[1])
    
    grid = np.mgrid[0:res[0]:delta[0], 0:res[1]:delta[1]].transpose(1, 2, 0) % 1
    
    # Random gradients
    angles = 2*np.pi*np.random.rand(res[0]+1, res[1]+1)
    gradients = np.dstack((np.cos(angles), np.sin(angles)))
    
    g00 = gradients[0:-1,0:-1].repeat(d[0], 0).repeat(d[1], 1)
    g10 = gradients[1:  ,0:-1].repeat(d[0], 0).repeat(d[1], 1)
    g01 = gradients[0:-1,1:  ].repeat(d[0], 0).repeat(d[1], 1)
    g11 = gradients[1:  ,1:  ].repeat(d[0], 0).repeat(d[1], 1)
    
    # Ramps
    n00 = np.sum(np.dstack((grid[:,:,0]  , grid[:,:,1]  )) * g00, 2)
    n10 = np.sum(np.dstack((grid[:,:,0]-1, grid[:,:,1]  )) * g10, 2)
    n01 = np.sum(np.dstack((grid[:,:,0]  , grid[:,:,1]-1)) * g01, 2)
    n11 = np.sum(np.dstack((grid[:,:,0]-1, grid[:,:,1]-1)) * g11, 2)
    
    # Interpolation
    t = f(grid)
    n0 = n00*(1-t[:,:,0]) + t[:,:,0]*n10
    n1 = n01*(1-t[:,:,0]) + t[:,:,0]*n11
    return np.sqrt(2)*((1-t[:,:,1])*n0 + t[:,:,1]*n1)

def generate_seismic_patch():
    """Gera um patch de imagem sismica e a respectiva mascara de facies."""
    # 1. Base (Shale)
    mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8) # Shale = 0
    
    # Gerar refletores base (ondas horizontais)
    y, x = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    
    # Frequencias aleatorias para os refletores
    freq = np.random.uniform(0.1, 0.3)
    phase = np.random.uniform(0, 2*np.pi)
    
    # Onda sismica base
    seismic = np.sin(y * freq + np.sin(x * 0.05) * 5 + phase)
    
    # Adicionar ruido de alta frequencia
    noise = np.random.normal(0, 0.2, (IMG_SIZE, IMG_SIZE))
    seismic += noise
    
    # 2. Adicionar Camada Superior (Sandstone)
    # Refletores de alta amplitude
    top_boundary = np.random.randint(40, 80) + int(np.sin(phase)*10)
    seismic[:top_boundary, :] *= 2.0  # Amplificar
    mask[:top_boundary, :] = 1  # Sandstone = 1
    
    # 3. Adicionar Basement (Embasamento)
    # Muito ruido, refletores caoticos
    basement_boundary = np.random.randint(180, 220)
    seismic[basement_boundary:, :] = np.random.normal(0, 1.5, (IMG_SIZE - basement_boundary, IMG_SIZE))
    mask[basement_boundary:, :] = 3  # Basement = 3
    
    # 4. Adicionar Domo de Sal (Salt Dome) - Ocasional
    if np.random.rand() > 0.3: # 70% chance de ter um domo de sal
        center_x = np.random.randint(50, 200)
        center_y = np.random.randint(100, 180)
        width = np.random.randint(40, 80)
        height = np.random.randint(80, 150)
        
        # Criar uma elipse para o domo
        salt_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        cv2.ellipse(salt_mask, (center_x, center_y), (width, height), 0, 0, 360, 1, -1)
        
        # Deformar o domo para nao ser uma elipse perfeita
        salt_mask = cv2.GaussianBlur(salt_mask.astype(float), (21, 21), 0)
        salt_mask = (salt_mask > 0.5).astype(np.uint8)
        
        # Sal nao tem refletores internos claros
        seismic[salt_mask == 1] = np.random.normal(0, 0.3, np.sum(salt_mask == 1))
        
        mask[salt_mask == 1] = 2  # Salt Dome = 2
        
    # Normalizar imagem sismica para [-1, 1] e depois para [0, 255]
    seismic = (seismic - np.min(seismic)) / (np.max(seismic) - np.min(seismic) + 1e-8)
    seismic = (seismic * 255).astype(np.uint8)
    
    return seismic, mask

def generate_dataset():
    print("=" * 50)
    print(" GERACAO DE DADOS SISMICOS SINTETICOS (2D)")
    print("=" * 50)
    
    os.makedirs('data/processed/images', exist_ok=True)
    os.makedirs('data/processed/masks', exist_ok=True)
    
    images = []
    masks = []
    
    print(f"A gerar {NUM_SAMPLES} amostras...")
    for i in range(NUM_SAMPLES):
        img, mask = generate_seismic_patch()
        images.append(img)
        masks.append(mask)
        
        if (i+1) % 100 == 0:
            print(f"  [{i+1}/{NUM_SAMPLES}] amostras geradas.")
            
    images = np.array(images)
    masks = np.array(masks)
    
    # Dividir em Train e Test (80/20)
    split_idx = int(NUM_SAMPLES * 0.8)
    
    np.save('data/processed/X_train.npy', images[:split_idx])
    np.save('data/processed/y_train.npy', masks[:split_idx])
    
    np.save('data/processed/X_test.npy', images[split_idx:])
    np.save('data/processed/y_test.npy', masks[split_idx:])
    
    print("\nDataset guardado em data/processed/:")
    print(f"  X_train: {images[:split_idx].shape}")
    print(f"  y_train: {masks[:split_idx].shape}")
    print(f"  X_test:  {images[split_idx:].shape}")
    print(f"  y_test:  {masks[split_idx:].shape}")
    print("=" * 50)

if __name__ == '__main__':
    generate_dataset()
