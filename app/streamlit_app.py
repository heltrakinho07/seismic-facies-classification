"""
streamlit_app.py - Dashboard Web para classificacao de facies sismicas (Deep Learning / U-Net).
"""
import sys
from pathlib import Path
import streamlit as st
import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from unet_model import UNet

st.set_page_config(page_title="Seismic Facies AI", page_icon="🌍", layout="wide")
st.markdown("""<style>div[data-testid="stMetricValue"] { color: #F94C10; }</style>""", unsafe_allow_html=True)

# Cores para as facies
FACIES_COLORS = {
    0: [0, 0, 0, 0],         # Shale (Transparente)
    1: [255, 215, 0, 150],   # Sandstone (Amarelo)
    2: [138, 43, 226, 150],  # Salt Dome (Roxo)
    3: [220, 20, 60, 150]    # Basement (Vermelho)
}

FACIES_NAMES = {
    0: "Shale / Background",
    1: "Sandstone (Top Layers)",
    2: "Salt Dome",
    3: "Basement (Noisy Base)"
}

@st.cache_resource
def load_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(n_channels=1, n_classes=4).to(device)
    model.load_state_dict(torch.load('models/best_unet.pth', map_location=device))
    model.eval()
    return model, device

try:
    model, device = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error("Modelo nao encontrado. Por favor, execute a pipeline de treino primeiro.")

with st.sidebar:
    st.title("Seismic Facies AI")
    st.markdown("Segmentacao Automatica de Fácies Geologicas usando **U-Net (PyTorch)**.")
    st.divider()
    
    modo = st.radio("Selecione a fonte dos dados:", ["Imagens de Teste (Geradas)", "Upload Manual"])
    alpha = st.slider("Transparencia da Mascara", 0.1, 1.0, 0.5)
    
    st.divider()
    st.markdown("### Legenda das Facies:")
    st.markdown("🟡 **Sandstone** (Areia)")
    st.markdown("🟪 **Salt Dome** (Sal)")
    st.markdown("🔴 **Basement** (Embasamento)")
    st.markdown("⬛ **Shale** (Argila / Fundo)")

st.title("Analise Sismica Assistida por Inteligencia Artificial")

def process_image(img_array):
    # Pre-processamento
    if len(img_array.shape) > 2:
        img_array = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        
    img_array = cv2.resize(img_array, (256, 256))
    tensor = torch.from_numpy(img_array).float().unsqueeze(0).unsqueeze(0) / 255.0
    
    # Inferencia
    with torch.no_grad():
        tensor = tensor.to(device)
        output = model(tensor)
        pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()
        
    # Criar Overlay
    overlay = np.zeros((256, 256, 4), dtype=np.uint8)
    for class_idx, color in FACIES_COLORS.items():
        overlay[pred_mask == class_idx] = color
        
    # Aplicar Alpha
    overlay[:, :, 3] = (overlay[:, :, 3] * alpha).astype(np.uint8)
        
    return img_array, pred_mask, overlay

if model_loaded:
    if modo == "Imagens de Teste (Geradas)":
        try:
            X_test = np.load('data/processed/X_test.npy')
            idx = st.slider("Selecione a Amostra de Teste", 0, len(X_test)-1, 0)
            img = X_test[idx]
        except:
            st.error("Dados de teste nao encontrados em data/processed/X_test.npy")
            st.stop()
    else:
        uploaded_file = st.file_uploader("Upload Secção Sismica (JPG/PNG)", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            img = np.array(image)
        else:
            st.info("Por favor, faca upload de uma imagem sismica para prosseguir.")
            st.stop()
            
    # Processamento
    orig_img, mask, overlay = process_image(img)
    
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.subheader("1. Secção Sísmica")
        fig = go.Figure(go.Image(z=np.stack([orig_img]*3, axis=-1)))
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=0), width=350, height=350, template="plotly_dark")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)
        
    with c2:
        st.subheader("2. Mascara Prevista (U-Net)")
        fig = go.Figure(go.Image(z=cv2.cvtColor(overlay[:, :, :3], cv2.COLOR_RGB2BGR))) # Remover alpha para ver solidamente
        # Modificar array para mostrar so cores fortes na vista central
        solid_mask = np.zeros((256, 256, 3), dtype=np.uint8)
        for c_idx, c_val in FACIES_COLORS.items():
            if c_idx != 0:
                solid_mask[mask == c_idx] = c_val[:3]
        fig = go.Figure(go.Image(z=solid_mask))
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=0), width=350, height=350, template="plotly_dark")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

    with c3:
        st.subheader("3. Resultado Final (Overlay)")
        
        # Combinar imagem original com overlay para o Plotly (que as vezes lida mal com alpha direto)
        rgb_img = np.stack([orig_img]*3, axis=-1)
        # Pil composite
        bg = Image.fromarray(rgb_img).convert("RGBA")
        fg = Image.fromarray(overlay).convert("RGBA")
        combined = Image.alpha_composite(bg, fg)
        
        fig = go.Figure(go.Image(z=np.array(combined)))
        fig.update_layout(margin=dict(l=0, r=0, b=0, t=0), width=350, height=350, template="plotly_dark")
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False, autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)
        
    # Calcular percentagens para metricas
    total_pixels = 256 * 256
    sand_pct = np.sum(mask == 1) / total_pixels * 100
    salt_pct = np.sum(mask == 2) / total_pixels * 100
    base_pct = np.sum(mask == 3) / total_pixels * 100
    
    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric("Proporcao Sandstone", f"{sand_pct:.1f}%")
    m2.metric("Proporcao Salt Dome", f"{salt_pct:.1f}%")
    m3.metric("Proporcao Basement", f"{base_pct:.1f}%")
