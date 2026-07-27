# Seismic Facies Classification (PyTorch U-Net)

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red.svg)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io/)

English Description Below | Descricao em Portugues Abaixo

---

## Descricao (Portugues)

Pipeline de **Computer Vision (Visão Computacional)** e **Deep Learning** focada na industria de Oil & Gas. O sistema utiliza uma rede neuronal **U-Net** construida do zero em **PyTorch** para ler imagens sísmicas (2D) e executar Segmentação Semântica, mapeando e classificando automaticamente diferentes fácies geológicas píxel a píxel.

### Principais Tecnologias
- **Python:** Linguagem principal da pipeline.
- **PyTorch:** Framework core de Deep Learning utilizado para desenhar, treinar e inferir com a arquitetura U-Net.
- **Torchvision:** Tratamento de tensores e manipulação de imagens.
- **NumPy:** Geração de dados sísmicos sintéticos (ruído fractal/Perlin e simulação estratigráfica) para ultrapassar a necessidade de descarregar os pesados (Gigabytes) blocos sísmicos habituais.
- **OpenCV:** Processamento de imagem e redimensionamento espacial.
- **Plotly / Matplotlib:** Overlay visual e transparências (Alpha blending) dos resultados segmentados.
- **Streamlit:** Dashboard interactivo para *upload* de novas imagens e visualização gráfica imediata da predição estrutural.

### Dataset
- Dataset de matrizes Numpy de 256x256 gerado algoritmicamente, simulando dados altamente complexos (estruturas de Sal, Embasamento Ruidoso e Refletores Horizontais Estratigráficos).
- Fácies definidas: Shale (0), Sandstone (1), Salt Dome (2), Basement (3).

### Arquitetura U-Net
- **Encoder:** Extração de features de alta resolução utilizando blocos de *Double Convolutions* seguidas de *Max Pooling*.
- **Decoder:** *Upsampling* e restauração da resolução espacial do output sísmico original.
- **Skip Connections:** Concatenação das features do Encoder no Decoder para garantir que não se perdem os contornos detalhados essenciais à precisão do limite geológico (horizontes e falhas).

### Como Executar

```bash
git clone https://github.com/heltrakinho07/seismic-facies-classification.git
cd seismic-facies-classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/data_generation.py
python src/train.py
streamlit run app/streamlit_app.py
```

---

## Description (English)

**Computer Vision** and **Deep Learning** pipeline focused on the Oil & Gas industry. The system uses a custom **U-Net** neural network built from scratch in **PyTorch** to read 2D seismic images and perform Semantic Segmentation, automatically mapping and classifying different geological facies pixel by pixel.

### Core Technologies
- **Python:** Main pipeline language.
- **PyTorch:** Core Deep Learning framework used to design, train and run inference with the U-Net architecture.
- **Torchvision:** Tensor handling and image manipulation.
- **NumPy:** Synthetic seismic data generation (fractal/Perlin noise and stratigraphic simulation) to overcome the need to download heavy (Gigabytes) industry standard seismic blocks.
- **OpenCV:** Image processing and spatial resizing.
- **Plotly / Matplotlib:** Visual overlay and transparency (Alpha blending) of the segmented results.
- **Streamlit:** Interactive Dashboard for uploading new images and immediate graphic visualization of the structural prediction.

### Dataset
- 256x256 Numpy array dataset algorithmically generated, simulating highly complex seismic data (Salt domes, Noisy Basement, and Stratigraphic Horizontal Reflectors).
- Defined Facies: Shale (0), Sandstone (1), Salt Dome (2), Basement (3).

### U-Net Architecture
- **Encoder:** High-resolution feature extraction using *Double Convolution* blocks followed by *Max Pooling*.
- **Decoder:** *Upsampling* and restoration of the original seismic spatial resolution.
- **Skip Connections:** Concatenation of the Encoder features into the Decoder to ensure that detailed contours essential for geological boundary precision (horizons and faults) are not lost.

### How to Run

```bash
git clone https://github.com/heltrakinho07/seismic-facies-classification.git
cd seismic-facies-classification
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/data_generation.py
python src/train.py
streamlit run app/streamlit_app.py
```
