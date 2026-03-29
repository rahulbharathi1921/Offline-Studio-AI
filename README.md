# AnimeForge Dash

AnimeForge Dash is a powerful, **offline-first** local image stylizer. Transform your photos into cinematic portraits, storybook illustrations, or poster art using Stable Diffusion—all running locally on your hardware.

![AnimeForge Demo](https://via.placeholder.com/800x400?text=AnimeForge+UI+Preview) <!-- Replace with real screenshot after push -->

## 🌟 Features

- **Offline-First**: No data leaves your machine. No cloud-based processing.
- **Local Model Loading**: Easily drop in any Diffusers-compatible Stable Diffusion model.
- **Presets & Customization**: Simple sliders for Strength, Guidance, and Steps, plus pre-defined style filters.
- **HEIC/HEIF Support**: Directly upload photos from your iPhone or modern camera.
- **Enhanced Refinement**: Multi-pass generation for high-detail outputs.

## 🚀 Quick Start

### 1. Requirements

- **Python 3.10+**
- **NVIDIA GPU** with 4GB+ VRAM (Recommended for CUDA acceleration)
- ~10-20GB Disk space for models

### 2. Setup Environment

```powershell
# Clone the repository (once pushed)
# git clone https://github.com/YOUR_USERNAME/localGHIBHLI.git
# cd localGHIBHLI

# Create and activate virtual environment
python -m venv animeforge_env
.\animeforge_env\Scripts\Activate.ps1

# Install PyTorch with CUDA (Match your CUDA version)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu118

# Install remaining dependencies
pip install -r requirements.txt
```

### 3. Add Local Model

Place a Diffusers-format model in `models/sd/`. The structure should look like this:

```text
models/sd/
└── stable-diffusion-2-1-base/
    ├── model_index.json
    ├── unet/
    ├── vae/
    ├── tokenizer/
    └── ...
```

### 4. Run the App

```powershell
python app.py
```
Open your browser to `http://127.0.0.1:8050`.

## 📂 Project Structure

- `app.py`: Main Dash application and UI logic.
- `engine.py`: Wrapper for Stable Diffusion `Img2ImgPipeline`.
- `local_models.py`: Logic for discovering models under `models/sd/`.
- `style_prompts.py`: Curated prompt presets for cinematic and artistic looks.
- `assets/`: Custom CSS and static assets.

## ⚙️ Recommended Settings (4GB VRAM)

- **Quality**: `High Detail` (runs a second refinement pass).
- **Strength**: `0.30 - 0.45` (low preserves source; high restyles more).
- **Guidance**: `7.5 - 9.0`.
- **Steps**: `24 - 32`.

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
*Created by [Rahul](https://github.com/YOUR_GITHUB_PROFILE)*
