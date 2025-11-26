"""
Model loader with automatic download functionality
"""
from pathlib import Path
import os


def get_default_model_path():
    """
    Get the path to the bundled default model.
    Downloads models automatically if they don't exist.
    
    Returns:
        str: Path to the default model directory
    """
    # Get the package directory
    package_dir = Path(__file__).parent
    model_dir = package_dir / "models"
    
    # Check if model files exist
    required_files = [
        model_dir / "dataset.json",
        model_dir / "plans.json",
        model_dir / "fold_all" / "checkpoint_final.pth"
    ]
    
    missing_files = [f for f in required_files if not f.exists()]
    
    if missing_files:
        print("=" * 60)
        print("ModernSurfer: Model weights not found")
        print("=" * 60)
        print("Model weights need to be downloaded on first use.")
        print(f"Missing files: {len(missing_files)}")
        for f in missing_files:
            print(f"  - {f.name}")
        print()
        
        # Try to download automatically
        try:
            from .model_downloader import download_models
            print("Attempting to download models automatically...")
            print("This may take a few minutes (model size: ~788 MB)")
            print()
            
            if download_models():
                print("✓ Models downloaded successfully!")
            else:
                raise Exception("Automatic download failed")
                
        except Exception as e:
            print(f"Automatic download failed: {e}")
            print()
            print("Please download model weights manually:")
            print("1. Download from: https://drive.google.com/drive/folders/YOUR_FOLDER_ID")
            print(f"2. Place files in: {model_dir}")
            print()
            print("Required structure:")
            print("  modernsurfer/models/")
            print("  ├── dataset.json")
            print("  ├── plans.json")
            print("  └── fold_all/")
            print("      └── checkpoint_final.pth")
            print()
            raise FileNotFoundError(
                f"Model files not found in {model_dir}. "
                "Please download them manually as described above."
            )
    
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Default model directory not found at {model_dir}. "
            "Please ensure the model files are included in the package."
        )
    
    return str(model_dir)