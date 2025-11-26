"""
Automatic model weight downloader for ModernSurfer
"""
import os
import sys
from pathlib import Path
import urllib.request
from tqdm import tqdm


# Google Drive file ID (extract from your share link)
# Example: https://drive.google.com/file/d/FILE_ID/view?usp=sharing
MODEL_FILES = {
    'checkpoint_final.pth': {
        'file_id': '1L8pJPTR5SMl1VsW8R5uCX0ODI69dJFDo',  # Extract from Google Drive link
        'size_mb': 788,
    },
    'dataset.json': {
        'file_id': '1KnnopPDu1t6aa--rt-Y-WYHfZ15W99Cw',
        'size_mb': 0.001,
    },
    'plans.json': {
        'file_id': '1zPveA5mDdfevsr47Zq7F7RHAqpya_L0M',
        'size_mb': 0.001,
    }
}


def get_google_drive_download_url(file_id):
    """Generate direct download URL for Google Drive file"""
    return f"https://drive.google.com/uc?export=download&id={file_id}"


def download_file(url, destination, description="Downloading"):
    """
    Download file with progress bar
    
    Args:
        url: URL to download from
        destination: Path to save file
        description: Description for progress bar
    """
    try:
        # Create parent directory if it doesn't exist
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        
        # Download with progress bar
        class DownloadProgressBar(tqdm):
            def update_to(self, b=1, bsize=1, tsize=None):
                if tsize is not None:
                    self.total = tsize
                self.update(b * bsize - self.n)
        
        with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=description) as t:
            urllib.request.urlretrieve(url, destination, reporthook=t.update_to)
        
        return True
    except Exception as e:
        print(f"Error downloading {destination}: {e}")
        return False


def download_from_google_drive(file_id, destination):
    """
    Download file from Google Drive using gdown library
    
    Args:
        file_id: Google Drive file ID
        destination: Path to save file
    """
    try:
        import gdown
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, destination, quiet=False)
        return True
    except ImportError:
        print("Installing gdown for Google Drive downloads...")
        os.system(f"{sys.executable} -m pip install gdown")
        import gdown
        url = f"https://drive.google.com/uc?id={file_id}"
        gdown.download(url, destination, quiet=False)
        return True
    except Exception as e:
        print(f"Error downloading from Google Drive: {e}")
        return False


def check_model_exists(model_dir):
    """Check if all required model files exist"""
    required_files = [
        'dataset.json',
        'plans.json',
        'fold_all/checkpoint_final.pth'
    ]
    
    for file in required_files:
        if not os.path.exists(os.path.join(model_dir, file)):
            return False
    return True


def get_model_path():
    """Get the default model directory path"""
    package_dir = Path(__file__).parent
    model_dir = package_dir / "models"
    return model_dir


def download_models(force=False):
    """
    Download all required model files if they don't exist
    
    Args:
        force: If True, download even if files exist
    """
    model_dir = get_model_path()
    
    # Check if models already exist
    if not force and check_model_exists(model_dir):
        print("Model files already exist. Use force=True to re-download.")
        return True
    
    print("=" * 60)
    print("ModernSurfer Model Download")
    print("=" * 60)
    print(f"Downloading models to: {model_dir}")
    print()
    
    # Create directories
    os.makedirs(model_dir / "fold_all", exist_ok=True)
    
    # Download each file
    success = True
    for filename, info in MODEL_FILES.items():
        if filename == 'checkpoint_final.pth':
            dest = model_dir / "fold_all" / filename
        else:
            dest = model_dir / filename
        
        # Skip if file exists and not forcing
        if dest.exists() and not force:
            print(f"✓ {filename} already exists")
            continue
        
        print(f"Downloading {filename} ({info['size_mb']} MB)...")
        
        # Try downloading from Google Drive
        if download_from_google_drive(info['file_id'], str(dest)):
            print(f"✓ {filename} downloaded successfully")
        else:
            print(f"✗ Failed to download {filename}")
            success = False
    
    print()
    if success:
        print("✓ All model files downloaded successfully!")
    else:
        print("✗ Some files failed to download. Please download manually from:")
        print("   https://drive.google.com/drive/folders/YOUR_FOLDER_ID")
    
    return success


if __name__ == "__main__":
    download_models(force=False)