"""
Default model loading utilities
"""
import os
from pathlib import Path

def get_default_model_path():
    """
    Get the path to the bundled default model.
    
    Returns:
        str: Path to the default model directory
    """
    # Get the package directory
    package_dir = Path(__file__).parent
    model_dir = package_dir / "models"
    
    # print(f"Package directory: {package_dir}")
    # print(f"Model directory: {model_dir}")
    # print(f"Model directory exists: {model_dir.exists()}")
    
    # if model_dir.exists():
    #     print(f"Contents of model directory:")
    #     for item in model_dir.iterdir():
    #         print(f"  - {item.name}")
    #         if item.is_dir():
    #             print(f"    Contents:")
    #             for subitem in item.iterdir():
    #                 print(f"      - {subitem.name}")
    
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Default model directory not found at {model_dir}. "
            "Please ensure the model files are included in the package."
        )
    
    return str(model_dir)

def get_default_checkpoint_name():
    """
    Get the default checkpoint filename.
    
    Returns:
        str: Default checkpoint filename
    """
    return "checkpoint_final.pth"

def get_default_fold():
    """
    Get the default fold name.
    
    Returns:
        str: Default fold name
    """
    return "all"