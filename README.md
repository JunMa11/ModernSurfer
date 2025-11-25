# ModernSurfer

Fast and accurate brain MRI segmentation based on nnU-Net with optimized inference pipeline.

## Overview

ModernSurfer is a streamlined, production-ready implementation of [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) for brain MRI segmentation. This package provides:

- **Simplified inference pipeline** with only necessary modules
- **Optimized performance** for faster predictions
- **Clean API** for easy integration
- **Bundled model weights** for immediate use
- **Command-line interface** for quick segmentation

## Installation

### Requirements

- Python 3.10 or 3.11
- CUDA 12.x (for GPU acceleration)
- 8GB+ GPU memory recommended

### Quick Install
```bash
pip install modernsurfer
```

### Install from Source
```bash
# Clone the repository
git clone https://github.com/JunMa11/ModernSurfer.git
cd ModernSurfer

# Create conda environment
conda create -n modernsurfer python=3.10
conda activate modernsurfer

# Install in editable mode
pip install -e .
```

### Development Install
```bash
pip install -e ".[dev]"
```

## Quick Start

### Command Line Usage
```bash
# Single file
modernsurfer -i input.nii.gz -o output_folder/

# Batch processing (directory of images)
modernsurfer -i input_folder/ -o output_folder/
```

## Model Information

ModernSurfer uses pre-trained nnU-Net models optimized for brain MRI segmentation:

- **Architecture**: 3D U-Net with residual connections
- **Training Data**: Multi-site brain MRI datasets
- **Output**: Whole-brain anatomical segmentation
- **Resolution**: Automatic adaptation to input spacing

## Advanced Usage

### Custom Model Weights
```bash
modernsurfer -i input.nii.gz -o output/ --model_path /path/to/custom/model/
```

### Specify Fold and Checkpoint
```bash
modernsurfer -i input.nii.gz -o output/ --fold all --checkpoint checkpoint_final.pth
```

### Directory Structure for Custom Models
```
model_weights/
├── dataset.json
├── plans.json
└── fold_all/
    └── checkpoint_final.pth
```

## Performance

ModernSurfer provides fast inference times:

- **Single brain MRI**: ~2 seconds on NVIDIA RTX 2080 Ti
- **Batch processing**: Automatic optimization for throughput
- **Memory efficient**: Sliding window inference for large volumes

## Citation

If you use ModernSurfer in your research, please cite original nnUNet paper and this extension

## Recent Changes

### Version 0.1.1 (Latest)

- **Critical Bug Fix**: Fixed network weight loading issue in inference pipeline
- **Improved Documentation**: Added comprehensive docstrings and type hints
- **Code Cleanup**: Removed debug code and standardized API
- See [BUGFIX.md](BUGFIX.md) for technical details

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Support

- **Issues**: [GitHub Issues](https://github.com/JunMa11/ModernSurfer/issues)
- **Documentation**: [GitHub README](https://github.com/JunMa11/ModernSurfer#readme)
- **Email**: aaron.choi@alumni.utoronto.ca

## Acknowledgments

- Based on [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) by Fabian Isensee et al.
- Thanks to all contributors and users of ModernSurfer

---

**Note**: This is an independent implementation optimized for inference. For training new models, please refer to the [original nnU-Net repository](https://github.com/MIC-DKFZ/nnUNet).