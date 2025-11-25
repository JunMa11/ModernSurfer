"""
Command-line interface for ModernSurfer
"""
import argparse
import sys
from .inference import run_inference
from .model_loader import get_default_model_path, get_default_checkpoint_name, get_default_fold


def main():
    """
    Main entry point for ModernSurfer CLI
    """
    parser = argparse.ArgumentParser(
        description='ModernSurfer: Fast brain MRI segmentation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Using default bundled model
  modernsurfer -i input.nii.gz -o output.nii.gz
  
  # Batch inference
  modernsurfer -i /path/to/inputs -o /path/to/outputs
  
  # Using custom model
  modernsurfer -i input.nii.gz -o output.nii.gz --model_path /path/to/custom/model
        """
    )
    
    parser.add_argument(
        '-i', '--input',
        type=str,
        required=True,
        help='Input NIfTI file or directory containing .nii.gz files'
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help='Output segmentation file or directory'
    )
    
    parser.add_argument(
        '--model_path',
        type=str,
        default=None,  # None means use bundled model
        help='Path to trained model directory (default: use bundled model)'
    )
    
    parser.add_argument(
        '--fold',
        type=str,
        default=None,  # None means use default
        help='Fold number to use for inference (default: all)'
    )
    
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,  # None means use default
        help='Checkpoint filename (default: checkpoint_final.pth)'
    )
    
    parser.add_argument(
        '--use_softmax',
        action='store_true',
        help='Apply softmax to output probabilities'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda',
        choices=['cuda', 'cpu'],
        help='Device to run inference on (default: cuda)'
    )
    
    parser.add_argument(
        '--no_timings',
        action='store_true',
        help='Do not save timing information to Excel file'
    )
    
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress progress output'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='%(prog)s 0.1.0'
    )
    
    args = parser.parse_args()
    
    # Use defaults if not specified
    model_path = args.model_path if args.model_path else get_default_model_path()
    fold = args.fold if args.fold else get_default_fold()
    checkpoint = args.checkpoint if args.checkpoint else get_default_checkpoint_name()
    
    if not args.quiet and args.model_path is None:
        print(f"ℹ️  Using default model")
    
    try:
        output_files = run_inference(
            input_path=args.input,
            output_path=args.output,
            model_path=model_path,
            fold=fold,
            checkpoint=checkpoint,
            use_softmax=args.use_softmax,
            device=args.device,
            save_timings=not args.no_timings,
            verbose=not args.quiet
        )
        
        if not args.quiet:
            print(f"\n✅ Successfully processed {len(output_files)} file(s)")
        
        return 0
        
    except Exception as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        if not args.quiet:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())