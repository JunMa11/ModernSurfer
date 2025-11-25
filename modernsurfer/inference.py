"""
Main inference functions for running ModernSurfer predictions
"""
import os
import glob
import numpy as np
import torch
import SimpleITK as sitk
import nibabel as nib
import nibabel.orientations as nio
from time import time
from collections import OrderedDict, defaultdict
from tqdm import tqdm
import pandas as pd

from .predictor import SimplePredictor
from .utils import (
    check_orientation, 
    reorient_image, 
    reorient_seg,
    set_sitk_metadata_from_affine
)
from modernsurfer.nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO


def run_inference(
    input_path: str,
    output_path: str,
    model_path: str,
    fold: str = 'all',
    checkpoint: str = 'checkpoint_final.pth',
    use_softmax: bool = False,
    device: str = 'cuda',
    save_timings: bool = True,
    verbose: bool = True
):
    """
    Run ModernSurfer inference on input images.
    
    Args:
        input_path: Path to input image or directory
        output_path: Path to save output segmentation(s)
        model_path: Path to trained model directory
        fold: Fold to use for inference (default: 'all')
        checkpoint: Checkpoint filename (default: 'checkpoint_final.pth')
        use_softmax: Whether to apply softmax (default: False)
        device: Device to use ('cuda' or 'cpu')
        save_timings: Whether to save timing information
        verbose: Whether to print progress
        
    Returns:
        List of output file paths
    """
    # Initialize predictor
    predictor = SimplePredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=False,
        perform_everything_on_device=True,
        device=torch.device(device),
        verbose=verbose,
        verbose_preprocessing=False,
        allow_tqdm=False
    )
    
    predictor.initialize_from_trained_model_folder(
        model_path,
        use_folds=fold,
        checkpoint_name=checkpoint,
    )
    
    # Handle input path
    if os.path.isfile(input_path):
        # Single file
        all_files = [input_path]
        output_folder = os.path.dirname(output_path)
    else:
        # Directory
        all_files = sorted(glob.glob(os.path.join(input_path, '*.nii.gz'), recursive=True))
        output_folder = output_path
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Filter files that need prediction
    files = []
    for file in all_files:
        case_name = os.path.basename(file)
        
        if os.path.isfile(input_path):
            output_file = output_path
        else:
            output_file = os.path.join(output_folder, case_name)
        
        needs_prediction = True
        if os.path.exists(output_file):
            try:
                _ = sitk.ReadImage(output_file)
                needs_prediction = False
            except Exception as e:
                if verbose:
                    print(f"⚠️ {case_name} is corrupted or unreadable: {e}", flush=True)
        
        if needs_prediction:
            files.append((file, case_name, output_file))
    
    if verbose:
        print(f"🔎 Found {len(files)} images that need predictions.", flush=True)
    
    prediction_results = []
    output_files = []
    
    # Process each file
    iterator = tqdm(files) if verbose else files
    for file, case_name, output_file in iterator:
        # Load image
        nii = nib.load(file)
        image_affine = nii.affine
        image_ornt = nio.aff2axcodes(nii.affine)
        desired_ornt = ('L', 'I', 'A')
        
        # Check if reorientation is needed
        to_reorient = check_orientation(image_ornt, desired_ornt)
        
        if to_reorient:
            if verbose:
                print(f"Reorienting image {case_name} from {image_ornt} to {desired_ornt}", flush=True)
            # Reorient the image
            reoriented_data, new_affine = reorient_image(nii, image_ornt, desired_ornt)
            data_for_sitk = np.transpose(reoriented_data, (2, 1, 0))  # shape [Z, Y, X]
            
            # Convert to SimpleITK image
            sitk_img = sitk.GetImageFromArray(data_for_sitk)
            sitk_img = set_sitk_metadata_from_affine(sitk_img, new_affine)
            
            props = {
                'sitk_stuff': {
                    'spacing': sitk_img.GetSpacing(),
                    'origin': sitk_img.GetOrigin(),
                    'direction': sitk_img.GetDirection()
                },
                'spacing': sitk_img.GetSpacing()
            }
            
            # Convert to numpy array
            image = sitk.GetArrayFromImage(sitk_img)
            image = np.expand_dims(image, axis=0)  # shape [1, Z, Y, X]
        else:
            if verbose:
                print(f"Loading image without reorientation: {file}")
            image, props = SimpleITKIO().read_images([file])
        
        # Run inference
        t0 = time()
        seg, cropping_time, normalize_time, preprocess_resample_time, \
            network_inference_time, logit_to_seg_time, postprocess_resample_time = \
            predictor.inference(image, props, use_softmax)
        elapsed_time = time() - t0
        
        if verbose:
            print(f'Total time: {elapsed_time:.4f}s')
        
        # Handle reorientation of segmentation
        if to_reorient:
            # Transpose the segmentation for nibabel
            seg = np.transpose(seg, (2, 1, 0))  # shape [Z, Y, X] to [X, Y, Z]
            # Reorient back to original orientation
            reoriented_seg_data, seg_affine = reorient_seg(seg, image_affine, image_ornt, desired_ornt)
            
            # Convert to SimpleITK image
            seg_data_for_sitk = np.transpose(reoriented_seg_data, (2, 1, 0))
            sitk_seg = sitk.GetImageFromArray(seg_data_for_sitk)
            sitk_seg = set_sitk_metadata_from_affine(sitk_seg, seg_affine)
        else:
            sitk_seg = sitk.GetImageFromArray(seg)
            sitk_seg.SetSpacing(props['sitk_stuff']['spacing'])
            sitk_seg.SetOrigin(props['sitk_stuff']['origin'])
            sitk_seg.SetDirection(props['sitk_stuff']['direction'])
        
        # Save segmentation
        if verbose:
            print(f"Running on {file} → Saving as {case_name}")
        sitk.WriteImage(sitk_seg, output_file)
        output_files.append(output_file)
        
        # Log timing information
        if save_timings:
            result = OrderedDict()
            result["Filename"] = case_name
            result["Cropping Time (s)"] = cropping_time
            result["Normalize Time (s)"] = normalize_time
            result["Preprocess Resampling time (s)"] = preprocess_resample_time
            result["Network inference (s)"] = network_inference_time
            result["Logit to segmentation time (s)"] = logit_to_seg_time
            result["Postprocessing Resampling time (s)"] = postprocess_resample_time
            result["Total time (s)"] = elapsed_time
            prediction_results.append(result)
    
    # Save timing results to Excel
    if save_timings and prediction_results:
        results_df = pd.DataFrame(prediction_results)
        excel_path = os.path.join(output_folder, "inference_times.xlsx")
        
        # Append if file exists
        if os.path.exists(excel_path):
            try:
                existing_df = pd.read_excel(excel_path, engine="openpyxl")
                combined_df = pd.concat([existing_df, results_df], ignore_index=True)
            except Exception as e:
                if verbose:
                    print(f"⚠️ Failed to read existing Excel file, creating new one: {e}")
                combined_df = results_df
        else:
            combined_df = results_df
        
        combined_df.to_excel(excel_path, index=False, engine="openpyxl")
        
        if verbose:
            print(f"✅ Prediction times saved to {excel_path}")
    
    return output_files
