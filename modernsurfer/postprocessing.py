"""
Postprocessing functions for segmentation predictions
"""
import torch
import numpy as np
import gc
from time import time
from typing import Union
from modernsurfer.nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager
from modernsurfer.nnunetv2.utilities.label_handling.label_handling import LabelManager
from modernsurfer.nnunetv2.preprocessing.resampling.default_resampling import fast_resample_logit_to_shape
from modernsurfer.nnunetv2.utilities.helpers import empty_cache
from acvl_utils.cropping_and_padding.bounding_boxes import bounding_box_to_slice


def convert_predicted_logits_to_segmentation_with_correct_shape(
    predicted_logits: Union[torch.Tensor, np.ndarray],
    plans_manager: PlansManager,
    configuration_manager: ConfigurationManager,
    label_manager: LabelManager,
    properties_dict: dict,
    use_softmax: bool,
    return_probabilities: bool = False,
):
    """
    Convert predicted logits to segmentation with correct shape and orientation.
    
    Args:
        predicted_logits: Model output logits
        plans_manager: nnU-Net plans manager
        configuration_manager: nnU-Net configuration manager
        label_manager: Label handler
        properties_dict: Image properties dictionary
        use_softmax: Whether to apply softmax
        return_probabilities: Whether to return probabilities
        
    Returns:
        tuple: (segmentation, logit_to_seg_time, postprocess_resample_time)
    """
    # Resample to original shape
    spacing_transposed = [properties_dict['spacing'][i] for i in plans_manager.transpose_forward]
    current_spacing = configuration_manager.spacing if \
        len(configuration_manager.spacing) == \
        len(properties_dict['shape_after_cropping_and_before_resampling']) else \
        [spacing_transposed[0], *configuration_manager.spacing]

    # Handle resampling based on image size
    if properties_dict['shape_after_cropping_and_before_resampling'][0] < 600:
        t0 = time()
        predicted_logits = fast_resample_logit_to_shape(
            predicted_logits,
            properties_dict['shape_after_cropping_and_before_resampling'],
            current_spacing,
            [properties_dict['spacing'][i] for i in plans_manager.transpose_forward]
        )
        postprocess_resample_time = time() - t0

        gc.collect()
        empty_cache(predicted_logits.device)
        
        t0_logit_to_seg = time()
        if use_softmax:
            predicted_probabilities = label_manager.apply_inference_nonlin(predicted_logits)
            del predicted_logits
            segmentation = label_manager.convert_probabilities_to_segmentation(predicted_probabilities)
        else:
            # Get the class with the maximum logit at each pixel
            max_logit, max_class = torch.max(predicted_logits, dim=0)
            # Apply threshold: Only assign the class if its logit exceeds the threshold
            segmentation = torch.where(
                max_logit >= 0.5, 
                max_class, 
                torch.tensor(0, device=predicted_logits.device)
            )
        logit_to_seg_time = time() - t0_logit_to_seg
    else:
        t0 = time()
        segmentation = fast_resample_logit_to_shape(
            predicted_logits,
            properties_dict['shape_after_cropping_and_before_resampling'],
            current_spacing,
            [properties_dict['spacing'][i] for i in plans_manager.transpose_forward]
        )
        postprocess_resample_time = time() - t0
        logit_to_seg_time = 0

    # Revert cropping
    dtype = torch.uint8 if len(label_manager.foreground_labels) < 255 else torch.uint16
    segmentation_reverted_cropping = torch.zeros(properties_dict['shape_before_cropping'], dtype=dtype)
    slicer = bounding_box_to_slice(properties_dict['bbox_used_for_cropping'])
    segmentation_reverted_cropping[slicer] = segmentation

    del segmentation

    # Revert transpose
    segmentation_reverted_cropping = segmentation_reverted_cropping.permute(plans_manager.transpose_backward)

    return segmentation_reverted_cropping.cpu(), logit_to_seg_time, postprocess_resample_time
