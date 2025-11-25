"""
Utility functions for image orientation and metadata handling
"""
import numpy as np
import nibabel.orientations as nio
import SimpleITK as sitk


def check_orientation(nii_ornt, desired_ornt):
    """
    Check if reorientation is needed
    
    Args:
        nii_ornt: Current orientation codes
        desired_ornt: Desired orientation codes
        
    Returns:
        bool: True if reorientation is needed
    """
    return nii_ornt != desired_ornt


def reorient_image(image, current_ornt, desired_ornt):
    """
    Reorient the image to the desired orientation.
    
    Args:
        image: nibabel image object
        current_ornt: Current orientation codes
        desired_ornt: Desired orientation codes
        
    Returns:
        tuple: (reoriented_data, new_affine)
    """ 
    data = image.get_fdata()
    affine = image.affine
    print(f"Reorienting from {current_ornt} to {desired_ornt}")
    ornt_trans = nio.ornt_transform(nio.axcodes2ornt(current_ornt), nio.axcodes2ornt(desired_ornt))
    
    # Reorient image and affine
    reoriented_data = nio.apply_orientation(data, ornt_trans)
    reoriented_affine = nio.inv_ornt_aff(ornt_trans, image.shape)
    new_affine = affine @ reoriented_affine
    
    return reoriented_data, new_affine


def reorient_seg(seg_data, orig_affine, image_ornt, infer_ornt):
    """
    Reorient the segmentation back to original orientation.
    
    Args:
        seg_data: Segmentation data array
        orig_affine: Original affine matrix
        image_ornt: Original image orientation
        infer_ornt: Inference orientation
        
    Returns:
        tuple: (reoriented_seg, seg_affine)
    """
    print(f"Reorienting back to {image_ornt}")
    inverse_ornt = nio.ornt_transform(nio.axcodes2ornt(infer_ornt), nio.axcodes2ornt(image_ornt))
    reoriented_seg = nio.apply_orientation(seg_data, inverse_ornt)
    reoriented_seg_affine = nio.inv_ornt_aff(inverse_ornt, seg_data.shape)
    seg_affine = orig_affine @ reoriented_seg_affine
    
    return reoriented_seg, seg_affine


def set_sitk_metadata_from_affine(sitk_img, affine):
    """
    Set SimpleITK image metadata from affine matrix.
    
    Args:
        sitk_img: SimpleITK image
        affine: 4x4 affine transformation matrix
        
    Returns:
        SimpleITK image with updated metadata
    """
    spacing = tuple(np.linalg.norm(affine[:3, i]) for i in range(3))
    origin = tuple(float(affine[i, 3]) for i in range(3))
    direction = tuple(float(x) for x in affine[:3, :3].flatten(order='F'))

    sitk_img.SetSpacing(spacing)
    sitk_img.SetOrigin(origin)
    sitk_img.SetDirection(direction)
    
    return sitk_img


def get_spacing_from_affine(affine):
    """
    Get spacing from affine matrix.
    
    Args:
        affine: 4x4 affine transformation matrix
        
    Returns:
        tuple: Spacing values for each dimension
    """
    spacing = tuple(np.linalg.norm(affine[:3, i]) for i in range(3))
    return spacing
