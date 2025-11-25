"""
SimplePredictor class for efficient nnU-Net inference
"""
import os
import torch
import numpy as np
from modernsurfer import nnunetv2 as local_nnunetv2
from time import time
from typing import Union, Tuple
import gc
from batchgenerators.utilities.file_and_folder_operations import load_json, join
from modernsurfer.nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager
from modernsurfer.nnunetv2.utilities.label_handling.label_handling import LabelManager, determine_num_input_channels
from modernsurfer.nnunetv2.utilities.find_class_by_name import recursive_find_python_class
from modernsurfer.nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from modernsurfer.nnunetv2.utilities.helpers import empty_cache, dummy_context
from modernsurfer.nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO
from modernsurfer.nnunetv2.inference.sliding_window_prediction import compute_gaussian
from acvl_utils.cropping_and_padding.bounding_boxes import get_bbox_from_mask, bounding_box_to_slice
from acvl_utils.cropping_and_padding.padding import pad_nd_image
from tqdm import tqdm

from .postprocessing import convert_predicted_logits_to_segmentation_with_correct_shape


class SimplePredictor(nnUNetPredictor):
    """
    Simple predictor for nnUNet with optimized inference pipeline
    """
    
    def initialize_from_trained_model_folder(
        self, 
        model_training_output_dir: str,
        use_folds: Union[Tuple[Union[int, str]], None],
        checkpoint_name: str
    ):
        """
        Initialize predictor from trained model folder.
        
        Args:
            model_training_output_dir: Path to model training output directory
            use_folds: Folds to use (None for auto-detect)
            checkpoint_name: Name of checkpoint file
        """
        if use_folds is None:
            use_folds = nnUNetPredictor.auto_detect_available_folds(
                model_training_output_dir, checkpoint_name
            )

        dataset_json = load_json(join(model_training_output_dir, 'dataset.json'))
        plans = load_json(join(model_training_output_dir, 'plans.json'))
        plans_manager = PlansManager(plans)

        if isinstance(use_folds, str):
            use_folds = [use_folds]

        parameters = []
        for i, f in enumerate(use_folds):
            f = int(f) if f != 'all' else f
            checkpoint = torch.load(
                join(model_training_output_dir, f'fold_{f}', checkpoint_name),
                map_location=torch.device('cpu'), 
                weights_only=False
            )
            if i == 0:
                trainer_name = checkpoint['trainer_name']
                configuration_name = checkpoint['init_args']['configuration']
                inference_allowed_mirroring_axes = checkpoint['inference_allowed_mirroring_axes'] if \
                    'inference_allowed_mirroring_axes' in checkpoint.keys() else None

            parameters.append(checkpoint['network_weights'])

        configuration_manager = plans_manager.get_configuration(configuration_name)
        # print(f'Using configuration: {configuration_name}')

        # Infer network architecture
        num_input_channels = determine_num_input_channels(
            plans_manager, configuration_manager, dataset_json
        )

        trainer_class = recursive_find_python_class(
            join(local_nnunetv2.__path__[0], "training", "nnUNetTrainer"),
            trainer_name,
            'modernsurfer.nnunetv2.training.nnUNetTrainer'
        )
        
        # print(f'Building network architecture: {configuration_manager.network_arch_class_name}')
        network = trainer_class.build_network_architecture(
            architecture_class_name=configuration_manager.network_arch_class_name,
            arch_init_kwargs=configuration_manager.network_arch_init_kwargs,
            arch_init_kwargs_req_import=configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels=num_input_channels,
            num_output_channels=plans_manager.get_label_manager(dataset_json).num_segmentation_heads,
            enable_deep_supervision=False
        )

        self.plans_manager = plans_manager
        self.configuration_manager = configuration_manager
        self.list_of_parameters = parameters
        self.network = network

        # initialize network with first set of parameters, also see https://github.com/MIC-DKFZ/nnUNet/issues/2520
        network.load_state_dict(parameters[0])
        for params in self.list_of_parameters:
            self.network.load_state_dict(params)
        
        for module in self.network.modules():
            if hasattr(module, 'switch_to_deploy'):
                module.switch_to_deploy()

        self.dataset_json = dataset_json
        self.trainer_name = trainer_name
        self.allowed_mirroring_axes = inference_allowed_mirroring_axes
        self.label_manager = plans_manager.get_label_manager(dataset_json)
        
        if ('nnUNet_compile' in os.environ.keys()) and \
           (os.environ['nnUNet_compile'].lower() in ('true', '1', 't')):
            self.network = torch.compile(self.network)

    def preprocess(self, image, props):
        preprocessor = self.configuration_manager.preprocessor_class(verbose=False)
        image = torch.from_numpy(image).to(dtype=torch.float32, memory_format=torch.contiguous_format).to(self.device)
        data, cropping_time, normalize_time, preprocess_resample_time = preprocessor.run_case_npy(
            image,
            None,
            props,
            self.plans_manager,
            self.configuration_manager,
            self.dataset_json
        )
        return data, cropping_time, normalize_time, preprocess_resample_time

    def _internal_predict_sliding_window_return_logits(self,
                                                    data: torch.Tensor,
                                                    slicers,
                                                    do_on_device: bool = True,
                                                    ):
        predicted_logits = n_predictions = prediction = gaussian = workon = None
        results_device = self.device if do_on_device else torch.device('cpu')

        try:
            empty_cache(self.device)

            # move data to device
            if self.verbose:
                print(f'Move image to device: {results_device}')
            data = data.to(results_device)

            # preallocate arrays
            if self.verbose:
                print(f'Preallocating results arrays on device: {results_device}')
            predicted_logits = torch.zeros((self.label_manager.num_segmentation_heads, *data.shape[1:]),
                                        dtype=torch.half,
                                        device=results_device)
            n_predictions = torch.zeros(data.shape[1:], dtype=torch.half, device=results_device)

            if self.use_gaussian:
                # print('computing gaussian')
                gaussian = compute_gaussian(tuple(self.configuration_manager.patch_size), sigma_scale=1. / 8,
                                            value_scaling_factor=10,
                                            device=results_device)
            else:
                gaussian = 1

            if not self.allow_tqdm and self.verbose:
                print(f'Running prediction: {len(slicers)} steps')
            for sl in tqdm(slicers, disable=not self.allow_tqdm):
                workon = data[sl][None]
                workon = workon.to(self.device)
                prediction = self._internal_maybe_mirror_and_predict(workon)[0].to(results_device)
                if self.use_gaussian:
                    prediction *= gaussian
                predicted_logits[sl] += prediction
                n_predictions[sl[1:]] += gaussian

            predicted_logits /= n_predictions
            # check for infs
            if torch.any(torch.isinf(predicted_logits)):
                raise RuntimeError('Encountered inf in predicted array. Aborting... If this problem persists, '
                                'reduce value_scaling_factor in compute_gaussian or increase the dtype of '
                                'predicted_logits to fp32')
        except Exception as e:
            del predicted_logits, n_predictions, prediction, gaussian, workon
            empty_cache(self.device)
            empty_cache(results_device)
            raise e
        return predicted_logits

    def inference(self, image, properties_dict, use_softmax):
        image, cropping_time, normalize_time, preprocess_resample_time = self.preprocess(image, properties_dict)
        
        with torch.no_grad():
            assert isinstance(image, torch.Tensor)
            self.network = self.network.to(self.device)
            self.network.eval()
            empty_cache(self.device)

            with torch.autocast(self.device.type, enabled=True) if self.device.type == 'cuda' else dummy_context():

                data, slicer_revert_padding = pad_nd_image(image, self.configuration_manager.patch_size,
                                                        'constant', {'value': 0}, True,
                                                        None)

                slicers = self._internal_get_sliding_window_slicers(data.shape[1:])
                network_inference_t0 = time()
                predicted_logits = self._internal_predict_sliding_window_return_logits(data, slicers,
                                            self.perform_everything_on_device)
                network_inference_time = time() - network_inference_t0
                # print(f'predicted_logits shape: {predicted_logits.shape}')
                empty_cache(self.device)
                predicted_logits = predicted_logits[(slice(None), *slicer_revert_padding[1:])]

                segmentation, logit_to_seg_time, postprocess_resample_time = convert_predicted_logits_to_segmentation_with_correct_shape(
                    predicted_logits,        
                    self.plans_manager,
                    self.configuration_manager,
                    self.label_manager,
                    properties_dict,
                    use_softmax,
                    return_probabilities=False,
                )
                # print(f'segmentation shape: {segmentation.shape}')
                # print(f'Logit to seg time:: {logit_to_seg_time:.4f}')
                # print(f'Postprocessing resampling time: {postprocess_resample_time:.6f}')

        return segmentation, cropping_time, normalize_time, preprocess_resample_time, network_inference_time, logit_to_seg_time, postprocess_resample_time
