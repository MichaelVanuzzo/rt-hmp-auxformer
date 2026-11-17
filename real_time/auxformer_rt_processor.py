# processor for the auxformer model.

import numpy as np
from typing import Optional
from ....base_processor import BaseProcessor

import os
import yaml
import argparse
import torch
from ..model.model import AuxFormer
from hmp_utils import ForwardKinematics, SmplConstants, BodyModelType, RotConverter


class AuxformerProcessor(BaseProcessor):
    """Real-time processor wrapper for the AuxFormer human motion prediction model."""

    def __init__(
        self,
        config_file_path: str,
    ) -> None:
        """
        Initialize AuxFormer Processor.

        Args:
            config_file_path: Path to YAML configuration file
        """
        # Enable CUDA optimizations for better performance
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        # Load the config file
        with open(config_file_path, "r") as f:
            cfg = yaml.safe_load(f)
        self.cfg = argparse.Namespace(**cfg)

        if self.cfg.body_model_type != "smpl":
            raise NotImplementedError(f"AuxformerProcessor only supports body_model_type='smpl' (got '{self.cfg.body_model_type}')")

        self._apply_root_rotation = getattr(self.cfg, "apply_root_rotation", True)

        # Joint configuration (same as HRI for SMPL: joints 4-21)
        self.joint_used = np.arange(4, 22)
        self.n_joints_model = len(self.joint_used)  # 18
        self.n_joints_full = 24  # full SMPL skeleton

        # Initialize the model with architecture parameters from config
        self.model = AuxFormer(
            in_dim=2,  # unused internally (overridden by concat_vel/concat_acc)
            h_dim=self.cfg.nf,
            past_timestep=self.cfg.past_length,
            future_timestep=self.cfg.future_length,
            mask_ratio=self.cfg.mask_ratio,
            decoder_dim=self.cfg.decoder_dim,
            num_heads=8,
            encoder_depth=self.cfg.encoder_depth,
            decoder_depth=self.cfg.decoder_depth,
            decoder_dim_per_head=self.cfg.dim_per_head,
            same_head=self.cfg.same_head,
            range_mask_ratio=self.cfg.range_mask_ratio,
            mlp_head=self.cfg.mlp_head,
            mask_past=self.cfg.mask_past,
            mask_range=self.cfg.mask_range,
            multi_output=self.cfg.multi_output,
            decoder_masking=self.cfg.decoder_masking,
            pred_all=self.cfg.pred_all,
            mlp_dim=self.cfg.mlp_dim,
            dim_per_head=self.cfg.dim_per_head,
            noise_dev=self.cfg.noise_dev,
            part_noise=self.cfg.part_noise,
            denoise_mode=self.cfg.denoise_mode,
            part_noise_ratio=self.cfg.part_noise_ratio,
            add_joint_token=self.cfg.add_joint_token,
            n_agent=self.n_joints_model,
            concat_vel=self.cfg.concat_vel,
            only_recons_past=self.cfg.only_recons_past,
            add_residual=self.cfg.add_residual,
            denoise=self.cfg.denoise,
            regular_masking=self.cfg.regular_masking,
            multi_same_head=self.cfg.multi_same_head,
            range_noise_dev=self.cfg.range_noise_dev,
        )

        # Move model to GPU
        self.model.cuda()

        # Load the checkpoint
        ckpt_path = os.path.expanduser(self.cfg.ckpt)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, weights_only=False)
        self.model.load_state_dict(checkpoint["state_dict"])

        # Set the model to evaluation mode
        self.model.eval()

        # Apply torch.compile optimization
        self._apply_model_optimization()

        # Forward kinematics processor (axis-angle rotations → 3D joint positions)
        self.fk_processor = ForwardKinematics(SmplConstants.OFFSETS, SmplConstants.PARENTS)
        self.fk_processor.set_body_model_type(SmplConstants.BODY_MODEL_TYPE)

    def _apply_model_optimization(self):
        """Apply torch.compile optimization if GPU supports it."""
        try:
            if torch.cuda.get_device_capability()[0] >= 7:
                self.model.predict = torch.compile(self.model.predict, mode="reduce-overhead")
                print("✓ AuxFormer predict() compiled with torch.compile")
                print("  Expected speedup: 30-50%")
            else:
                print("Warning: GPU compute capability < 7.0, torch.compile disabled")
        except Exception as e:
            print(f"Warning: Could not compile AuxFormer model with torch.compile: {e}")

    def process(
        self,
        rots: np.ndarray,
        trans: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Run AuxFormer forward inference on an input pose sequence and return predicted 3D joint positions."""

        # Check number of input frames
        if rots.shape[0] != self.cfg.past_length:
            raise ValueError(f"The number of input frames ({rots.shape[0]}) does not match " f"the value in the config file ({self.cfg.past_length}).")

        # Forward kinematics: axis-angle rotations → 3D joint positions (meters)
        positions = self.fk_processor.compute_fk(rots, apply_root_rotation=False)
        # positions shape: (input_n, 24, 3) in meters

        # Save hands direction for post-reconstruction
        # (joints 22/23 are not predicted by the model, will be extrapolated from wrists)
        hands_direction = {}
        hands_direction["left"] = positions[-1, 22, :] - positions[-1, 20, :]  # left wrist → left hand
        hands_direction["right"] = positions[-1, 23, :] - positions[-1, 21, :]  # right wrist → right hand

        # Select model joints (4-21) and scale to model units
        model_input = positions[:, self.joint_used, :]  # (input_n, 18, 3) in meters
        model_input = model_input * 1000.0 / self.cfg.scale  # meters → model scale

        # Reshape for AuxFormer: (B=1, N_joints=18, input_n, 3)
        model_input = model_input.transpose(1, 0, 2)  # (18, input_n, 3)
        model_input = model_input[np.newaxis, ...]  # (1, 18, input_n, 3)

        # Append zero future frames (the model masks them internally)
        future_zeros = np.zeros((1, self.n_joints_model, self.cfg.future_length, 3))
        all_traj = np.concatenate([model_input, future_zeros], axis=2)
        # all_traj shape: (1, 18, input_n + output_n, 3)

        with torch.no_grad():
            all_traj_tensor = torch.from_numpy(all_traj).float().cuda()

            # Run model inference (uses predict method, not forward)
            pred = self.model.predict(all_traj_tensor)
            # pred shape: (1, 18, output_n, 3) in model scale

            pred = pred.cpu().numpy()

        # Remove batch dim, transpose back to (output_n, 18, 3)
        pred = pred[0].transpose(1, 0, 2)

        # Scale back to meters: model scale → meters
        pred = pred * self.cfg.scale / 1000.0

        # Reconstruct full 24-joint SMPL skeleton
        prediction = np.zeros((self.cfg.future_length, self.n_joints_full, 3))

        # Fill predicted joints (4-21) from model output
        prediction[:, self.joint_used, :] = pred

        # Fill root chain joints (0-3) with static SMPL offsets
        prediction[:, :4, :] = np.repeat(
            np.expand_dims(SmplConstants.OFFSETS[:4], axis=0),
            self.cfg.future_length,
            axis=0,
        )

        # Fill hand joints (22, 23) by extending from wrists along last-observed direction
        for hand, (hand_idx, wrist_idx) in [("left", (22, 20)), ("right", (23, 21))]:
            direction = hands_direction[hand]
            direction_norm = np.linalg.norm(direction)
            direction_norm = direction_norm if direction_norm != 0 else 1  # avoid division by zero
            direction = direction / direction_norm
            prediction[:, hand_idx, :] = prediction[:, wrist_idx, :] + direction * 0.1

        if self._apply_root_rotation:
            original_pelvis = prediction[:, 0, :]
            pelvis_rot_mat = RotConverter.aa2rotmat(rots[-1, 0, :])
            prediction = prediction @ pelvis_rot_mat.T
            new_pelvis = prediction[:, 0, :]
            translation_pelvis = new_pelvis - original_pelvis
            prediction -= translation_pelvis[:, np.newaxis, :]

        return prediction, None

    def get_model_frames(self) -> tuple[int, int]:
        return self.cfg.past_length, self.cfg.future_length

    def get_framerate(self) -> int:
        return self.cfg.framerate

    def get_body_model_type(self) -> BodyModelType:
        if self.cfg.body_model_type == "smpl":
            return BodyModelType.SMPL
        else:
            raise NotImplementedError(f"AuxformerProcessor only supports body_model_type='smpl' (got '{self.cfg.body_model_type}')")

    def forward_kinematic_in_process(self) -> bool:
        # FK is applied in process() to convert rotations to 3D positions
        return True

    def set_apply_root_rotation(self, apply_root_rotation: bool) -> None:
        self._apply_root_rotation = bool(apply_root_rotation)
