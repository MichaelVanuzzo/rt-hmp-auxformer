# rt-hmp-auxformer

Minimal runtime subset and `BaseProcessor` wrapper of **AuxFormer** for the [**RT-HMP**](https://github.com/MichaelVanuzzo/rt-hmp) framework (`rt_hmp_utils`).

> **Note:** Training, dataset loaders, offline evaluation scripts, and pretrained checkpoints from the upstream repository have been omitted here to keep this submodule lightweight for real-time inference. For the full upstream codebase, see [MediaBrain-SJTU/AuxFormer](https://github.com/MediaBrain-SJTU/AuxFormer).

## Overview

- **Wrapper class:** `real_time/auxformer_rt_processor.py` (`AuxformerProcessor`)
- **Backbone:** `model/model.py` (`AuxFormer`)
- **Representation:** 3D joint positions (`forward_kinematic_in_process() -> True` for SMPL), using `torch.compile` (`mode="reduce-overhead"` on `predict()`) and configurable pelvis root rotation (`set_apply_root_rotation`)
- **Default real-time setup (paper):** 50 input frames (2 s) → 25 predicted frames (1 s) at 25 fps

## Configuration & Pre-trained Weights

A configuration template for AMASS (SMPL, 25 fps) is provided in `real_time/config_amass_25.yaml`. Update `ckpt` to point to your `.pth.tar` checkpoint.

Pre-trained AMASS weights are **not** distributed via Git. Instructions to request access to the pre-trained weights used in the paper are provided in the main [**RT-HMP repository**](https://github.com/MichaelVanuzzo/rt-hmp).

## Credits & Original Paper

This repository contains model code from [MediaBrain-SJTU/AuxFormer](https://github.com/MediaBrain-SJTU/AuxFormer). Original acknowledgements include [LearnTrajDep](https://github.com/wei-mao-2019/LearnTrajDep) and [SPGSN](https://github.com/MediaBrain-SJTU/SPGSN).

If you use AuxFormer, please cite the original ICCV 2023 paper:

```bibtex
@inproceedings{xu2023auxiliary,
  title     = {Auxiliary Tasks Benefit 3D Skeleton-based Human Motion Prediction},
  author    = {Xu, Chenxin and Tan, Robby T and Tan, Yuhong and Chen, Siheng and Wang, Xinchao and Wang, Yanfeng},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {9475--9486},
  year      = {2023}
}
```

## Citation (RT-HMP)

If you use this real-time integration or the RT-HMP framework, please also cite:

```bibtex
@article{vanuzzo2026rthmp,
  title   = {RT-HMP: A Modular and Extensible Framework for Real-Time Human Motion Prediction},
  author  = {Vanuzzo, Michael and Amadio, Fabio and Guidolin, Mattia and Ivaldi, Serena and Reggiani, Monica},
  journal = {IEEE Robotics and Automation Letters},
  volume  = {11},
  number  = {11},
  pages   = {13207--13214},
  month   = {nov},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3737043}
}
```

## License & Attribution

The upstream repository [MediaBrain-SJTU/AuxFormer](https://github.com/MediaBrain-SJTU/AuxFormer) does not specify an explicit open-source license file; `model/model.py` remains subject to the original authors' academic research terms. The real-time wrapper and configuration template under `real_time/` developed for RT-HMP are released by Michael Vanuzzo under the MIT License — see [real_time/LICENSE](real_time/LICENSE).
