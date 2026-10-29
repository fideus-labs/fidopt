# KonfAI's missing pieces

Each is a KonfAI or Edge PR for Valentin to decide. Until then the port keeps a custom stage (no Edge) or leaves the
step out, says so, and measures the cost with recipe (c).

| piece | for | cost today |
|---|---|---|
| crop to another group's box, margin in mm | TotalSegmentator sub-tasks | dominant gap (cyst Dice 0.79-0.92; all of lung_vessels' gap) |
| `spread` window placement (nnU-Net) | nnU-Net ports | airway wall Dice 0.968; nnsyn 8e-3 |
| grid rules: scipy zoom, nnU-Net (B-spline 3), MONAI | TotalSegmentator, nnU-Net, MONAI, SynthSR | no Edge; linear for B-spline: 0.02 Dice (liver), 1.5e-2 (nnsyn) |
| nearest rounding half to even | MONAI bundles | 0.54 % |
| antialiasing (torchvision, skimage) | LWNet, FCBFormer | 0.3-1.1 %, one Dice 0.79 |
| centre crop then resize; per-slice body crop | TXV, lungmask | custom / Python stage |
| connected components, label fusion, instance postprocessing | lungmask, SynthSeg, StarDist, InstanSeg, Cellpose | Python stage, no Edge |
| conform to 1 mm 256³ + histogram scaling (FreeSurfer) | FastSurfer | custom stage, no Edge |
| a value read from the case passed to the network | FastSurfer (sub-mm scans) | fixed at 1 mm, unmeasured on 0.6 mm data |
| `Mask` in `final_transforms` | nnsyn | blocks Edge |
| `Canonical` to nearest axes without resampling, other targets | nnU-Net/TotalSegmentator, SynthSR, lungmask | custom stage; 6.4 % on a tilted CT |
| `Standardize` over non-zero voxels; least-squares scaling | MONAI, SynthSR | custom stage |
| Gaussian in mm with halo | Gaussian_Blur, ANTs denoise | custom stage |
| whole-case or 2D free-axis window that compiles | SynthSR, SynthSeg, StarDist, NLMs | not compilable |
| `InferenceStack` on 2D | every 2D app with copies | uncertainty fails |
| safetensors (#282), `--check` (#284) | every app | `.pt` |
| Edge: weightless apps; `InferenceStack.mha` only under `-uncertainty` | Otsu etc. | refused; extra file |
| Edge: emit `accumulation_dtype` | float outputs | 1.6e-3 |
| Edge: CTFM liver on ULS23 001166_01_01_033_lesion_01 | CTFM | 288 of 1455 voxels, unexplained |
