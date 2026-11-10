# KonfAI's missing pieces

Each is a KonfAI or Edge PR for Valentin to decide. Until then the port keeps a custom stage (no Edge) or leaves the
step out, says so, and measures the cost with recipe (c).

| piece | for | cost today |
|---|---|---|
| centre crop then resize; per-slice body crop | TXV, lungmask | custom / Python stage |
| connected components, label fusion, instance postprocessing | lungmask, SynthSeg, StarDist, InstanSeg, Cellpose | Python stage, no Edge |
| conform to 1 mm 256³ + histogram scaling (FreeSurfer) | FastSurfer | custom stage, no Edge |
| a value read from the case passed to the network | FastSurfer (sub-mm scans) | fixed at 1 mm, unmeasured on 0.6 mm data |
| `Standardize` over non-zero voxels; least-squares scaling | MONAI, SynthSR | custom stage |
| Gaussian in mm with halo | Gaussian_Blur, ANTs denoise | custom stage |
| whole-case or 2D free-axis window that compiles | SynthSR, SynthSeg, StarDist, NLMs | not compilable |
| Edge: CTFM liver on ULS23 001166_01_01_033_lesion_01 | CTFM | 288 of 1455 voxels, unexplained |
| free channel axis at export | grey and RGB on one network | an `in_channels` key, one program per count |
| an output mirroring another group than the first input (`_refuse_another_mirror`) | an output on its own grid | network upsamples to the window; SAM 3: 41 pixels against 31 |
| weights over 2 GiB: `export_to_onnx` inlines them | SAM 3 (842 M values) | drop what does not run, or no Edge |
| Edge: crop to another app's output, chained programs (`Crop source`, app.json `needs`) | 7 TotalSegmentator sub-tasks | parity in Python; the compiler carries them, the runtime's crop and `needs` wait on KonfAI Edge's release |
| Edge: `GaussianFloat16`'s float16 sum | nnU-Net ports | near ties: `total_6mm` Pat_3 at Dice 0.952 |
| Edge: `grid: zoom` summing as scipy does | TotalSegmentator | Python only |
| MONAI's inverse at exact ties (float32 coordinates, not proven) | MONAI lowres | 0.275 %; no single tie rule holds |
| float16 sum when the network de-normalises inside it | nnsyn | 1-3e-4, within the limit |
