# Choose a method and use it

For a reader of [fidopt.io](https://fidopt.io) with images and a question. Nothing to install to read, and no code to
run a method in a browser or in 3D Slicer. Already chosen? [Use it on your images](#using-a-method).

## Find the leaderboard that looks like your problem

Open the task: [align two images](https://fidopt.io/#/registration), [outline
structures](https://fidopt.io/#/segmentation) or [make one kind of image from another](https://fidopt.io/#/synthesis).
Then filter by kind of image and by region.

Each dataset has its own leaderboard. Prefer one whose images look like yours (same kind of image, same region, same
kind of patient) to a ranking over many.

Datasets of the same kind of problem are also ranked together, and you can tick several to rank them yourself. A method
is ranked there only if it has a result on every one of them: the others are named under the table.

## Read a line

### Read a score

A score is the mean over the test cases. The number after `±` is its 95% interval: ten cases say less than a hundred.

| Measure | What it says | Perfect |
|---|---|---|
| Dice | how much two outlines overlap | 1 |
| Surface Dice | the share of the two contours that lie within a tolerance of each other, 1 mm unless the dataset's page says otherwise | 1 |
| HD95 | how far apart the contours are: 95% of their points are closer than this, in mm on most datasets | 0 |
| TRE | the distance between matching points once the images are aligned, in mm on most datasets | 0 |
| MAE, PSNR, SSIM | how close a synthetic image is to the real one | 0 for the MAE, 1 for the SSIM; a higher PSNR is better |

### Read a place

- **The order** averages a method's ranks on every measure ranked. So the first may have a lower Dice than the second:
  it did better on the others.
- **`1–4`: the places the method could hold.** They go from the first to the last of the methods that a statistical test
  does not tell from it; one placed between them can still be surely better or worse. The test compares ranks case by
  case: a tiny gap seen on every case is sure, a large one that a single case makes is not. Under the leaderboard,
  *Rank* in the list of measures shows these ranks.
- **The same place twice** is an equal mean rank. It does not say that the two are tied.
- **Not ranked.** The method lacks a case, was set for this very challenge, does no better than no registration, or does
  not outline the structures the others do. Its line says which.

### Read the marks

- **`without liver`, `1 of 2 structures`.** What the method does not outline: its score is on the others.
- **`restricted`, `CC BY-NC 4.0`, `trained on restricted data`.** The license of the method, or that of the data it
  learned from, does not allow every use. Its page says which.
- **`no corrective click`.** The method takes the first click or box alone.
- **All columns**, above a dataset's table, adds the folds, the memory, the machine and the measures shown and not
  ranked.
- **SDlogJ and Folds**, on a registration: how irregular the deformation is, 0 for a smooth one, and the share of the
  image it folds.
- **Time, RAM and GPU** are orders of magnitude: other work could run on the machine, and a method can take less memory
  on a smaller card.
- **\*** A measure shown and not ranked: the page says why.
- **Provisional.** No method has a result on every dataset of the group yet.
- **Official or research.** The official board ranks the datasets whose license is open, commercial use included, once
  the maintainers have accepted them. The research board ranks every dataset, and marks the others with their license,
  or `unofficial`. The scores are the same.

fidopt is a **preview**: methods and datasets are still being added, so a board can change from one week to the next. To
quote a result, give the date and the page's address.

## Look before you trust

- **Look at the worst cases.** A good mean can hide a failed one: *Case by case*, or
  *Pair by pair*, under the ranking, shows them all.
- **Look at the images.** *Look at the images* opens the cases with their ground truth outlined in green, the method's
  result in magenta, and white where the two meet. For a registration or a synthesis, go from *Before* to *After*, and
  lay the two images over one another, in a checkerboard, behind a curtain or side by side. A method's own result is
  shown where its image was kept.
- **Read the limits.** *Read before comparing*, at the top of a dataset's page, says where its ground truth falls short.
  If it is the ground truth that is wrong, [say so](review.md).
- **Try it on your own images**, a few whose answer you know. Put the result over the image and go through the slices: a
  method can fail without saying so. For a registration, look at the organs, not only at the skin.
- **Check its license.** Some do not allow commercial use.

These methods are research software, not medical devices: do not use them for a patient's care.

(using-a-method)=
## Use a method on your images

A method is a **KonfAI app**: the authors' model with what runs it, at a fixed version. Its page on fidopt.io, under
*Run it*, has the ways to run it. In each, the model runs on your computer, and your images stay there.

| Way | What to do |
|---|---|
| **Browser**, for the methods that have it (*Runs on: A browser too*) | choose your image, press Run, look at the result and save it as `.mha`, `.nii.gz` or OME-Zarr. A large image needs a graphics card, and may not fit |
| **3D Slicer** | from the Extensions Manager, install **PyTorch** and **KonfAI**, load your image, a DICOM series too, and choose the app ([how to](https://github.com/vboussot/SlicerKonfAI#-quick-start)) |
| **Terminal** or **Python** | copy the commands of the method's page |

### In a terminal

The method's page gives its own commands. To outline 104 structures on a CT, say:

```bash
python3 -m venv env && . env/bin/activate
pip install konfai-apps
konfai-apps infer fideus-labs/fidopt-segmentation:MONAI_WholeBody -i image.nii.gz -o out --gpu 0
```

- It needs Python 3.11 or later, and about 6 GB of disk, the method's model on top.
- Without an NVIDIA GPU, leave out `--gpu 0`: it runs on the processor, more slowly.
- An app that takes a mask of the body too (its page on KonfAI Apps lists its inputs) is given it after the image,
  `-i mask.nii.gz`, as the benchmark does.
- On Windows, write `env\Scripts\activate` in place of `. env/bin/activate`. `pip` gives a PyTorch without GPU there:
  install [the one for your card](https://pytorch.org/get-started/locally/) first.
- The method's page gives the time a case took on each dataset, and the dataset's page its memory too.

### Your images

- **One file an image**: `.nii.gz`, `.nii`, `.mha` or `.nrrd`. The terminal also takes a photograph (`.png`, `.jpg`,
  `.tif`), 8 bits a color, for a method made for photographs or radiographs.
- **A DICOM series**: open it in 3D Slicer, then save it as `.nii.gz`.
- **A CT keeps its Hounsfield units.** An export made for the screen, 0 to 255, gives wrong outlines.
- **Several patients**: give all their images in one run (`-i a.nii.gz b.nii.gz`, or a folder). With one run a patient,
  give each a folder of its own, or the last result replaces the others.

(two-images-to-align-must-overlap-first)=
**Two images to align must overlap first.** Two scans of two days may lie many centimeters apart in their files, and a
method then ends without an error and with a wrong result. Open both in 3D Slicer: if they do not overlap, move one with
*Transforms* and harden it before you run the method. The benchmark gives every pair such a start.

### What comes out

The result is in the folder `-o` names, under the app's name and `P000`: `P001` for the second patient, and so on in the
order given.

| Task | The result |
|---|---|
| Segmentation | one image of numbers, on your image's grid. The method's page says which structure each number is (*Structures*) |
| Synthesis | the image, on your image's grid |
| Registration, through `konfai-reg register` | the moving image brought onto the fixed one (`Moved`), and the transform that does it (`Transform.h5`, or `DisplacementField.mha`) |
| Registration, through `konfai-apps` | the transform alone |

`--output-format nii.gz` writes NIfTI in place of `.mha`.

### Bring another image along

Once two images are aligned, the transform also moves a label map or another image that lies on the moving one. In 3D
Slicer, load it as a transform, put the image under it (module *Transforms*), then harden it. In Python:

```python
import SimpleITK as sitk

fixed, moving = sitk.ReadImage("fixed.nii.gz"), sitk.ReadImage("moving.nii.gz")
transform = sitk.ReadTransform("Transform.h5")
# or: transform = sitk.DisplacementFieldTransform(sitk.ReadImage("DisplacementField.mha", sitk.sitkVectorFloat64))
# -1000: what stands outside the moving image, air in a CT; 0 in an MR, or in a label map (with sitk.sitkNearestNeighbor)
sitk.WriteImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, -1000), "aligned.nii.gz")
```

The transform gives, for a point of the fixed image, where it lies in the moving one: a landmark of the fixed image goes
straight through it, one of the moving image through its inverse.
