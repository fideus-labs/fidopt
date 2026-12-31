# Choose a method and use it

For a reader of [fidopt.io](https://fidopt.io) with images and a question. Nothing to install to read; no code to run a
method in a browser or in 3D Slicer.

## Find the leaderboard that looks like your problem

Open the task (align two images, outline structures, make one kind of image from another), then filter by kind of image and
by region. Each dataset has its own leaderboard. Prefer one whose images look like yours (same kind of image,
same region, same kind of patient) to a ranking over many.

Datasets of the same kind of problem are also ranked together, and you can tick several to rank them yourself. A method
is ranked there only if it has a result on every one of them; the methods left out are named under the table.
Until one has, the order is provisional, and the page says so.

## Read a line

- **The place.** `1`, and under it `1–4`: the places the method could hold. Of two methods, the test does not find
  the higher one better on the main measure on these cases, so a method with `1–4` is not known to be better than the fourth. The test compares case by case: a tiny
  gap seen on every case is sure, a large one that a single case makes is not.
- **The score, and ±.** The mean over the test cases, and the 95% interval of that mean. Ten cases say less than a
  hundred. *How it is ranked*, under the table, says what each measure is: **Dice**, the first for organs, is how much two
  outlines overlap, from 0 to 1.
- **\*** A measure shown and not ranked: the page says why.
- **`1 of 2 structures`.** The method outlines one of the dataset's two structures, and its score is on that one.
- **Case by case, structure by structure.** The tables under the ranking. A good mean can hide one failed case: look
  at the worst ones.
- **Not ranked.** The method lacks a case, was set for this very challenge, does no better than no registration, or
  does not outline the structures the others do. Its line says which. A method is never run on images its model has seen.

*Read before comparing*, at the top of a dataset's page, says where its ground truth falls short.

The **official board** ranks the datasets whose license is open, commercial use included, once the maintainers have accepted
them. The **research board** ranks every dataset, and marks those whose
license is not open, with that license, and those not accepted yet (`unofficial`). The two hold the same scores.

fidopt is a **preview**: methods and datasets are still being added, so a board can change from one week to the next. To
quote a result, give the date and the page's address.

## Look at a result

*Look at the images* opens the cases of a dataset with their ground truth, and a score of *Case by case* opens its case. The images are
read from Hugging Face; a method's own result is shown where its image was kept, and the page says where it was not.
Choose one structure to compare: white where the method and the ground truth agree, green what only the ground truth
has, magenta what only the method has. If the ground truth is the one that is wrong, [say so](review.md).

(using-a-method)=
## Use a method on your images

A method is a **KonfAI app**: the authors' model with what runs it, at a fixed version. Its page on fidopt.io has the ways to run
it. In each, the model runs on your computer, and your images stay there:

- **Browser**, for the methods that have it (*Runs on: A browser too*, on the methods page): choose your image, press Run, look
  at the result and save it as `.mha`, `.nii.gz` or OME-Zarr. A large image needs a graphics card, and may not fit.
- **3D Slicer**: from Slicer's Extensions Manager, install **PyTorch** and **KonfAI**, then load your image, a DICOM series
  too, and choose the app ([how to](https://github.com/vboussot/SlicerKonfAI#-quick-start)).
- **Terminal** and **Python**: the commands the page gives, in a Python environment of their own (on Windows,
  `env\Scripts\activate` in place of `. env/bin/activate`). They need Python 3.11 or later. Without an NVIDIA GPU, leave out
  `--gpu 0`: it runs on the processor, more slowly. An app that takes a mask of the body too (its page on KonfAI Apps lists
  its inputs) is given it after the image, `-i mask.nii.gz`, as the benchmark does. On Windows, `pip` gives a PyTorch without GPU: install
  [the one for your card](https://pytorch.org/get-started/locally/) first. It takes about 6 GB of disk, and the
  method's model comes on top.
  The method's page gives the time a case took on each dataset; the dataset's page, its memory too.

The browser and the terminal read an image as one file, `.nii.gz`, `.nii`, `.mha` or `.nrrd`; the terminal a photograph too
(`.png`, `.jpg`, `.tif`), 8 bits a color for a method made for photographs or radiographs. A DICOM series: open it in 3D Slicer,
then save it as `.nii.gz`. A CT keeps its Hounsfield units: an export made for the screen, 0 to 255, gives wrong outlines.

### What comes out

- **A segmentation** is one image of numbers, on your image's grid. The method's page says which structure each number is
  (*Structures*).
- **A synthesis** is the image, on your image's grid.

The result is in the folder `-o` names, under the app's name and `P000`. **Several patients:** give all their images in one
run (`-i a.nii.gz b.nii.gz`, or a folder), and their results are `P000`, `P001`... in that order; one run a patient needs
a folder of its own for each, or the last result replaces the others. `--output-format nii.gz` writes NIfTI in place of
`.mha`.

- **A registration** through `impact-reg-konfai register` is the moving image brought onto the fixed one (`P000/Moved`) and the
  transform that does it (`P000/Transform.h5`, or `P000/DisplacementField.mha`); through `konfai-apps`, the transform alone, a displacement field
  (`DisplacementField.mha`) or a `Transform.h5`. To bring another image along, in 3D Slicer, load it as a transform, put the
  image under it (module *Transforms*), then harden it. The transform gives, for a point of the fixed image, where it lies in
  the moving one: a landmark of the fixed image goes straight through it, one of the moving image through its inverse. In Python:

```python
import SimpleITK as sitk

fixed, moving = sitk.ReadImage("fixed.nii.gz"), sitk.ReadImage("moving.nii.gz")
transform = sitk.ReadTransform("Transform.h5")
# or: transform = sitk.DisplacementFieldTransform(sitk.ReadImage("DisplacementField.mha", sitk.sitkVectorFloat64))
# -1000: what stands outside the moving image, air in a CT; 0 in an MR, or in a label map (with sitk.sitkNearestNeighbor)
sitk.WriteImage(sitk.Resample(moving, fixed, transform, sitk.sitkLinear, -1000), "aligned.nii.gz")
```

### Two images to align must overlap first

The benchmark gives every pair a start: the two images already lie roughly on each other. Two scans of two days may lie many
centimeters apart in their files, and a method then ends without an error and with a wrong result. Open both in 3D Slicer:
if they do not overlap, move one with *Transforms* and harden it before you run the method.

### Look before you trust

Put the result over your image and go through the slices: a method can fail without saying so. For a registration, look at the
organs, not only at the skin.

Check its **license** too (some do not allow commercial use), and try it on a few images whose answer you know.
These methods are research software, not medical devices: do not use them for a patient's care.
