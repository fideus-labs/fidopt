# Choose a method and use it

For a reader of [fidopt.io](https://fidopt.io) with images and a question. Nothing to install to read; no code to run a
method in a browser or in 3D Slicer.

## Find the leaderboard that looks like your problem

Open the task (align two images, outline structures, make one kind of image from another), then filter by kind of image and
by region. Each dataset has its own leaderboard. Prefer one whose images look like yours (same kind of image,
same region, same kind of patient) to a ranking over many.

Datasets of the same kind of problem are also ranked together, and you can tick several to rank them yourself. A method
is ranked there only if it has a result on every one of them; the methods left out are named under the table.

## Read a line

- **The place.** `1`, and under it `1–4`: the places the method could hold. The test cannot tell these methods apart
  on these cases, so a method with `1–4` is not known to be better than the fourth.
- **The score, and ±.** The mean over the test cases, and the 95% interval of that mean. Ten cases say less than a
  hundred.
- **\*** A measure shown and not ranked: the page says why.
- **`1 of 2 structures`.** The method outlines one of the dataset's two structures, and its score is on that one.
- **Case by case, structure by structure.** The tables under the ranking. A good mean can hide one failed case: look
  at the worst ones.
- **Not ranked.** The method lacks a case, was set for this very challenge, does no better than no registration, or
  outlines fewer structures than the others. Its line says which. A method is never run on images its model has seen.

*Read before comparing*, at the top of a dataset's page, says where its ground truth falls short.

The **official board** ranks the datasets whose licence allows a public leaderboard, once the maintainers have accepted
them. The **research board** ranks every dataset, and marks the ones that are `non-commercial` or `unofficial` (not
accepted yet). The two hold the same scores.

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
it:

- **Browser**, for the methods that have it: choose your image and press Run. The model runs on your computer and your
  image does not leave it.
- **3D Slicer**: from Slicer's Extensions Manager, install **PyTorch** and **KonfAI**, then load your image and choose the app
  ([how to](https://github.com/vboussot/SlicerKonfAI#-quick-start)).
- **Terminal** and **Python**: `pip install konfai-apps`, then the command the page gives.

Before you rely on it, check its **licence** (some do not allow commercial use) and try it on a few images whose answer you know.
These methods are research software, not medical devices: do not use them for a patient's care.
