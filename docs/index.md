# fidopt

fidopt is a dynamic benchmark and a frictionless research exchange for biomedical image registration, segmentation and synthesis: a corpus
built once, every method ported to a KonfAI app that gives its authors' results and that anyone can run again, and challenges that do not close,
with one scorer and public leaderboards at [fidopt.io](https://fidopt.io). [Why it exists, and what it does](overview.md).

## Where to start

| You want to | Read |
|---|---|
| choose a method for your images, and use it | [Choose a method and use it](read.md) |
| know what fidopt is, and try it in ten commands | [Overview](overview.md) |
| know how your method does, on development cases and then on the test cases | [Evaluate your method](evaluate.md) |
| put a published method on the leaderboards | [Add a method](add-method.md) |
| bring a dataset to the corpus | [Add a dataset](add-dataset.md) |
| correct a reference a result is checked against | [Correct a reference](review.md) |
| know how a number is computed and ranked | [Protocol](protocol.md) |
| read the leaderboards, datasets and methods from a program | [The fidopt API](api.md) |

For agents: [llms.txt](https://docs.fidopt.io/llms.txt) lists every page, and the leaderboards have [theirs](https://fidopt.io/llms.txt). [What an agent can use here](skills.md#these-pages-for-an-agent).

```{toctree}
:hidden:

overview
```

```{toctree}
:hidden:
:caption: Guides

read
Evaluate your method <evaluate>
add-method
add-dataset
review
```

```{toctree}
:hidden:
:caption: Reference

protocol
contract
files
commands
api
environment
results-format
skills
```

```{toctree}
:hidden:
:caption: Project

contributing
changes
```
