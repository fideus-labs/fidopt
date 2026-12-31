# fidopt

fidopt compares methods of biomedical image registration, segmentation and synthesis on the same images, with one
scorer, and lets you run any of them on your own. The leaderboards are at [fidopt.io](https://fidopt.io), and
[the paper](https://arxiv.org/abs/2612.48856) says why it exists.

## Where to start

| You want to | Read |
|---|---|
| choose a method for your images, and use it | [Choose a method and use it](read.md) |
| know how your own method does | [Evaluate your method](evaluate.md) |
| put a method on the leaderboards | [Add a method](add-method.md) |
| bring a dataset | [Add a dataset](add-dataset.md) |
| correct a reference a result is checked against | [Correct a reference](review.md) |
| know what fidopt is, and try it in ten commands | [Overview](overview.md) |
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
evaluate
add-method
add-dataset
review
```

```{toctree}
:hidden:
:caption: Reference

protocol
commands
environment
contract
app-folder
dataset-folder
files
results-format
api
skills
```

```{toctree}
:hidden:
:caption: Project

contributing
changes
```
