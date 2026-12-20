# fidopt

fidopt is a frictionless research exchange for biomedical image registration, segmentation and synthesis: a corpus
built once, every method ported to a KonfAI app that gives its authors' results and that anyone can run again, and challenges that do not close,
with one scorer and public leaderboards at [fidopt.io](https://fidopt.io). [Why it exists, and what it does](overview.md).

## Where to start

| You want to | Read |
|---|---|
| know how your method does, on development cases and then on the test cases | [Evaluate your method](evaluate.md) |
| put a published method on the leaderboards | [Add a method](add-method.md) |
| bring a dataset to the corpus | [Add a dataset](add-dataset.md) |
| correct a reference a result is checked against | [Correct a reference](review.md) |
| know how a number is computed and ranked | [Protocol](protocol.md) |
| read the leaderboards, datasets and methods from a program | [The fidopt API](api.md) |

## Reference

- [Protocol](protocol.md): the corpus, the field and its convention, the scoring, how methods run, the leaderboards.
- [The run contract](contract.md): what an app is given and what it returns, task by task.
- [The fidopt CLI](commands.md): every command of `fidopt` and its options.
- [The fidopt API](api.md): the leaderboards, datasets and methods as JSON, described in OpenAPI.
- [Environment variables](environment.md): where fidopt reads and writes.
- [Result images](results-format.md): the stores the site's viewer reads.
- [Skills](skills.md): what each one does, and how to give them to Claude Code, Codex or another agent.

- [Contributing](contributing.md): the four ways in, and how a pull request reaches the leaderboards.

For agents: [llms.txt](https://docs.fidopt.io/llms.txt) lists every page, and the leaderboards have [theirs](https://fidopt.io/llms.txt).

```{toctree}
:hidden:

overview
```

```{toctree}
:hidden:
:caption: Guides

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
```
