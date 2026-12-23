# Skills

fidopt's skills tell an agent how to do each kind of work on the benchmark, one folder a skill with its `SKILL.md`,
and the scripts and templates it uses beside it.

| Skill | What it does |
|---|---|
| `evaluate-method` | evaluates your method: development cases, the test cases, where it stands |
| `add-method` | adds a published method, from its licences and training data to its rows |
| `wrap-method` | makes an app of a tool that cannot be ported |
| `verify-method` | reviews a method before it joins: licence, convention, pins, settings |
| `add-dataset` | adds a dataset, from its licence to its independent review |
| `correct-reference` | proposes a correction of a reference |
| `score-and-boards` | changes a metric, the ranking or the site |

Porting a method to a KonfAI app, and proving the port gives the authors' results, is KonfAI's
[`konfai-port`](https://github.com/fideus-labs/KonfAI/blob/main/.claude/skills/konfai-port/SKILL.md) skill, in
KonfAI's repository.

## In a clone of fidopt

Nothing to install: the skills are in `skills/`, and `.claude/skills/` (Claude Code) and `.agents/skills/` (Codex and
most other agents) link to it. Start the agent in the clone.

## With the package alone

The skills are not in the Python package. With Node.js, `npx` fetches them, no clone needed, for Claude Code, Codex and
the other agents it knows, in the project, or for every project (`--global`):

```bash
npx skills add fideus-labs/fidopt                                 # asks which skills, for which agent
npx skills add fideus-labs/fidopt --skill evaluate-method --agent codex --global
npx skills add fideus-labs/KonfAI --skill konfai-port             # KonfAI's own
```

An agent it does not know is given the `SKILL.md` to read.

## These pages, for an agent

Each page of this documentation is also in Markdown, at its address with `.md` (<https://docs.fidopt.io/read.md>) or for
a request with `Accept: text/markdown`:

- [llms.txt](https://docs.fidopt.io/llms.txt) lists them, and [llms-full.txt](https://docs.fidopt.io/llms-full.txt) holds
  them all.
- [skill.md](https://docs.fidopt.io/skill.md) is a short skill for an agent that has none of fidopt's: what fidopt answers, and how.
- `https://docs.fidopt.io/mcp` is an MCP server with two tools, `search_docs` and `read_page`. It only reads these
  pages, with no key and no account. In Claude Code:

```bash
claude mcp add --transport http fidopt-docs https://docs.fidopt.io/mcp
```
