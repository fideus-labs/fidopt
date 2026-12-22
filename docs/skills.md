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

The skills are not in the Python package. The GitHub CLI or the [skills](https://github.com/vercel-labs/skills)
command (Node.js) fetches them from GitHub, no clone needed, for Claude Code, Codex and the other agents they know, in
the project, or for every project:

```bash
gh skill install fideus-labs/fidopt                                 # asks which skills, for which agent
gh skill install fideus-labs/fidopt evaluate-method --agent codex --scope user
npx skills add fideus-labs/fidopt --skill evaluate-method -a codex -g
```

KonfAI's `konfai-port`: `npx skills add fideus-labs/KonfAI --skill konfai-port`, or
`gh skill install fideus-labs/KonfAI konfai-port --allow-hidden-dirs`.

An agent they do not know is given the `SKILL.md` to read.
