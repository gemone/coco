# coco-code-agent

The code agent for coco: a coding persona on the `system_context` extension
point (`coco.api.hooks.SystemSpec`) plus the `code` profile that ships it.

The persona is a fragment, not a fork. The loop joins every contributor's
non-`None` fragment with a blank line and hands the result to the provider as
`ModelSpec.system`; this distribution adds what is specific to changing code
to the base prompt that `coco-context` supplies and the guidance files that
`coco-instruction` collects:

- look before editing: read the file, search for the callers of what changes;
- make the smallest coherent change and match the surrounding code;
- verify with the project's own test and lint commands, and report the exact
  commands and output -- never claim a check that did not run;
- tool discipline (the dedicated tools are the default: `read_file` instead
  of `cat`/`head`/`tail`, `glob` / `grep` instead of `find`/`grep(1)`;
  `run_command` is the fallback for what no tool does -- tests, linters,
  builds, git; fetching a URL is `web_fetch`, never `curl` or `wget` in the
  shell; read-only commands in the working
  directory and /tmp pass the command rules);
- stop and ask on ambiguity and before anything destructive; no commit, push,
  or pull request unless the human asks.

The profile is the standard chat assembly plus this fragment:

```yaml
plugins: [tools, web-fetch, agent-loop, sessions, history, compaction, instruction, skill, browser, auto-learning, code-prompt, clock, context, auto-review, agent-commands, trace, work-guard]
```

`sessions` is what makes a code-agent conversation survive a restart: the
`code` profile persists turns to the session store like the default `agent`
profile, so `coco agent -p code` resumes where it left off, `/sessions`
switches, and `/compact` folds. `context` (the base prompt) and `instruction`
(the guidance files) are listed beside the fragment -- it assumes both. The
listing runs backwards in the prompt: pluggy delivers the last-registered
implementation first, so the prompt reads base prompt, persona, guidance.

The prompt is advice, not enforcement: a model can ignore it. The loop's
permissions and gate, and the `coco-auto-review` reviewer, are the parts that
actually constrain what runs. A deployment that wants different instructions
configures the `context` plugin's `instructions`, which joins the base prompt
ahead of this fragment, or drops a guidance file where the `instruction`
plugin reads it, which lands after the fragment.

Run it with `coco agent -p code` (or `coco chat -p code` for print). The driver injects every installed model
adapter into whichever profile is selected, so the code profile needs no
provider plugins of its own; pick the provider with `/model` as usual.
