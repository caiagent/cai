# checkpoint — an example cai extension

Session checkpoints: **`:checkpoint`** saves the session to its `.flow` file (the
checkpoint), then leaves it for a fresh branch of itself — a new agent carrying
the conversation, which the tab moves to. You keep typing into the same
conversation, but under a new agent name — so autosave writes the branch to a
**new** `.flow` from here on and the checkpoint file stays frozen at this point. Return to the checkpoint with `:sessions` (or
`:load <path>`).

## Layout

```
checkpoint/
├── README.md
└── init.py      # @cai.command checkpoint
```

A cai extension is a self-contained bundle. cai imports the bundle's `init.py`
at startup; the `@cai.command` decorator registers `:checkpoint` onto the
Environment being loaded.

## Install

```sh
cp -r examples/extensions/checkpoint ~/.config/cai/extensions/
```

Start cai: `:checkpoint` tab-completes after `:` and is in the Ctrl-P palette.

## How it works

Two calls on the tab's client, nothing else:

- `ctx.client.save(None)` — persist the session to `<name>.flow` (the
  checkpoint).
- `ctx.client.clone()` — launch a new agent as a branch of this one and move
  the tab to it. The conversation, model, tools, and skills carry over; the
  branch has its own name, socket and scratch directory (a file the old
  agent left in its scratch is not there for the branch). The agent left
  behind is closed. `ctx.client` is the same object before and after — it
  now talks to the branch.

An agent behind a socket never turns into another one, so there is no wire op
for this: the TUI reads the agent's state (its `save`) and launches the new
agent itself. The command is registered `idle=True`: leaving an agent closes
it, so `clone()` refuses while a run is in flight.

## Notes

- **This is the seam for any branch-and-continue command.** `clone` takes an
  optional spec of the branch's nameable state (a key present overrides, an
  absent one inherits): `ctx.client.clone({"messages": [seed]})` is
  summarize-and-continue (see `examples/extensions/summarize`), and
  `ctx.client.clone({"messages": []})` is a fresh session that keeps the
  model/tools/skills.
- Sent mid-run, the op (like `:compact`'s `set_messages`) waits for the turn
  to finish; the input line blocks until then.
- The type is annotated (`ctx: cai.CommandContext`), so your editor can jump
  from `ctx.<field>` into its definition.
