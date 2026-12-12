"""init.py - example extension: session checkpoints (:checkpoint).

Saves the session to its .flow file - the checkpoint - then leaves it for a
fresh branch of itself: ctx.client.clone() launches a NEW agent carrying the
conversation (its own name, socket and scratch directory) and moves this tab
to it. The conversation on screen stays put; autosave writes the branch to a
NEW .flow from here on and the checkpoint file stays frozen at this point.
Return to the checkpoint with :sessions (or :load <path>).

The same two calls are the seam for any branch-and-continue command: pass a
spec to clone to shape the branch - e.g.
ctx.client.clone({"messages": [seed]}) to continue research on a summarized
copy of the session (see examples/extensions/summarize)."""
import cai


@cai.command(help="checkpoint the session and continue on a fresh branch", idle=True)
def checkpoint(ctx: cai.CommandContext):
    """Checkpoint the session, then continue on a fresh branch of it."""
    saved = ctx.client.save(None)
    if not saved:
        ctx.write("checkpoint failed: could not save the session\n")
        return
    info = ctx.client.clone()
    if not info:
        ctx.write("clone failed: still on the checkpointed session\n")
        return
    ctx.write(f"checkpoint {saved}\ncontinuing as {info.get('name')}\n")
