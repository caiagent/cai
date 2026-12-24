"""llm: the core agentic loop.

call_llm drives the cycle: ask the model -> if it requests tools, run them and
feed the results back -> repeat until the model answers with no tool calls (or
max_steps). It is a *generator*: it yields cai.events.Event objects as output
streams in, and returns the final answer string as the generator's return value
(StopIteration.value). Hooks fire at the documented points so a caller can veto
a tool, rewrite the final answer, or react to a finished turn - a hook acts by
returning a cai.HookResult (see cai.hooks), or observes by returning nothing.

  gen = call_llm(messages, model, api, tools=..., tools_dispatch=...)
  try:
      for event in gen:
          ...                       # stream content / render tool calls
  except StopIteration as stop:
      answer = stop.value           # the final assistant text

This is the smallest loop still faithful to cai's design: streaming, tool
dispatch, and the hook events. Steering, interrupts, strict-format, context
trimming, and stuck detection are deliberately left to later layers.

Layering note: unlike cai's call_llm (which leaves the final assistant message
for a higher `enrich` layer to append), this version appends it to `messages`
itself, so `messages` is the complete transcript once the call returns."""
from __future__ import annotations

import json
import logging
import threading
import time

from cai.events import Event, EventType
from cai.hooks import HookContext, HookEvent, HooksRegistry, RunGate, ToolCall
from cai.hooks import current_model, current_system_prompt, current_tools
from cai.hooks import reset_gate, set_gate, veto_message
from cai.origin import ORIGIN_KEY
from cai.request_records import RequestRecord
from cai.ui import NULL_UI, reset_ui, set_ui


log = logging.getLogger("cai")


class LLMError(Exception):
    pass


class MaxStepsReached(LLMError):
    def __init__(self, max_steps):
        super().__init__(f"reached max_steps={max_steps} without a final answer")
        self.max_steps = max_steps


def _as_registry(hooks):
    """call_llm takes a HooksRegistry, or None for no hooks. (the list ->
    registry translation lives in Run, not here.)"""
    if hooks is None:
        return HooksRegistry()
    return hooks


def _interrupted(interrupt):
    """True when a kill was requested. interrupt is a threading.Event (or None,
    meaning the run can't be interrupted)."""
    return interrupt is not None and interrupt.is_set()


class SteerQueue:
    """thread-safe queue of steering messages: push() from any thread, drain()
    returns and clears them. call_llm drains it at each turn boundary (via the
    steer= callable) and folds the messages in as user turns.

    each entry is a (text, origin) pair: origin is None for the user's own
    steer, else who wrote the text (see cai.origin). drain_entries() hands the
    pairs to the loop; drain() / snapshot() / remove() speak plain texts."""

    def __init__(self):
        self._lock = threading.Lock()
        self._entries = []

    def push(self, text, origin=None):
        with self._lock:
            self._entries.append((text, origin))

    def drain_entries(self):
        """return and clear the queued (text, origin) pairs, in order."""
        with self._lock:
            entries = self._entries
            self._entries = []
        return entries

    def drain(self):
        """return and clear the queued texts, in order (origins dropped)."""
        texts = []
        for text, _origin in self.drain_entries():
            texts.append(text)
        return texts

    def pending(self):
        """whether any steered texts are queued (a drain would return some)."""
        with self._lock:
            return len(self._entries) > 0

    def count(self):
        """how many steered texts are queued (0 when a drain would return none)."""
        with self._lock:
            return len(self._entries)

    def snapshot(self):
        """the queued texts in delivery order (a copy) - what a UI lists."""
        with self._lock:
            texts = []
            for text, _origin in self._entries:
                texts.append(text)
            return texts

    def remove(self, index, text):
        """drop the queued text at `index`, but only if it still reads `text`:
        a drain (or another removal) racing the UI shifts the list, and then
        the stale index must not take a neighbour. returns whether it did."""
        with self._lock:
            if index < 0 or index >= len(self._entries):
                return False
            if self._entries[index][0] != text:
                return False
            del self._entries[index]
            return True


def _fold_steered(messages, entry):
    """append one drained steer to the conversation as a user turn and return
    the USER event announcing it. `entry` is what a steer= callable yields: a
    plain text (the user's own steer), or a (text, origin) pair - a non-None
    origin is stored as the message's `_origin` and carried on the event."""
    text = entry
    origin = None
    if isinstance(entry, (tuple, list)):
        text, origin = entry
    message = {"role": "user", "content": text}
    if origin is not None:
        message[ORIGIN_KEY] = origin
    messages.append(message)
    return Event(type=EventType.USER, text=text, origin=origin)


def _parse_args(arguments):
    """parse a tool call's raw argument blob into a dict. returns (ok, args): ok
    is False when the blob was non-empty but not a valid JSON object, so the
    caller can hand the model a clear error instead of running the tool with no
    args (which surfaces later as a confusing 'missing argument'). an empty blob
    is a valid no-arg call."""
    if not arguments:
        return True, {}
    try:
        parsed = json.loads(arguments)
    except (ValueError, TypeError):
        return False, {}
    if not isinstance(parsed, dict):
        return False, {}
    return True, parsed


def _normalize_tool_calls(tool_calls):
    """coerce the provider's raw tool_calls into call records cai can trust: drop
    entries that aren't well-formed function calls, and validate each survivor's
    arguments exactly once here, so _handle_tool_calls never re-parses. each record
    keeps the provider's own id verbatim (the provider matches tool replies on it,
    so we must never rewrite it), the model's original argument string, the parsed
    args, and whether they parsed. dropping is logged, never raised, so one
    malformed call can't abort the whole run."""
    calls = []
    for call in tool_calls:
        if not isinstance(call, dict):
            log.warning("dropping tool call that is not an object: %r", call)
            continue
        if call.get('type') != 'function':
            log.warning("dropping tool call with non-function type: %r", call.get('type'))
            continue
        function = call.get('function')
        if not isinstance(function, dict):
            log.warning("dropping tool call with no function object: %r", call)
            continue
        name = function.get('name')
        if not isinstance(name, str) or not name:
            log.warning("dropping tool call with no function name: %r", call)
            continue
        arguments = function.get('arguments')
        if not isinstance(arguments, str):
            arguments = ''
        valid, args = _parse_args(arguments)
        clean = {}
        clean['id'] = call.get('id')
        clean['name'] = name
        clean['arguments'] = arguments
        clean['args'] = args
        clean['valid'] = valid
        calls.append(clean)
    return calls


def _dispatch_tool(tools_dispatch, name, args):
    """run one tool through the caller's dispatcher, always returning a string.
    failures (no dispatcher, an exception) become an 'Error:' result the model
    reads, rather than blowing up the loop."""
    if tools_dispatch is None:
        return f"Error: no tool dispatcher configured for tool '{name}'"
    try:
        result = tools_dispatch(name, args)
    except Exception as e:
        log.exception("tool %s raised", name)
        return f"Error: tool '{name}' raised: {e}"
    if result is None:
        return ""
    return str(result)


def _retry_event(error, attempt, attempts, delay):
    """the RETRY event for a model call that failed on `attempt` and is about
    to be tried again after `delay` seconds."""
    status = error.status
    if getattr(error, 'dropped', False):
        what = "response cut off mid-stream"
    elif status == 429:
        what = "rate limited (429)"
    elif status is None:
        what = "network error"
    else:
        what = f"server error ({status})"
    retry = {}
    retry['status'] = status
    retry['attempt'] = attempt + 1
    retry['attempts'] = attempts
    retry['delay'] = delay
    retry['error'] = str(error)
    text = f"{what}: retrying in {delay:g}s (attempt {attempt + 1} of {attempts})"
    return Event(type=EventType.RETRY, text=text, retry=retry)


def _turn(api,
          call_messages,
          model,
          tools,
          tool_choice,
          reasoning_effort,
          temperature,
          stream,
          interrupt,
          messages,
          hooks,
          config,
          ui,
          hooks_data):
    """Ask the model once, and keep asking while the failure is temporary.

    yields the content/reasoning events as they arrive and returns
    (content, reasoning, tool_calls, usage).

    in plain steps:
      1. send the request (_attempt), then tell the hooks how it went.
      2. it worked -> return the answer.
      3. it failed for good (bad key, bad request, out of attempts) -> the
         ApiError goes up to the caller. a failure never reads as an empty
         answer.
      4. it failed for now (rate limit, server hiccup, network) -> yield a
         RETRY event so the human sees why nothing is happening, wait, and go
         back to step 1.

    the api decides what "for now" means and how long to wait (retry_wait);
    this function only does the waiting, because only the loop can yield
    events. an interrupt during the wait ends the turn with an empty answer.

    every request gets a RequestRecord of its own, which the api fills in.
    the loop keeps none of them: once a request ended - answered, failed or
    interrupted - after_request hands its record to whoever registered a hook
    (the TUI's :requests view does). `messages`, `hooks`, `config`, `ui` and
    `hooks_data` are only here to build that hook's context."""
    # imported here, not at module level: cai.api pulls in requests, which
    # this module otherwise never needs.
    from cai.api import ApiError

    attempt = 0
    while True:
        attempt += 1

        # steps 1-2: one request. a temporary failure happens before the
        # model sent anything - or part-way through its stream, when that
        # broke off: the events the failed attempt yielded (reasoning, the
        # start of an answer) were shown live, and the RETRY event below
        # tells the reader they are void. nothing of it is kept.
        record = RequestRecord()
        error = None
        try:
            answer = yield from _attempt(api,
                                         call_messages,
                                         model,
                                         tools,
                                         tool_choice,
                                         reasoning_effort,
                                         temperature,
                                         stream,
                                         interrupt,
                                         record)
        except ApiError as e:
            error = e
        finally:
            _fire_after_request(record, messages, model, hooks, config, ui, hooks_data)
        if error is None:
            return answer

        # step 3: give up when the api says this failure is final.
        wait = api.retry_wait(error, attempt)
        if wait is None:
            raise error
        delay, attempts = wait

        # step 4: say so, wait, try again.
        event = _retry_event(error, attempt, attempts, delay)
        log.warning("llm: %s", event.text)
        yield event

        interrupted = _sleep(delay, interrupt)
        if interrupted:
            return "", "", None, {}


def _fire_after_request(record, messages, model, hooks, config, ui, hooks_data):
    """fire after_request for one HTTP request to the model server that just
    ended. the hook finds the request's record in ctx.request."""
    ctx = HookContext(event=HookEvent.AFTER_REQUEST,
                      messages=messages,
                      model=current_model(model),
                      config=config,
                      ui=ui,
                      request=record,
                      data=_merge_data(hooks_data))
    hooks.fire(HookEvent.AFTER_REQUEST, ctx)


def _sleep(seconds, interrupt):
    """wait `seconds`, waking early if the run is interrupted. returns True
    when it was."""
    if interrupt is None:
        time.sleep(seconds)
        return False
    return interrupt.wait(seconds)


def _attempt(api,
             call_messages,
             model,
             tools,
             tool_choice,
             reasoning_effort,
             temperature,
             stream,
             interrupt,
             record):
    """Send the request to the model exactly once - no retrying here, that is
    _turn's job (retry=False tells the api the same).

    yields the content/reasoning events and returns
    (content, reasoning, tool_calls, usage). the answer comes back either in
    one piece or streamed chunk by chunk, depending on `stream`."""
    request = {}
    request['tools'] = current_tools(tools)
    request['tool_choice'] = tool_choice
    request['reasoning_effort'] = reasoning_effort
    request['temperature'] = temperature
    # handed down so a kill bites while the api is blocked on the network.
    request['interrupt'] = interrupt
    request['retry'] = False
    # the api writes down what it sent and what came back in here.
    request['record'] = record

    if stream:
        answer = yield from _streamed_answer(api, call_messages, model, request, interrupt)
    else:
        answer = yield from _whole_answer(api, call_messages, model, request)
    return answer


def _whole_answer(api, call_messages, model, request):
    """the non-streaming request: wait for the full answer, then yield it as
    one reasoning event and one content event."""
    content, reasoning, tool_calls, usage = api.chat(call_messages,
                                                     current_model(model),
                                                     **request)
    if reasoning:
        yield Event(type=EventType.REASONING, text=reasoning)
    if content:
        yield Event(type=EventType.CONTENT, text=content)
    return content or "", reasoning or "", tool_calls, usage or {}


def _streamed_answer(api, call_messages, model, request, interrupt):
    """the streaming request: yield each chunk as it arrives and piece the
    full answer together along the way. the tool calls and the usage only
    come at the end of the stream."""
    content_parts = []
    reasoning_parts = []
    tool_calls = None
    usage = {}

    chunks = api.chat(call_messages,
                      current_model(model),
                      stream=True,
                      **request)
    for content, reasoning, finished_tool_calls, chunk_usage in chunks:
        # the api stops the stream on an interrupt itself; this check covers
        # an api without that support.
        if _interrupted(interrupt): break
        if reasoning:
            reasoning_parts.append(reasoning)
            yield Event(type=EventType.REASONING, text=reasoning)
        if content:
            content_parts.append(content)
            yield Event(type=EventType.CONTENT, text=content)
        if finished_tool_calls is not None:
            tool_calls = finished_tool_calls
        if chunk_usage:
            usage = chunk_usage

    return "".join(content_parts), "".join(reasoning_parts), tool_calls, usage


def _merge_data(hooks_data, **event_keys):
    """the HookContext.data for one fire: the caller's hooks_data with this
    event's own keys layered on top, so caller-supplied data reaches every hook
    while each event can still attach what it needs."""
    data = dict(hooks_data or {})
    data.update(event_keys)
    return data


def _handle_tool_calls(calls,
                       messages,
                       content,
                       reasoning,
                       tools_dispatch,
                       hooks,
                       model,
                       config,
                       ui,
                       hooks_data,
                       usage):
    """Append the assistant turn carrying every call, then run each tool:
    emit tool_call, fire before_tool_call (veto), dispatch, emit tool_result,
    append the tool message, fire messages_mutated + after_tool_call. Mutates
    `messages` in place and yields the tool events. `calls` is the normalized
    list from _normalize_tool_calls, so every entry has an id, name, original
    argument blob, parsed args, and a valid flag; every call gets a matching tool
    message, even one whose arguments don't parse, so the next request's tool_call
    ids all line up."""
    # one assistant message carrying every call (the canonical OpenAI shape:
    # one assistant turn with N tool_calls, then N tool messages). arguments that
    # didn't parse are echoed as '{}' rather than the model's broken blob: a strict
    # provider re-parses the history and 400s on invalid JSON. the original blob is
    # still shown to the model in the tool result below, so it can correct itself.
    wire_calls = []
    for call in calls:
        arguments = call['arguments']
        if not call['valid']:
            arguments = '{}'
        function = {}
        function['name'] = call['name']
        function['arguments'] = arguments
        wire_call = {}
        wire_call['id'] = call['id']
        wire_call['type'] = 'function'
        wire_call['function'] = function
        wire_calls.append(wire_call)

    assistant_msg = {}
    assistant_msg['role'] = 'assistant'
    assistant_msg['content'] = content or ''
    assistant_msg['tool_calls'] = wire_calls
    if reasoning:
        assistant_msg['_reasoning'] = reasoning
    messages.append(assistant_msg)

    # publish the run gate for the duration of the dispatch loop, so an in-process
    # tool that calls another tool on the model's behalf (the python tool) routes
    # through the same before/after_tool_call hooks - a gate vetoes an inner call
    # too. the loop below still fires its own hooks inline (its event ordering,
    # message append and messages_mutated, is unchanged); the gate is only read by
    # tools that dispatch during their own call.
    gate = RunGate(hooks=hooks,
                   dispatch=tools_dispatch,
                   model=model,
                   config=config,
                   ui=ui,
                   messages=messages,
                   usage=usage,
                   hooks_data=hooks_data)
    token = set_gate(gate)
    ui_token = set_ui(ui)
    try:
        for call in calls:
            call_id = call['id']
            name = call['name']
            arguments = call['arguments']
            args = call['args']

            yield Event(type=EventType.TOOL_CALL, tool_name=name, tool_args=args, tool_call_id=call_id)

            tool_call = ToolCall(name=name, arguments=arguments, args=args, id=call_id)
            hook_ctx = HookContext(event=HookEvent.BEFORE_TOOL_CALL,
                                   messages=messages,
                                   model=current_model(model),
                                   config=config,
                                   ui=ui,
                                   usage=usage,
                                   tool_call=tool_call,
                                   data=_merge_data(hooks_data))
            before = hooks.fire(HookEvent.BEFORE_TOOL_CALL, hook_ctx)

            if before.vetoed:
                result = veto_message(name, before.reason)
                log.info("tool call: %s vetoed by hook", name)
            elif not call['valid']:
                result = f"Error: arguments for tool '{name}' were not valid JSON: {arguments}"
                log.info("tool call: %s had unparseable arguments", name)
            else:
                result = _dispatch_tool(tools_dispatch, name, args)

            is_error = result.startswith('Error:')
            yield Event(type=EventType.TOOL_RESULT,
                        tool_name=name,
                        tool_result=result,
                        tool_call_id=call_id,
                        is_error=is_error)

            tool_msg = {}
            tool_msg['role'] = 'tool'
            tool_msg['tool_call_id'] = call_id
            tool_msg['content'] = result
            messages.append(tool_msg)

            mutated_ctx = HookContext(event=HookEvent.MESSAGES_MUTATED,
                                      messages=messages,
                                      model=current_model(model),
                                      config=config,
                                      ui=ui,
                                      data=_merge_data(hooks_data, name=name, id=call_id))
            hooks.fire(HookEvent.MESSAGES_MUTATED, mutated_ctx)

            after_ctx = HookContext(event=HookEvent.AFTER_TOOL_CALL,
                                    messages=messages,
                                    model=current_model(model),
                                    config=config,
                                    ui=ui,
                                    usage=usage,
                                    tool_call=tool_call,
                                    content=result,
                                    data=_merge_data(hooks_data))
            hooks.fire(HookEvent.AFTER_TOOL_CALL, after_ctx)
    finally:
        reset_ui(ui_token)
        reset_gate(token)


def _finish(messages, model, hooks, config, ui, usage, hooks_data, content, reasoning):
    """the final-answer path, shared by a plain answer and a hook's finish: let
    on_final_response hooks rewrite `content`, append it to the transcript,
    fire after_run, and return it."""
    final_ctx = HookContext(event=HookEvent.ON_FINAL_RESPONSE,
                            messages=messages,
                            model=current_model(model),
                            config=config,
                            ui=ui,
                            usage=usage,
                            content=content,
                            data=_merge_data(hooks_data))
    final = hooks.fire(HookEvent.ON_FINAL_RESPONSE, final_ctx)
    if final.content is not None:
        content = final.content

    assistant_msg = {}
    assistant_msg['role'] = 'assistant'
    assistant_msg['content'] = content
    if reasoning:
        assistant_msg['_reasoning'] = reasoning
    messages.append(assistant_msg)

    run_ctx = HookContext(event=HookEvent.AFTER_RUN,
                          messages=messages,
                          model=current_model(model),
                          config=config,
                          ui=ui,
                          usage=usage,
                          content=content,
                          data=_merge_data(hooks_data))
    hooks.fire(HookEvent.AFTER_RUN, run_ctx)
    return content


def call_llm(messages,
             model,
             api,
             *,
             tools=None,
             tools_dispatch=None,
             hooks=None,
             ui=None,
             interrupt=None,
             steer=None,
             system_prompt=None,
             max_steps=None,
             reasoning_effort=None,
             temperature=None,
             stream=True,
             config=None,
             hooks_data=None):
    """The agentic loop. See the module docstring for the consumer contract.

    messages   - the live conversation; mutated in place as the loop runs.
    model      - a model id, or a callable returning one. never copied: every
                 consumer (the api call, each hook context, the run gate)
                 resolves it at its own moment, so a switch made anywhere
                 mid-run - a hook, a command, another thread - is seen by
                 the very next read.
    api        - a cai.api.OpenAiApi (or anything with the same .chat).
    tools      - JSON tool schemas sent to the model (None disables tools), or
                 a callable returning them - like `model`, resolved before
                 every call and never copied, so a hook that changes the
                 agent's tool selection is seen by the next call.
    tools_dispatch - callable(name, args_dict) -> result, runs one tool.
    system_prompt - the system text, or a callable returning it - resolved
                 before every call like `model` and `tools`, so a hook that
                 changes the agent's base prompt or skills is seen by the
                 next call.
    hooks      - a HooksRegistry, or None for no hooks.
    ui         - a UI for hooks to prompt the human, or None for NULL_UI.
    interrupt  - a threading.Event; when set the loop winds down at the next
                 safe boundary and returns the partial text. None = no kill.
    steer      - callable() -> list of pending steers, each a text or a
                 (text, origin) pair (see cai.origin); drained at each
                 turn boundary and folded in as user turns. a would-be final
                 answer with steers pending is not final: they fold in and the
                 loop re-enters, so a steer lands at the closest boundary
                 instead of waiting for the next run. None = no steering.
    Returns the final assistant text (as the generator's return value).

    a model call that fails for good raises cai.api.ApiError (the transient
    cases are retried first, each wait announced by a RETRY event). the failed turn appends nothing, so
    `messages` is left at its pre-turn state and a resubmit is clean - only
    steering texts already folded in (real user turns) remain."""
    hooks = _as_registry(hooks)
    if ui is None:
        ui = NULL_UI

    content = ""
    usage = None
    turn = 0
    while True:
        turn += 1
        if max_steps is not None and turn > max_steps:
            raise MaxStepsReached(max_steps)
        if _interrupted(interrupt):
            # killed between turns (or before the first one): stop before the
            # next model call and hand back whatever we have so far.
            return content

        if steer is not None:
            for entry in steer():
                yield _fold_steered(messages, entry)

        # before_turn: the observer's chance ahead of every model call - route
        # the model (agent.set_model), shrink the conversation - with the last
        # turn's usage (None on the first).
        before_ctx = HookContext(event=HookEvent.BEFORE_TURN,
                                 messages=messages,
                                 model=current_model(model),
                                 config=config,
                                 ui=ui,
                                 usage=usage,
                                 data=_merge_data(hooks_data))
        hooks.fire(HookEvent.BEFORE_TURN, before_ctx)

        # the model call wants the system prompt at index 0, but the caller's
        # `messages` must stay system-free and be the live append target for
        # tool turns. prepend the system into a throwaway per-call list.
        call_messages = messages
        prompt = current_system_prompt(system_prompt)
        if prompt:
            call_messages = [{"role": "system", "content": prompt}]
            call_messages.extend(messages)

        content, reasoning, tool_calls, usage = yield from _turn(api,
                                                                 call_messages,
                                                                 model,
                                                                 tools,
                                                                 "auto",
                                                                 reasoning_effort,
                                                                 temperature,
                                                                 stream,
                                                                 interrupt,
                                                                 messages,
                                                                 hooks,
                                                                 config,
                                                                 ui,
                                                                 hooks_data)

        if usage:
            yield Event(type=EventType.USAGE, usage=dict(usage))

        if _interrupted(interrupt):
            # killed during the turn (a partial stream, or right after it):
            # return the partial text without the final-answer / tool handling.
            return content

        calls = _normalize_tool_calls(tool_calls or [])

        if not calls:
            # no usable tool call: either a plain answer, or the model sent only
            # malformed calls that normalization dropped. before treating the
            # turn as final, drain the steer queue one last time: a steer that
            # landed while this answer streamed would otherwise sit queued until
            # the next run (arriving after that run's prompt - reversed order).
            # a pending steer means the answer is not final: append it, fold the
            # steered texts in as user turns, and re-enter the loop. best
            # effort - a steer pushed after this drain waits for the next run.
            if steer is not None:
                steered = steer()
                if steered:
                    assistant_msg = {}
                    assistant_msg['role'] = 'assistant'
                    assistant_msg['content'] = content
                    if reasoning:
                        assistant_msg['_reasoning'] = reasoning
                    messages.append(assistant_msg)
                    for entry in steered:
                        yield _fold_steered(messages, entry)
                    continue
            return _finish(messages, model, hooks, config, ui, usage, hooks_data,
                           content, reasoning)

        yield from _handle_tool_calls(calls,
                                      messages,
                                      content,
                                      reasoning,
                                      tools_dispatch,
                                      hooks,
                                      model,
                                      config,
                                      ui,
                                      hooks_data,
                                      usage)

        turn_ctx = HookContext(event=HookEvent.AFTER_TURN,
                               messages=messages,
                               model=current_model(model),
                               config=config,
                               ui=ui,
                               usage=usage,
                               data=_merge_data(hooks_data))
        after_turn = hooks.fire(HookEvent.AFTER_TURN, turn_ctx)
        if after_turn.stop:
            # a hook ended the run: its content is the answer, no further model
            # call - through the same final path a model's own answer takes.
            final_text = after_turn.content
            if final_text is None: final_text = ""
            return _finish(messages, model, hooks, config, ui, usage, hooks_data,
                           final_text, None)
