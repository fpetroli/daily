"""The code's check of the model's tool call against the conversation, before executing it.

The model reads the message; the code checks what it read against what was really written,
and fixes the slips it can fix without guessing:

- a title that is not in the conversation is brought back to the words the user wrote
  ("spasa" → "spesa", "travel to the USA" → "travel");
- an end time with no end in the message is dropped (copied from an earlier reply);
- the answer to a question keeps the values of the request it completes, if the model lost
  them ("add dinner 30 minutes" → "after travel" still lasts 30 minutes);
- "after" or "before" with no event named ("after add breakfast") is placed next to the last
  event added or moved in the conversation.
"""

import difflib
import re
from dataclasses import dataclass

from daily.agent.parser import Exchange
from daily.agent.schemas import AddEventCall, AddEventRelativeCall, AddEventRuleCall, ToolCall

_TITLE_FIELDS = (
    "title", "event_description", "anchor_description", "trigger_title", "related_title",
    "new_title", "new_anchor_description",
)  # fmt: skip
# How close a written word must be to a word of the message to be a typo of it.
_SIMILAR = 0.75
# An end or a duration said in the message: "to 19", "until 7", "ends at 9", "for an hour".
_END_WORDS = re.compile(
    r"\b(to|until|till|til|ends?|ending|finish\w*|between|for|last\w*|hours?|min\w*)\b"
    r"|\dh|[-–→]"
)
_AFTER = frozenset({"after", "afterwards", "aftr", "then", "them", "next"})
_BEFORE = frozenset({"before", "befor", "bfore", "beforehand"})
_FILLER = frozenset({
    "add", "put", "also", "and", "it", "please", "the", "a", "an", "today", "tomorrow", "at",
    "for", "min", "mins", "minute", "minutes", "hour", "hours", "h", "lasts", "lasting",
    # durations in words: "for twenty minutes", "an hour and a half"
    "of", "half", "quarter", "quarters", "one", "two", "three", "four", "five", "six", "ten",
    "fifteen", "twenty", "thirty", "forty", "fifty", "sixty", "ninety",
})  # fmt: skip


@dataclass(frozen=True, slots=True)
class LastEvent:
    """The last event added or moved in the conversation: the one "after" alone refers to."""

    title: str
    date: str | None = None  # None: the day the turn was on, today
    time: str | None = None


@dataclass(frozen=True, slots=True)
class Conversation:
    """What the model's call is checked against.

    `question` is the text of the last reply when it waited for an answer, and `pending` the
    call that reply asked about."""

    message: str
    history: tuple[Exchange, ...] = ()
    question: str | None = None
    pending: ToolCall | None = None
    last_event: LastEvent | None = None


def repair(call: ToolCall, conversation: Conversation) -> ToolCall:
    call = _said_titles(call, conversation)
    call = _said_end(call, conversation)
    call = _said_position(call, conversation)
    call = _completed_from_pending(call, conversation)
    return _implicit_anchor(call, conversation)


def normalize(text: str) -> str:
    """Lower case, no punctuation, single spaces: "Add Spesa!" equals "add spesa"."""
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


# --- titles ----------------------------------------------------------------------------


def _said_titles(call: ToolCall, conversation: Conversation) -> ToolCall:
    message = normalize(conversation.message)
    history = normalize(" ".join(f"{e.user} {e.reply}" for e in conversation.history))
    update = {}
    for field in _TITLE_FIELDS:
        value = getattr(call, field, None)
        if isinstance(value, str):
            said = _said_title(value, message, history)
            if said != value:
                update[field] = said
    return call.model_copy(update=update) if update else call


def _said_title(value: str, message: str, history: str) -> str:
    """The title as the user wrote it. In order: as it is, if the message contains it; every
    word brought back to a word of the message; as it is, if an earlier exchange contains it;
    only the words found in the conversation. With none found, it stays as it is."""
    title = normalize(value)
    if not title or title in message:
        return value
    words = message.split()
    fixed = [_closest(word, words) for word in title.split()]
    if all(fixed):
        return " ".join(fixed)  # type: ignore[arg-type]
    if title in history:
        return value
    kept = [_closest(word, words + history.split()) for word in title.split()]
    return " ".join(word for word in kept if word) or value


def _closest(word: str, words: list[str]) -> str | None:
    if word in words:
        return word
    found = difflib.get_close_matches(word, words, n=1, cutoff=_SIMILAR)
    return found[0] if found else None


# --- end time --------------------------------------------------------------------------


def _said_end(call: ToolCall, conversation: Conversation) -> ToolCall:
    """An end time is kept only if the message, or the question it answers, says an end or a
    duration ("to", "until", "for an hour"): "add the shower at 18:30" has none, whatever
    came before."""
    if not isinstance(call, AddEventCall) or call.end_time is None:
        return call
    text = f"{conversation.message} {conversation.question or ''}".lower()
    if _END_WORDS.search(text):
        return call
    return call.model_copy(update={"end_time": None})


# --- position of a rule ---------------------------------------------------------------

_RULE_PLACE = ("position", "offset_hours", "offset_minutes", "gap_hours", "gap_minutes")


def _said_position(call: ToolCall, conversation: Conversation) -> ToolCall:
    """A usual time or duration with a position the message never says: "usually travel
    lasts 3h and 30min" is a duration, not a gap after travel. Without a usual value left the
    call is left to the model."""
    if not isinstance(call, AddEventRuleCall) or call.position is None:
        return call
    usual = (
        call.typical_start, call.typical_end, call.typical_duration_hours,
        call.typical_duration_minutes,
    )  # fmt: skip
    if all(value is None for value in usual):
        return call
    words = normalize(f"{conversation.message} {conversation.question or ''}").split()
    if (_AFTER | _BEFORE).intersection(words):
        return call
    return call.model_copy(update=dict.fromkeys(_RULE_PLACE))


# --- answers ---------------------------------------------------------------------------

_ADD_CALLS = (AddEventCall, AddEventRelativeCall)


def _completed_from_pending(call: ToolCall, conversation: Conversation) -> ToolCall:
    """An answer completes the request it was asked about: the values of that request the
    model left out are taken back, never over a value of the answer."""
    pending = conversation.pending
    if not isinstance(call, _ADD_CALLS) or not isinstance(pending, _ADD_CALLS):
        return call
    if call.title is None or pending.title is None:
        return call
    if normalize(call.title) != normalize(pending.title):
        return call
    update: dict[str, object] = {}
    if call.date is None and pending.date is not None:
        update["date"] = pending.date
    has_end = isinstance(call, AddEventCall) and call.end_time is not None
    if call.duration_hours is None and call.duration_minutes is None and not has_end:
        update["duration_hours"] = pending.duration_hours
        update["duration_minutes"] = pending.duration_minutes
    if isinstance(call, AddEventCall) and isinstance(pending, AddEventCall):
        if call.time is None and call.anchor_time is None:
            update["time"] = pending.time
        if call.end_time is None and "duration_minutes" in update:
            update["end_time"] = pending.end_time
    if isinstance(call, AddEventRelativeCall) and isinstance(pending, AddEventRelativeCall):
        for field in ("anchor_description", "anchor_time", "position"):
            if getattr(call, field) is None:
                update[field] = getattr(pending, field)
    update = {key: value for key, value in update.items() if value is not None}
    return call.model_copy(update=update) if update else call


# --- "after" with no event -------------------------------------------------------------


def _implicit_anchor(call: ToolCall, conversation: Conversation) -> ToolCall:
    """ "After add breakfast", "add dinner after", "then add reading": the message says after
    or before but names no other event, so the reference is the last event of the
    conversation. A message naming another event ("after dinner add the nap") is left to the
    model."""
    last = conversation.last_event
    if last is None or not isinstance(call, _ADD_CALLS) or call.title is None:
        return call
    words = normalize(conversation.message).split()
    if _AFTER.intersection(words):
        position = "after"
    elif _BEFORE.intersection(words):
        position = "before"
    else:
        return call
    known = _AFTER | _BEFORE | _FILLER | set(normalize(call.title).split())
    if any(word not in known and not any(c.isdigit() for c in word) for word in words):
        return call
    if isinstance(call, AddEventCall):
        if call.time is not None or call.end_time is not None:
            return call
    elif call.anchor_description is not None:
        if not set(normalize(call.anchor_description).split()) <= known:
            return call
    if normalize(last.title) == normalize(call.title):
        return call
    offset = (
        (call.offset_hours, call.offset_minutes)
        if isinstance(call, AddEventRelativeCall)
        else (None, None)
    )
    return AddEventRelativeCall(
        tool="add_event_relative",
        title=call.title,
        anchor_description=last.title,
        anchor_time=last.time,
        date=last.date,
        position=position,
        offset_hours=offset[0],
        offset_minutes=offset[1],
        duration_hours=call.duration_hours,
        duration_minutes=call.duration_minutes,
    )
