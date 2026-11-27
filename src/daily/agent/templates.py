"""The reply messages: fixed, never written by the model.

Every outcome has a template. Messages are **self-contained**: they quote title, day and time
of everything the user can confirm, because the model interprets the answer ("yes", "the
second one", "at 6 pm") by reading the recent history (up to 3 exchanges; still, a
well-written question must not rely on more than one step). Proposals have the Yes/No quick
replies, and `expects_reply` tells the workflow whether the last reply is waiting for an
answer from the user (used for "no action" after a "no"). `choices` are what some buttons do
without the model: a habit proposal's Yes and No, the choice among rules to remove.

It never raises: an outcome it does not know becomes a generic message.
"""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from daily.agent.execute import in_minutes, typical_duration
from daily.agent.parser import ParseFailure
from daily.agent.prompts import WEEKDAYS
from daily.agent.results import (
    Choice,
    Executed,
    ExecutionError,
    FreeSlotsView,
    HabitDismissed,
    MissingField,
    NoAction,
    ParseFailed,
    ScheduleView,
)
from daily.agent.schemas import (
    AddEventCall,
    AddEventRelativeCall,
    AddEventRuleCall,
    CheckOverlapCall,
    DismissHabitCall,
    NoActionCall,
    RemoveEventCall,
    UpdateEventCall,
)
from daily.domain.models import EventDefault, EventRule, ScheduleEvent
from daily.domain.timeutil import (
    add_minutes_to_iso,
    combine_date_and_time,
    minutes_between_iso,
    time_of_day_from_iso,
)
from daily.services.habits import (
    EventPatternProposal,
    GapPatternProposal,
    HabitProposal,
    SequencePatternProposal,
)
from daily.services.relative import AnchorAmbiguous, AnchorNotFound, RelativeNeedsInfo
from daily.services.rules import (
    GAP_TITLE,
    AddEventRuleInvalidFormat,
    AddEventRuleNeedsInfo,
    AddEventRuleNeedsPosition,
    AddEventRuleSuccess,
    RemoveEventRuleAmbiguous,
    RemoveEventRuleNotFound,
    RemoveEventRuleSuccess,
    RuleTarget,
    SavedGap,
    UsualTimes,
)
from daily.services.schedule import (
    EventAlreadyThere,
    EventAmbiguous,
    EventCreated,
    EventNotFound,
    EventRemoved,
    EventUpdated,
    InsufficientInfo,
    InvalidRange,
    NeedsAnchorConfirmation,
    NeedsAnchorDuration,
    NeedsDurationConfirmation,
    NeedsGapConfirmation,
)
from daily.services.types import CheckOverlapResult, EventInfo, ScheduleEntry
from daily.services.undo import Undone

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
YES_NO = ("Yes", "No")
BEFORE_AFTER = ("Before", "After")

GENERIC = "Done."
NOT_UNDERSTOOD = (
    "I didn't understand what to do. I can add, move or delete events, tell you what is on your "
    "schedule and find free slots."
)
ACKNOWLEDGED = (
    "Ok, I changed nothing. If you meant something else, write the whole request, for example "
    '"move the gym tomorrow 30 minutes earlier".'
)
REPHRASE = "I didn't understand, can you rephrase?"
MODEL_DOWN = "The model is not answering: try again shortly."
WENT_WRONG = "Something went wrong: try again."
NOTHING_TO_UNDO = "There is nothing to undo."
BAND_PHRASES = {
    "morning": "in the morning",
    "afternoon": "in the afternoon",
    "evening": "in the evening",
    "night": "at night",
}


@dataclass(frozen=True, slots=True)
class Styled:
    """A stretch of a reply's text in bold or struck through, `start` and `end` as string
    indices. The text reads the same without it: each channel renders it its own way (Telegram
    as a message entity) or ignores it, and the model's history keeps only the text."""

    style: Literal["bold", "strikethrough"]
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Reply:
    """The reply of a turn. `quick_replies` are the texts sent as the user's answer when
    tapped; when `choices` is not empty it goes with them, one per quick reply, and a tapped
    quick reply with a choice runs that choice instead of being read by the model."""

    text: str
    quick_replies: tuple[str, ...] = ()
    expects_reply: bool = False
    styles: tuple[Styled, ...] = ()
    choices: tuple[Choice | None, ...] = ()


def render(execution: object, now: datetime) -> Reply:
    """The message for an outcome. Never an exception: when in doubt, a generic message."""
    try:
        return _render(execution, now.date())
    except Exception:  # a broken template must not stop the turn
        return Reply(GENERIC)


# --- formatting ------------------------------------------------------------------------


def _q(title: str) -> str:
    return f'"{title}"'


def _name(title: str | None, fallback: str = "the event") -> str:
    """The quoted title, or a plain fallback when the title is unknown."""
    return _q(title) if title else fallback


def _date_of(iso: str) -> date:
    return date.fromisoformat(iso.split("T")[0])


def _time_of(iso: str) -> str:
    return iso.split("T")[1]


def _end_of(start: str, end: str) -> str:
    """The end time; midnight of the next day is written 24:00."""
    if _date_of(end) > _date_of(start) and _time_of(end) == "00:00":
        return "24:00"
    return _time_of(end)


def _span(start: str, end: str) -> str:
    return f"from {_time_of(start)} to {_end_of(start, end)}"


def _range(start: str, end: str) -> str:
    return f"{_time_of(start)}-{_end_of(start, end)}"


def day_label(day: date | str, today: date) -> str:
    """The label: "today", "tomorrow", "the day after tomorrow", "yesterday" or
    "Monday, September 28" (with the year if it is not the current one)."""
    target = date.fromisoformat(day) if isinstance(day, str) else day
    relative = {0: "today", 1: "tomorrow", 2: "the day after tomorrow", -1: "yesterday"}.get(
        (target - today).days
    )
    return relative or _calendar_date(target, today)


def _calendar_date(target: date, today: date) -> str:
    label = f"{WEEKDAYS[target.weekday()]}, {MONTHS[target.month - 1]} {target.day}"
    return label if target.year == today.year else f"{label}, {target.year}"


def _on(day: date | str, today: date) -> str:
    """The day as a complement: "today", "on Monday, September 28"."""
    label = day_label(day, today)
    return label if label[:1].islower() else f"on {label}"


def _capfirst(text: str) -> str:
    return text[:1].upper() + text[1:]


def _titles(events: tuple[EventInfo, ...]) -> str:
    return ", ".join(f"{e.title} ({_range(e.start, e.end)})" for e in events)


def _numbered(events: tuple[EventInfo, ...]) -> str:
    return ", ".join(
        f"{i}) {e.title} ({_range(e.start, e.end)})" for i, e in enumerate(events, start=1)
    )


def _candidate_replies(events: tuple[EventInfo, ...]) -> tuple[str, ...]:
    """Each candidate is a quick reply that identifies it on its own (title and time)."""
    return tuple(f"{e.title} at {_time_of(e.start)}" for e in events)


# --- dispatcher ------------------------------------------------------------------------


def _render(execution: object, today: date) -> Reply:
    match execution:
        case Executed():
            return _with_habit(_render_outcome(execution, today), execution.habit)
        case MissingField():
            return _missing_field(execution)
        case NoAction(after_question=True):
            return Reply(ACKNOWLEDGED)
        case NoAction():
            return Reply(NOT_UNDERSTOOD)
        case ParseFailed(failure=ParseFailure(kind="invalid_output")):
            return Reply(REPHRASE)
        case ParseFailed():
            return Reply(MODEL_DOWN)
        case ExecutionError():
            return Reply(WENT_WRONG)
    return Reply(GENERIC)


def _with_habit(reply: Reply, habit: HabitProposal | None) -> Reply:
    """Appends a habit proposal: it is the only question of the reply."""
    if habit is None:
        return reply
    proposal = _habit(habit)
    return Reply(
        f"{reply.text} {proposal.text}",
        proposal.quick_replies,
        expects_reply=True,
        choices=proposal.choices,
    )


def _render_outcome(executed: Executed, today: date) -> Reply:
    call, outcome = executed.call, executed.outcome
    match outcome:
        case EventCreated():
            return _created(outcome, today)
        case EventAlreadyThere(title=title, start=start, end=end):
            return Reply(
                f"{_q(title)} is already in your schedule {_on(_date_of(start), today)} "
                f"{_span(start, end)}: I didn't add it again."
            )
        case InvalidRange():
            return Reply(
                "That time is not valid: the end must come after the start.", expects_reply=True
            )
        case InsufficientInfo(missing="start") if isinstance(call, AddEventCall):
            return Reply(f"What time do you want {_name(call.title)}?", expects_reply=True)
        case InsufficientInfo() if isinstance(call, AddEventCall):
            return Reply(f"How long does {_name(call.title)} last?", expects_reply=True)
        case InsufficientInfo():
            return Reply("I need the time (or the duration) to complete it.", expects_reply=True)
        case NeedsAnchorConfirmation(missing=missing):
            when = _on(_call_date(call, today), today)
            hint = (
                f" (it is usually at {missing.suggested_related_start})"
                if missing.suggested_related_start
                else ""
            )
            return Reply(
                f"I can't find {_q(missing.related_title)} in the schedule {when}: what time is "
                f"it, so I can place {_q(missing.trigger_title)} accordingly?{hint}",
                expects_reply=True,
            )
        case NeedsDurationConfirmation(missing=missing):
            return Reply(
                f"How long does {_q(missing.trigger_title)} usually last?", expects_reply=True
            )
        case NeedsAnchorDuration(needs=needs):
            return Reply(
                f"I don't know how long {_q(needs.anchor_title)} lasts, and I need it to place "
                f"{_q(needs.trigger_title)}. First add {needs.anchor_title} with a start and an "
                f'end (for example "{needs.anchor_title} from 18 to 19").'
            )
        case NeedsGapConfirmation(needs_confirmation=gap):
            return _gap_question(gap, today)
        case RelativeNeedsInfo():
            return Reply("I need to know relative to what, and for how long.", expects_reply=True)
        case AnchorNotFound():
            description = (
                call.anchor_description
                if isinstance(call, AddEventRelativeCall)
                else getattr(call, "new_anchor_description", None)
            )
            return Reply(
                f"I can't find any event {_q(description or '?')} in the schedule "
                f"{_on(_call_date(call, today), today)}.",
                expects_reply=True,
            )
        case AnchorAmbiguous(candidates=candidates):
            return _ambiguous(candidates, today)
        case EventNotFound():
            description = getattr(call, "event_description", None)
            what = _q(description) if description else f"at {getattr(call, 'event_time', '?')}"
            when = _on(getattr(call, "event_date", None) or today, today)
            return Reply(
                f"I can't find any event {what} in the schedule {when}.", expects_reply=True
            )
        case EventAmbiguous(candidates=candidates):
            return _ambiguous(candidates, today)
        case EventUpdated():
            return _updated(outcome, today)
        case EventRemoved():
            return _removed(outcome, today)
        case CheckOverlapResult():
            return _overlap(call, outcome, today)
        case ScheduleView():
            return _schedule_reply(outcome, today)
        case FreeSlotsView():
            return Reply(_free_slots_text(outcome, today))
        case AddEventRuleSuccess(gap=SavedGap() as gap):
            return Reply(_gap_added(gap.related_title, gap.position, gap.gap_minutes))
        case AddEventRuleSuccess() if isinstance(call, AddEventRuleCall):
            return Reply(_rule_added(call))
        case AddEventRuleNeedsPosition():
            return Reply(
                f"Does {_q(outcome.trigger_title)} go before or after {_q(outcome.related_title)}?",
                BEFORE_AFTER,
                expects_reply=True,
            )
        case AddEventRuleInvalidFormat():
            return Reply(
                "I didn't understand the time: write it as HH:MM, for example 18:30.",
                expects_reply=True,
            )
        case AddEventRuleNeedsInfo():
            return Reply(
                f"What do you want me to remember for {_q(outcome.trigger_title)}: a usual time, "
                "a duration or a rule relative to another event?",
                expects_reply=True,
            )
        case RemoveEventRuleSuccess(removed=removed):
            return Reply(f"Done: I removed {_target(removed)}.")
        case RemoveEventRuleNotFound():
            return Reply("I can't find any matching rule.")
        case RemoveEventRuleAmbiguous(candidates=candidates):
            listing = ", ".join(f"{i}) {_target(c)}" for i, c in enumerate(candidates, start=1))
            return Reply(
                f"I found several: {listing}. Which one do you want to remove?",
                tuple(_capfirst(_target(c)) for c in candidates),
                expects_reply=True,
                choices=candidates,
            )
        case HabitDismissed(proposal=None):
            return Reply("There was no suggestion to reject.")
        case HabitDismissed():
            return Reply("Ok, I won't suggest it again.")
    return Reply(GENERIC)


def _call_date(call: object, today: date) -> date | str:
    return getattr(call, "date", None) or getattr(call, "new_date", None) or today


# --- creation, change, deletion --------------------------------------------------------


def _created(outcome: EventCreated, today: date) -> Reply:
    text = (
        f"Done: {outcome.title} {day_label(_date_of(outcome.start), today)} "
        f"{_span(outcome.start, outcome.end)}."
    )
    if outcome.conflicts:
        text += f" Warning: it overlaps with {_titles(outcome.conflicts)}."
    if outcome.rule_proposals:
        proposal = outcome.rule_proposals[0]
        text += (
            f" Shall I also add {_q(proposal.trigger_title)} {_span(proposal.start, proposal.end)}?"
        )
        return Reply(text, YES_NO, expects_reply=True)
    return Reply(text)


def _updated(outcome: EventUpdated, today: date) -> Reply:
    moved = (outcome.start, outcome.end) != (outcome.original_start, outcome.original_end)
    if moved:
        text = (
            f"Done: I moved {_q(outcome.title)} to "
            f"{day_label(_date_of(outcome.start), today)} {_span(outcome.start, outcome.end)}."
        )
    else:
        text = f"Done: {_q(outcome.original_title)} is now called {_q(outcome.title)}."
    shift = minutes_between_iso(outcome.original_start, outcome.start)
    if outcome.cascade_candidates:
        if outcome.conflicts:
            text += f" Warning: it overlaps with {_titles(outcome.conflicts)}."
        candidate = outcome.cascade_candidates[0]
        span = _span(candidate.new_start, candidate.new_end)
        text += f" Shall I also move {_q(candidate.title)} {span}?"
        return Reply(text, YES_NO, expects_reply=True)
    if outcome.conflicts:
        text += f" Warning: it overlaps with {_titles(outcome.conflicts)}."
    neighbours = [c for c in outcome.conflicts if _touched(c, outcome)]
    if neighbours and shift:
        return _overlap_after_move(text, neighbours[0], shift)
    return Reply(text)


def _touched(other: EventInfo, outcome: EventUpdated) -> bool:
    """The event was right before or right after the moved one: they move as a block."""
    return other.end == outcome.original_start or other.start == outcome.original_end


def _overlap_after_move(text: str, other: EventInfo, shift: int) -> Reply:
    """A move that lands on the event next to it: move that one by the same time, delete it,
    or leave it. The buttons run without the model; a typed "yes" reads like the proposal of
    a cascade."""
    new_start, new_end = (
        add_minutes_to_iso(other.start, shift),
        add_minutes_to_iso(other.end, shift),
    )
    way = "earlier" if shift < 0 else "later"
    text += (
        f" Shall I also move {_q(other.title)} {_duration(abs(shift))} {way}, "
        f"{_span(new_start, new_end)}?"
    )
    found = {
        "event_description": other.title,
        "event_date": _date_of(other.start).isoformat(),
        "event_time": _time_of(other.start),
    }
    choices = (
        UpdateEventCall(tool="update_event", shift_minutes=shift, **found),
        RemoveEventCall(tool="remove_event", **found),
        NoActionCall(tool="none"),
    )
    labels = (f"Move {other.title}", f"Delete {other.title}", "Leave it")
    return Reply(text, labels, expects_reply=True, choices=choices)


def _removed(outcome: EventRemoved, today: date) -> Reply:
    text = (
        f"Done: I deleted {_q(outcome.removed_title)} "
        f"({day_label(_date_of(outcome.start), today)} {_range(outcome.start, outcome.end)})."
    )
    if outcome.cascade_candidates:
        candidate = outcome.cascade_candidates[0]
        span = _range(candidate.start, candidate.end)
        text += f" Shall I also delete {_q(candidate.title)} ({span})?"
        return Reply(text, YES_NO, expects_reply=True)
    return Reply(text)


def _ambiguous(candidates: tuple[EventInfo, ...], today: date) -> Reply:
    when = _on(_date_of(candidates[0].start), today)
    return Reply(
        f"I found several events {when}: {_numbered(candidates)}. Which one do you mean?",
        _candidate_replies(candidates),
        expects_reply=True,
    )


def _gap_question(gap, today: date) -> Reply:
    rule = gap.gaps[0]
    where = "After" if rule.position == "after" else "Before"
    when = _on(_date_of(gap.start_with_gap), today)
    return Reply(
        f"{where} {_q(gap.anchor_title)} there is usually a {rule.gap_minutes}-minute gap: "
        f"{_q(gap.trigger_title)} would be {when} at {_time_of(gap.start_with_gap)} with the "
        f"gap, at {_time_of(gap.start_without_gap)} without it. Shall I keep the gap?",
        YES_NO,
        expects_reply=True,
    )


def _overlap(call: object, outcome: CheckOverlapResult, today: date) -> Reply:
    assert isinstance(call, CheckOverlapCall)
    assert call.time is not None and call.end_time is not None
    day = call.date or today.isoformat()
    start, end = combine_date_and_time(day, call.time), combine_date_and_time(day, call.end_time)
    interval = f"{day_label(_date_of(start), today)} {_span(start, end)}"
    if outcome.overlap:
        return Reply(f"Yes: {interval} overlaps with {_titles(outcome.conflicts)}.")
    return Reply(f"No: {interval} you are free.")


# --- reads -----------------------------------------------------------------------------


def _prefix(day: str, band: object, today: date) -> str:
    label = _capfirst(day_label(day, today))
    return f"{label} {BAND_PHRASES[band.value]}" if band else label


class _StyledText:
    """A reply written piece by piece, each piece with its styles."""

    def __init__(self) -> None:
        self._text = ""
        self._styles: list[Styled] = []

    def add(self, piece: str, *styles: Literal["bold", "strikethrough"]) -> None:
        start = len(self._text)
        self._text += piece
        self._styles.extend(Styled(style, start, len(self._text)) for style in styles)

    def reply(self) -> Reply:
        return Reply(self._text, styles=tuple(self._styles))


def _schedule_reply(view: ScheduleView, today: date) -> Reply:
    """A header with the day, then one card per event: the title in bold, then start, end and
    duration; the events already over are struck through. A light line tells the free time
    between two events, struck through once the next event has begun; a whole day ends with
    how much time passes until the first event of the next day, and that event. Gaps run from
    the latest end so far: overlaps have none."""
    out = _StyledText()
    out.add(_day_header(view.date, view.time_band, today))
    if not view.entries:
        out.add("\n\nNothing planned.")
    latest_end = None
    for entry in view.entries:
        if latest_end is not None and (gap := minutes_between_iso(latest_end, entry.start)) > 0:
            out.add("\n\n┄┄ ")
            out.add(_duration(gap), *(("strikethrough",) if entry.started else ()))
            out.add(" ┄┄")
        _card(out, entry)
        latest_end = max(latest_end or entry.end, entry.end)
    if view.following is not None and latest_end is not None:
        gap = minutes_between_iso(latest_end, view.following.start)
        out.add(f"\n\n──── {_duration(gap)} ────" if gap > 0 else "\n\n────────────")
        out.add(f"\n\n{_day_header(_date_of(view.following.start).isoformat(), None, today)}")
        _card(out, view.following)
    return out.reply()


def _day_header(day: str, band: object, today: date) -> str:
    """The day, with its date after a relative one: "Today · Monday, September 21"."""
    header = _prefix(day, band, today)
    if day_label(day, today)[:1].islower():
        header += f" · {_calendar_date(date.fromisoformat(day), today)}"
    return header


def _card(out: _StyledText, entry: ScheduleEntry) -> None:
    over = ("strikethrough",) if entry.done else ()
    out.add("\n\n")
    out.add(entry.title, "bold", *over)
    out.add("\n")
    minutes = minutes_between_iso(entry.start, entry.end)
    out.add(
        f"{_time_of(entry.start)} → {_end_of(entry.start, entry.end)} · {_duration(minutes)}",
        *over,
    )


def _duration(minutes: int) -> str:
    """The duration as "45 min", "1 h" or "1 h 30 min"."""
    hours, rest = divmod(minutes, 60)
    if not hours:
        return f"{rest} min"
    return f"{hours} h {rest} min" if rest else f"{hours} h"


def _free_slots_text(view: FreeSlotsView, today: date) -> str:
    prefix = _prefix(view.date, view.time_band, today)
    if not view.slots:
        minimum = (
            f" of at least {view.min_duration_minutes} minutes" if view.min_duration_minutes else ""
        )
        return f"{prefix} I found no free slots{minimum}."
    listing = ", ".join(_range(s.start, s.end) for s in view.slots)
    return f"{prefix} you are free: {listing}."


# --- rules -----------------------------------------------------------------------------


def _rule_added(call: AddEventRuleCall) -> str:
    title = _q(call.trigger_title or "?")
    if call.related_title is None:
        return f"Done: {title} usually {_usual_time(call.typical_start, typical_duration(call))}."
    related = _q(call.related_title)
    gap = in_minutes(call.gap_hours, call.gap_minutes)
    if gap is not None:
        return _gap_added(call.related_title, call.position, gap)
    minutes = in_minutes(call.offset_hours, call.offset_minutes)
    if call.position == "after":
        offset = f", {minutes} minutes after" if minutes else ", right after"
        return f"Done: {title} always goes after {related}{offset}."
    offset = f", {minutes} minutes before" if minutes else ", right before"
    return f"Done: {title} always goes before {related}{offset}."


def _usual_time(start: str | None, duration: int | None) -> str:
    """A usual time as a range that can be checked at a glance: "goes from 09:00 to 18:00
    (9 h)", never "lasts 540 minutes"."""
    if start and duration:
        return f"goes {_usual_range(start, duration)}"
    if start:
        return f"starts at {start}"
    return f"lasts {_duration(duration or 0)}"


def _usual_range(start: str, duration: int) -> str:
    """ "from 09:00 to 18:00 (9 h)": the end is counted here, across midnight too."""
    end = add_minutes_to_iso(combine_date_and_time("2000-01-01", start), duration)
    return f"from {start} to {time_of_day_from_iso(end)} ({_duration(duration)})"


def _gap_added(related_title: str, position: str | None, gap_minutes: int) -> str:
    where = "after" if position == "after" else "before"
    return f"Done: {where} {_q(related_title)} I will always leave a {gap_minutes}-minute gap."


def _target(target: RuleTarget) -> str:
    """A rule or a usual time, as a thing that can be removed."""
    match target:
        case UsualTimes(title=title, field=field):
            what = {
                "typical_start": "the usual time",
                "typical_duration_minutes": "the usual duration",
            }.get(field or "", "the usual time and duration")
            return f"{what} of {_q(title)}"
        case EventRule() as rule:
            return f"the rule {_q(_rule_phrase(rule))}"
    raise AssertionError(f"Unhandled target: {target!r}")


def _rule_phrase(rule: EventRule) -> str:
    """A rule in a few words, as `/rules` writes it under its event."""
    where = "after" if rule.position == "after" else "before"
    if rule.is_gap:
        return f"{_duration(rule.gap_minutes or 0)} free {where} {rule.related_title}"
    if rule.offset_minutes:
        return f"{rule.trigger_title} {_duration(rule.offset_minutes)} {where} {rule.related_title}"
    return f"{rule.trigger_title} right {where} {rule.related_title}"


def rules_reply(rules: list[EventRule], defaults: list[EventDefault]) -> Reply:
    """What the schedule knows, one card per event in alphabetical order: its usual time and
    duration, the events that go right before or after it, the free time it keeps around."""
    cards: dict[str, tuple[str, list[str]]] = {}  # by title, case-insensitive like the rules

    def card(title: str) -> list[str]:
        return cards.setdefault(title.lower(), (title, []))[1]

    for default in defaults:
        usual = [f"at {default.typical_start}"] if default.typical_start else []
        if default.typical_duration_minutes:
            usual.append(_duration(default.typical_duration_minutes))
        if usual:
            card(default.title).append("usually " + " · ".join(usual))
    for rule in rules:
        where = "after" if rule.position == "after" else "before"
        if rule.is_gap:
            line = f"{_duration(rule.gap_minutes)} free {where}"
        elif rule.offset_minutes:
            line = f"{rule.trigger_title} {_duration(rule.offset_minutes)} {where}"
        else:
            line = f"{rule.trigger_title} right {where}"
        card(rule.related_title).append(line)
    if not cards:
        return Reply(
            "There are no rules yet. Teach me one by writing, for example: "
            '"the shower always goes after the gym".'
        )
    out = _StyledText()
    out.add("Rules and usual times")
    for key in sorted(cards):
        title, lines = cards[key]
        out.add("\n\n")
        out.add(title, "bold")
        out.add("".join(f"\n{line}" for line in lines))
    return out.reply()


# --- reminders -------------------------------------------------------------------------


def reminder_reply(events: list[ScheduleEvent], minutes: int) -> Reply:
    """The events about to start, two lines each with no empty line: the title in bold with
    how long until it starts, then start, end and duration as in the schedule."""
    left = f" in {minutes} minute" + ("" if minutes == 1 else "s")
    out = _StyledText()
    for index, event in enumerate(events):
        out.add("\n" if index else "")
        out.add(event.title, "bold")
        duration = _duration(minutes_between_iso(event.start, event.end))
        out.add(f"{left}\n{_time_of(event.start)} → {_end_of(event.start, event.end)} · {duration}")
    return out.reply()


_BAR_CELLS = 12


def countdown_reply(events: list[ScheduleEvent], now: datetime) -> Reply:
    """The events in progress, three lines each with no empty line: the title in bold with the
    time left, a bar of the time gone with its percentage, the end time. An event already over
    is one line: the title struck through, done and its end time."""
    now_iso = now.isoformat(timespec="minutes")
    out = _StyledText()
    for index, event in enumerate(events):
        out.add("\n" if index else "")
        if event.end <= now_iso:
            out.add(event.title, "bold", "strikethrough")
            out.add(f" · done at {_end_of(event.start, event.end)}")
            continue
        total = minutes_between_iso(event.start, event.end)
        gone = max(0, minutes_between_iso(event.start, now_iso))
        filled = round(_BAR_CELLS * gone / total)
        bar = "▓" * filled + "░" * (_BAR_CELLS - filled)
        out.add(event.title, "bold")
        out.add(f" · {_duration(total - gone)} left\n{bar} {gone * 100 // total}%")
        out.add(f"\nends at {_end_of(event.start, event.end)}")
    return out.reply()


# --- undo ------------------------------------------------------------------------------


def undone_text(undone: Undone | None, today: date) -> str:
    if undone is None:
        return NOTHING_TO_UNDO
    title = _q(undone.title)
    when = f"{_on(undone.start.split('T')[0], today)} {_span(undone.start, undone.end)}"
    if undone.kind == "add_event":
        return f"Undone: I deleted {title} {when}."
    return f"Undone: {title} is back {when}."


# --- habits ----------------------------------------------------------------------------


def _habit(habit: HabitProposal) -> Reply:
    match habit:
        case EventPatternProposal():
            return Reply(
                f"I noticed you often do {_q(habit.title)} "
                f"{_usual_range(habit.typical_start, habit.typical_duration_minutes)}: "
                "shall I save it as a usual time?",
                YES_NO,
                expects_reply=True,
                choices=_habit_choices(habit),
            )
        case SequencePatternProposal():
            gap = (
                "right after"
                if habit.offset_minutes == 0
                else f"{habit.offset_minutes} minutes after"
            )
            return Reply(
                f"You often add {_q(habit.trigger_title)} {gap} {_q(habit.related_title)}: "
                "shall I save it as a rule?",
                YES_NO,
                expects_reply=True,
                choices=_habit_choices(habit),
            )
        case GapPatternProposal():
            where = "after" if habit.position == "after" else "before"
            return Reply(
                f"You often leave about {habit.gap_minutes} minutes free {where} "
                f"{_q(habit.related_title)}: shall I save it as a rule?",
                YES_NO,
                expects_reply=True,
                choices=_habit_choices(habit),
            )
    raise AssertionError(f"Unhandled proposal: {habit!r}")


def _habit_choices(habit: HabitProposal) -> tuple[Choice, Choice]:
    """Yes saves the proposed rule as it is, No rejects the proposal: no model in between."""
    match habit:
        case EventPatternProposal():
            accept = AddEventRuleCall(
                tool="add_event_rule",
                trigger_title=habit.title,
                typical_start=habit.typical_start,
                typical_duration_minutes=habit.typical_duration_minutes,
            )
        case SequencePatternProposal():
            accept = AddEventRuleCall(
                tool="add_event_rule",
                trigger_title=habit.trigger_title,
                related_title=habit.related_title,
                position=habit.position,  # type: ignore[arg-type]
                offset_minutes=habit.offset_minutes or None,
            )
        case GapPatternProposal():
            accept = AddEventRuleCall(
                tool="add_event_rule",
                trigger_title=GAP_TITLE,
                related_title=habit.related_title,
                position=habit.position,  # type: ignore[arg-type]
                gap_minutes=habit.gap_minutes,
            )
    return accept, DismissHabitCall(tool="dismiss_habit")


# --- missing data ----------------------------------------------------------------------


def _missing_field(missing: MissingField) -> Reply:
    field, subject = missing.field, missing.subject
    match field:
        case "title":
            return Reply("What is the event called?", expects_reply=True)
        case "event_description":
            return Reply("Which event do you mean?", expects_reply=True)
        case "trigger_title":
            return Reply("Which event is it about?", expects_reply=True)
        case "time":
            return Reply("At what time?", expects_reply=True)
        case "end_time" | "typical_end":
            return Reply("Until what time?", expects_reply=True)
        case "typical_start":
            return Reply(f"At what time does {_name(subject)} usually start?", expects_reply=True)
        case "anchor_description":
            return Reply(
                f"Relative to which event do you want to place {_name(subject)}?",
                expects_reply=True,
            )
        case "position" | "new_position":
            return Reply(
                f"Does {_name(subject)} go before or after?",
                BEFORE_AFTER,
                expects_reply=True,
            )
        case "duration_minutes":
            return Reply(f"How long does {_name(subject)} last?", expects_reply=True)
        case "change":
            return Reply(
                f"What do you want to change about {_name(subject)}: the time, the duration or "
                "the name?",
                expects_reply=True,
            )
    return Reply("Can you give me more details?", expects_reply=True)
