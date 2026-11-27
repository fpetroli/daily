"""The code's check of the model's call: the conversations of the production reports, with the
calls the model really wrote, and the cases the check must leave alone."""

from daily.agent.parser import Exchange
from daily.agent.repair import Conversation, LastEvent, repair
from daily.agent.schemas import parse_tool_call

from .conftest import TODAY, TOMORROW, add_event, say


def fixed(call: dict, message: str, **context) -> dict:
    result = repair(parse_tool_call(call), Conversation(message=message, **context))
    return result.model_dump(exclude_none=True)


def titles_on(repos, day):
    return [(e.title, e.start[11:], e.end[11:]) for e in repos.schedule.events_for_date(day)]


# --- titles ----------------------------------------------------------------------------


def test_a_misspelled_title_goes_back_to_the_word_of_the_message():
    call = {"tool": "add_event", "title": "spasa", "time": "19:30"}

    assert fixed(call, "Add spesa at 19e30")["title"] == "spesa"


def test_every_title_field_is_checked():
    call = {
        "tool": "add_event_relative", "title": "docchia", "anchor_description": "spasa",
        "position": "after",
    }  # fmt: skip

    result = fixed(call, "Add doccia after spesa")

    assert (result["title"], result["anchor_description"]) == ("doccia", "spesa")


def test_the_reference_of_a_move_is_checked():
    call = {
        "tool": "update_event", "event_description": "dinner",
        "new_anchor_description": "docchia", "new_position": "after",
    }  # fmt: skip

    assert fixed(call, "Move dinner after doccia")["new_anchor_description"] == "doccia"


def test_invented_words_of_a_title_are_dropped():
    call = {
        "tool": "add_event_rule", "trigger_title": "travel to the USA",
        "typical_duration_hours": 3, "typical_duration_minutes": 30,
    }  # fmt: skip

    result = fixed(call, "Usually travel l'asta 3h and 30min")

    assert result["trigger_title"] == "travel"


def test_a_title_of_the_message_stays_as_written():
    call = {"tool": "add_event", "title": "Dentist", "time": "10:00"}

    assert fixed(call, "add the dentist at 10")["title"] == "Dentist"


def test_a_title_from_an_earlier_reply_stays():
    call = {"tool": "add_event", "title": "yoga", "time": "18:00"}
    history = (Exchange("add yoga", 'What time do you want "yoga"?'),)

    assert fixed(call, "at 6 pm", history=history)["title"] == "yoga"


def test_a_title_found_nowhere_stays():
    call = {"tool": "add_event", "title": "dinner", "time": "20:00"}

    assert fixed(call, "add cena at 20")["title"] == "dinner"


# --- end time --------------------------------------------------------------------------


def test_an_end_the_message_does_not_say_is_dropped():
    call = {"tool": "add_event", "title": "doccia", "time": "18:30", "end_time": "18:45"}

    assert "end_time" not in fixed(call, "Add doccia at 18e30")


def test_an_end_or_a_duration_in_the_message_keeps_the_end():
    call = {"tool": "add_event", "title": "gym", "time": "18:00", "end_time": "19:00"}

    for message in ("add gym from 18 to 19", "add gym 18-19", "add gym at 18 for an hour"):
        assert fixed(call, message)["end_time"] == "19:00"


def test_an_end_proposed_by_the_question_is_kept():
    call = {"tool": "add_event", "title": "shower", "time": "19:00", "end_time": "19:15"}
    question = 'Shall I also add "shower" tomorrow from 19:00 to 19:15?'

    assert fixed(call, "yes", question=question)["end_time"] == "19:15"


# --- position of a rule ---------------------------------------------------------------


def test_a_usual_duration_loses_a_position_the_message_does_not_say():
    call = {
        "tool": "add_event_rule", "trigger_title": "travel to the airport", "position": "after",
        "offset_hours": 3, "offset_minutes": 30, "typical_duration_hours": 3,
        "typical_duration_minutes": 30,
    }  # fmt: skip

    assert fixed(call, "Usually travel l'asta 3h and 30min") == {
        "tool": "add_event_rule", "trigger_title": "travel", "typical_duration_hours": 3,
        "typical_duration_minutes": 30,
    }  # fmt: skip


def test_a_position_the_message_says_stays():
    call = {
        "tool": "add_event_rule", "trigger_title": "stretching", "related_title": "gym",
        "position": "after", "typical_duration_minutes": 10,
    }  # fmt: skip

    assert fixed(call, "stretching always after gym for 10 min")["position"] == "after"


def test_a_rule_with_only_a_position_is_left_to_the_model():
    call = {
        "tool": "add_event_rule", "trigger_title": "stretching", "related_title": "gym",
        "position": "after",
    }  # fmt: skip

    assert fixed(call, "stretching always goes near gym")["position"] == "after"


# --- answers ---------------------------------------------------------------------------


def test_an_answer_keeps_the_duration_of_the_request_it_completes():
    pending = parse_tool_call({"tool": "add_event", "title": "dinner", "duration_minutes": 30})
    call = {
        "tool": "add_event_relative", "title": "dinner", "anchor_description": "travel",
        "position": "after",
    }  # fmt: skip

    result = fixed(call, "After travel", pending=pending)

    assert result["duration_minutes"] == 30


def test_an_answer_does_not_override_its_own_values():
    pending = parse_tool_call({"tool": "add_event", "title": "dinner", "duration_minutes": 30})
    call = {"tool": "add_event", "title": "dinner", "time": "20:00", "duration_hours": 1}

    result = fixed(call, "at 20 for 1 hour", pending=pending)

    assert (result.get("duration_hours"), result.get("duration_minutes")) == (1, None)


def test_a_request_about_another_event_takes_nothing():
    pending = parse_tool_call({"tool": "add_event", "title": "dinner", "duration_minutes": 30})
    call = {"tool": "add_event", "title": "gym", "time": "18:00"}

    assert "duration_minutes" not in fixed(call, "add gym at 18", pending=pending)


# --- "after" with no event -------------------------------------------------------------

SVEGLIA = LastEvent("sveglia", TOMORROW, "07:30")


def test_after_alone_is_placed_after_the_last_event():
    call = {
        "tool": "add_event_relative", "title": "breakfast", "anchor_description": "breakfast",
        "position": "after",
    }  # fmt: skip

    result = fixed(call, "After add breakfast", last_event=SVEGLIA)

    assert result == {
        "tool": "add_event_relative", "title": "breakfast", "anchor_description": "sveglia",
        "anchor_time": "07:30", "date": TOMORROW, "position": "after",
    }  # fmt: skip


def test_every_way_the_model_read_it_gives_the_same_call():
    calls = [
        {"tool": "add_event_relative", "title": "lettura",
         "anchor_description": "after add lettura"},
        {"tool": "add_event_relative", "title": "lettura"},
        {"tool": "add_event", "title": "lettura"},
    ]  # fmt: skip
    for message in ("After add lettura", "Add lettura after", "Them add lettura"):
        for call in calls:
            result = fixed(call, message, last_event=SVEGLIA)
            assert (result["anchor_description"], result["position"]) == ("sveglia", "after")


def test_a_duration_in_words_is_not_an_event():
    call = {"tool": "add_event_relative", "title": "tea", "position": "after"}

    result = fixed(call, "Add tea next for twenty minutes", last_event=SVEGLIA)

    assert result["anchor_description"] == "sveglia"


def test_before_alone_is_placed_before_the_last_event():
    call = {"tool": "add_event", "title": "nanne"}

    assert fixed(call, "Befor add nanne", last_event=SVEGLIA)["position"] == "before"


def test_a_message_naming_another_event_is_left_to_the_model():
    call = {"tool": "add_event", "title": "nanne", "anchor_time": "21:30", "with_gap": False}

    assert fixed(call, "After dinner add nanne", last_event=SVEGLIA)["tool"] == "add_event"


def test_after_with_a_time_is_left_to_the_model():
    call = {"tool": "add_event", "title": "lettura", "time": "21:00"}

    assert fixed(call, "then add lettura at 21", last_event=SVEGLIA)["tool"] == "add_event"


def test_without_a_last_event_nothing_changes():
    call = {"tool": "add_event", "title": "lettura"}

    assert fixed(call, "After add lettura") == call


# --- in the turn -----------------------------------------------------------------------


async def test_after_add_places_the_event_after_the_one_just_added(repos, parser, turn):
    repos.event_defaults.upsert("breakfast", typical_duration_minutes=30)
    parser.then(
        {"tool": "add_event", "title": "sveglia", "date": TOMORROW, "time": "07:30",
         "duration_minutes": 5},
        {"tool": "add_event_relative", "title": "breakfast", "anchor_description": "breakfast",
         "position": "after"},
    )  # fmt: skip

    await say(turn, "Add sveglia tomorrow at 7e30 for 5 min")
    result = await say(turn, "After add breakfast")

    assert result.reply.text == "Done: breakfast tomorrow from 07:35 to 08:05."


async def test_the_last_event_is_forgotten_after_the_history_window(repos, parser, turn):
    parser.then(
        {"tool": "add_event", "title": "gym", "time": "18:00", "duration_minutes": 60},
        {"tool": "get_schedule"},
        {"tool": "get_schedule"},
        {"tool": "get_schedule"},
        {"tool": "add_event", "title": "shower"},
    )
    for message in ("add gym at 18 for an hour", "today?", "today?", "today?"):
        await say(turn, message)

    result = await say(turn, "then add shower")

    assert result.execution.call.tool == "add_event"


async def test_an_answer_keeps_the_duration_said_before(repos, parser, turn):
    add_event(repos, "travel", f"{TODAY}T18:00", f"{TODAY}T21:30")
    parser.then(
        {"tool": "add_event", "title": "dinner", "duration_minutes": 30},
        {"tool": "add_event_relative", "title": "dinner", "anchor_description": "travel",
         "position": "after"},
    )  # fmt: skip

    question = await say(turn, "Add dinner 30 minutes")
    result = await say(turn, "After travel")

    assert question.reply.expects_reply
    assert result.reply.text == "Done: dinner today from 21:30 to 22:00."


async def test_an_end_alone_with_the_usual_duration_creates_the_event(repos, parser, turn):
    repos.event_defaults.upsert("nanne", typical_duration_minutes=30)
    parser.then(
        {"tool": "add_event", "title": "nanne"},
        {"tool": "add_event", "title": "nanne", "end_time": "21:00"},
    )

    await say(turn, "add nanne")
    await say(turn, "Ends at 21")

    assert titles_on(repos, TODAY) == [("nanne", "20:30", "21:00")]
