"""the evaluation screen's files: swapped in whole, the words on a wrong chat, and never in a test's way."""

import json
import threading
import time

from hivemind_evals import screen


def test_a_file_is_swapped_in_whole_while_another_reads_it(tmp_path):
    path = tmp_path / screen.RESULTS
    assert screen.swap(path, {"n": 0})
    stop, broken, seen = threading.Event(), [], set()

    def reader():
        while not stop.is_set():
            try:
                with open(path, encoding="utf-8") as f:
                    seen.add(json.load(f)["n"])
            except (OSError, ValueError) as exc:
                broken.append(exc)

    t = threading.Thread(target=reader)
    t.start()
    try:
        assert all(screen.swap(path, {"n": n, "pad": "x" * 20000}) for n in range(1, 120))
    finally:
        stop.set()
        t.join()
    assert not [b for b in broken if isinstance(b, ValueError)]  # never half a file
    assert screen.read(path)["n"] == 119 and len(seen) > 1
    assert not list(tmp_path.glob("*.tmp-*"))


def test_a_swap_that_keeps_failing_gives_up_without_raising(tmp_path, monkeypatch):
    def refused(src, dst):
        raise PermissionError("held")

    monkeypatch.setattr(screen.os, "replace", refused)
    started = time.monotonic()
    assert screen.swap(tmp_path / screen.NOW, {"a": 1}, tries=5, wait_s=0.001) is False
    assert time.monotonic() - started < 2 and not list(tmp_path.iterdir())


def test_a_missing_or_cut_short_file_reads_as_none(tmp_path):
    assert screen.read(tmp_path / "none.json") is None
    (tmp_path / "cut.json").write_text('{"runs": [', encoding="utf-8")
    assert screen.read(tmp_path / "cut.json") is None


def checks(**failed):
    return {"grade": {"checks": {name: {"ok": False, "detail": detail} for name, detail in failed.items()}}}


def test_a_wrong_chat_is_told_by_its_most_serious_check_in_fixed_words():
    words = screen.wrong_words(checks(case="2 case(s) of item_missing_or_wrong",
                                      money="paid 3800 paise to source, case RESOLVED; owed 13300"))
    assert (words["group"], words["fall"]) == ("Another amount paid", "another amount")
    assert words["say"] == [["money", "The test expected ₹133 to be paid. ₹38 was paid."],
                            ["case", "It should have opened 1 case. It opened 2."]]


def test_a_detail_of_an_unknown_form_is_shown_as_it_was_saved():
    words = screen.wrong_words(checks(finished="the chat broke off at turn 3"))
    assert words["say"] == [["finished", "The check “finished” failed. What it saved: “the chat broke off at turn 3”."]]


def test_a_photo_not_read_is_said_only_when_the_finding_says_so():
    row = checks(signal="the photo read as damaged")
    assert "should have been read as damaged" in screen.wrong_words(row)["say"][0][1]
    row["cases"] = {"c1": {"findings": [{"type": "media.photo", "facts": {"read": "unread"}}]}}
    assert screen.wrong_words(row)["say"][0][1] == "The photo was not read: the AI that reads photos gave no answer."


def test_every_chat_has_a_plain_name():
    assert screen.title("s42/pair") == "Two problems in one message"
    assert screen.title("s43/delay/store_delay/FLT-0001") == "Late, because of the store"
    assert screen.title("s44/scope/legal") == "A legal complaint"
    assert screen.title("s45/never/heard") == "s45/never/heard"


def test_the_judges_marks_are_counted_from_the_chats_it_answered(tmp_path):
    judged = [{"empathy": "yes", "clarity": "yes", "why": ""}, {"empathy": "no", "clarity": "yes", "why": ""},
              {"error": "busy"}]
    (tmp_path / "evals-judge.json").write_text(json.dumps({"judged": judged}), encoding="utf-8")
    got = screen.measured(tmp_path)["tone"]
    assert (got["of"], got["empathy"], got["clarity"]) == (2, 1, 2)
    (tmp_path / "evals-judge.json").write_text(json.dumps({"judged": judged[2:]}), encoding="utf-8")
    assert "tone" not in screen.measured(tmp_path)


def test_the_pass_marks_are_those_of_the_evaluation_record():
    assert screen.PASS["success"] == 0.95 and screen.PASS["routing"] == 0.98 and screen.PASS["args"] == 1.0
    assert set(screen.NO_FAULT) == {"policy", "duplicate", "early", "approvals"}
    assert screen.LIMITS == {"T0": 2.0, "T1": 8.0, "T2": 40.0}


def shown(tmp_path, *wrong_at):
    runs = [{"id": "s42/pair", "try": 1, "at": "t0", "ok": True}]
    runs += [{"id": f"s42/delay/store_delay/FLT-000{n}", "try": 1, "at": at, "ok": False,
              "wrong": {"say": [["case", "It opened the wrong kind of case."]]}} for n, at in enumerate(wrong_at)]
    screen.swap(tmp_path / screen.RESULTS, {"runs": runs})
    return runs


def answers(*typed):
    left = list(typed)

    def ask(prompt):
        if not left:
            raise EOFError
        answer = left.pop(0)
        if answer == "^C":
            raise KeyboardInterrupt
        return answer
    return ask


def marks(tmp_path):
    return screen.read_causes(tmp_path / screen.CAUSES)


def test_each_answer_is_saved_at_once_and_a_wrong_key_is_asked_again(tmp_path):
    shown(tmp_path, "t1", "t2", "t3")
    said = []
    assert screen.ask_causes(tmp_path, answers("4", "x", "one", "1", "", "^C"), said.append) == 0
    assert marks(tmp_path) == {("s42/delay/store_delay/FLT-0000", 1, "t1"): "own"}
    assert sum("Please answer 1, 2 or 3" in s for s in said) == 3 and "Stopped. What was answered is saved." in said[-1]
    assert any("See it: http://localhost:5173/evals#chat=s42/delay/store_delay/FLT-0000&try=1" in s for s in said)
    said.clear()
    screen.ask_causes(tmp_path, answers("3", "2"), said.append)  # only the two left are asked
    assert said[0].startswith("2 wrong chats") and set(marks(tmp_path).values()) == {"own", "test", "model"}


def test_all_asks_again_and_enter_keeps_a_mark(tmp_path):
    shown(tmp_path, "t1")
    screen.ask_causes(tmp_path, answers("2"), lambda s: None)
    said = []
    screen.ask_causes(tmp_path, answers(""), said.append, again=True)
    assert marks(tmp_path) == {("s42/delay/store_delay/FLT-0000", 1, "t1"): "model"}
    assert any("Marked now: An AI model" in s for s in said)


def test_a_chat_run_again_is_asked_about_again_and_its_old_mark_goes(tmp_path):
    shown(tmp_path, "t1", "t2")
    screen.ask_causes(tmp_path, answers("1", "2"), lambda s: None)
    shown(tmp_path, "t9", "t2")  # the first chat was run again
    said = []
    screen.ask_causes(tmp_path, answers("3"), said.append)
    assert said[0].startswith("1 wrong chat ")
    assert marks(tmp_path) == {("s42/delay/store_delay/FLT-0000", 1, "t9"): "test",
                               ("s42/delay/store_delay/FLT-0001", 1, "t2"): "model"}


def test_a_damaged_marks_file_stops_it_and_is_left_as_it_was(tmp_path):
    shown(tmp_path, "t1")
    for text in ("", "{not json", '{"marks": [{"id": "x", "try": 1, "at": "t", "cause": "luck"}]}'):
        (tmp_path / screen.CAUSES).write_text(text, encoding="utf-8")
        said = []
        assert screen.ask_causes(tmp_path, answers("1"), said.append) == 2
        assert (tmp_path / screen.CAUSES).read_text(encoding="utf-8") == text and "damaged" in said[0]


def test_with_no_results_or_nothing_wrong_nothing_is_asked(tmp_path):
    said = []
    screen.ask_causes(tmp_path, answers(), said.append)
    assert said[0].startswith("No results to look at yet")
    shown(tmp_path)
    screen.ask_causes(tmp_path, answers(), said.append)
    assert said[-1] == "No chat went wrong." and not (tmp_path / screen.CAUSES).exists()
