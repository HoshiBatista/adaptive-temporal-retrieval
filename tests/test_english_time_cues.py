import inspect

import pytest

from temporalproof.retrieval.english_time_cues import english_time_cues, visible_text


def test_html_hides_attributes_scripts_and_styles_but_keeps_visible_dates():
    text = (
        '<a href="https://example.com/2020-01-02">April 28th</a>'
        "<script>2021-02-03 today</script><style>when</style>"
    )
    result = english_time_cues(text)
    assert result.yearless_day_count == 1
    assert result.explicit_day_count == 0
    assert not result.cue_families
    assert visible_text("<p>how&nbsp;long</p><br>now") == "how long now"


@pytest.mark.parametrize("text", ["2024-02-29", "February 29, 2024", "Feb. 29th 2024"])
def test_complete_calendar_mentions_are_explicit_without_inventing_target(text):
    result = english_time_cues(text)
    assert result.explicit_day_count == result.distinct_explicit_day_count == 1
    assert result.standalone_year_count == result.yearless_day_count == 0
    assert not hasattr(result, "target_time")


@pytest.mark.parametrize("text", ["2023-02-29", "April 31, 2024", "February 30"])
def test_invalid_dates_do_not_fall_back_to_valid_years(text):
    result = english_time_cues(text)
    assert result.invalid_calendar_count == 1
    assert result.explicit_day_count == result.standalone_year_count == 0


def test_missing_year_and_ambiguous_locale_stay_unknown():
    result = english_time_cues("April 28th and 04/05/2024; growth since 2020")
    assert result.explicit_day_count == 0
    assert result.yearless_day_count == result.ambiguous_numeric_count == 1
    assert result.standalone_year_count == 1


def test_duration_and_process_timing_do_not_create_calendar_dates():
    result = english_time_cues("How long until a pending transaction is confirmed?")
    assert "duration" in result.cue_families and "process_timing" in result.cue_families
    assert result.has_temporal_cue and not result.has_calendar_mention


def test_word_boundaries_and_policy_context_do_not_select_validity():
    assert not english_time_cues("Corporate software example").has_temporal_cue
    assert english_time_cues("Policy effective May 1, 2024.").policy_context_day_count == 1
    assert (
        english_time_cues("Policy is discussed. An event on May 1, 2024.").policy_context_day_count
        == 0
    )


def test_published_guidance_and_outcomes_cannot_be_extractor_inputs():
    assert set(inspect.signature(english_time_cues).parameters) == {"text"}
