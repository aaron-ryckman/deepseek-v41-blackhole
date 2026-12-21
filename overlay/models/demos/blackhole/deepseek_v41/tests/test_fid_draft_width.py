"""A device draft call has to fit the captured draft trace. No new switch."""

import pytest

from models.demos.blackhole.deepseek_v41.server.speculative_engine import draft_trace_holds


def test_four_drafts_fit_the_default_trace():
    """Both four-draft calls fit a five-row trace."""
    draft_trace_holds(4, 4, 5)


def test_seven_drafts_need_a_wider_trace():
    with pytest.raises(ValueError, match="draft trace"):
        draft_trace_holds(7, 0, 5)


def test_seven_drafts_fit_an_eight_row_trace():
    draft_trace_holds(7, 0, 8)
    # A redraft is a second call. It is not added to the seven. The verify
    # plan that would hold both waves is a separate capture.
    draft_trace_holds(7, 4, 8)
