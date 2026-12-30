import pytest

import app.evidence.citation_tokens as candidate

KNOWN = {
    "table:archive_cdhdr",
    "evidence-1a58f17a3cee0e513539b75e",
    "evidence-d7705edc9130ab6b98402976",
}
RAW = (
    "table:archive_cdhdr "
    "evidence-1a58f17a3cee0e513539b75e "
    "evidence-d7705edc9130ab6b98402976"
)


def test_exact_known_group_splits_without_rewriting():
    references = [RAW]
    known = set(KNOWN)
    assert candidate.known_citation_tokens(RAW, known) == tuple(RAW.split())
    assert candidate.unresolved_citations(references, known) == set()
    assert references == [RAW] and known == KNOWN


@pytest.mark.parametrize(
    "bad",
    [
        RAW + ".",
        RAW + " invented-id",
        RAW.replace("archive_cdhdr", "ARCHIVE_CDHDR"),
        RAW.replace(" ", ", ", 1),
        "`" + RAW + "`",
        RAW.replace("evidence-1a58", "evidence-ffff"),
    ],
)
def test_unknown_or_punctuation_is_never_guessed(bad):
    assert candidate.known_citation_tokens(bad, KNOWN) is None
    assert candidate.unresolved_citations([bad], KNOWN) == {bad}


def test_missing_one_verified_id_still_blocks():
    known = KNOWN - {RAW.split()[-1]}
    assert candidate.known_citation_tokens(RAW, known) is None


def test_whitespace_only_group_formatting():
    assert candidate.known_citation_tokens(
        "\n" + RAW.replace(" ", "\t") + "\n", KNOWN
    ) == tuple(RAW.split())


def test_exact_identifier_containing_spaces_wins():
    assert candidate.known_citation_tokens(
        "table:has spaces", {"table:has spaces"}
    ) == ("table:has spaces",)


def test_ambiguous_known_spanning_identifier_is_not_split():
    assert (
        candidate.known_citation_tokens(RAW, KNOWN | {" ".join(RAW.split()[:2])})
        is None
    )
