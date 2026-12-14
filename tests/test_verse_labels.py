"""VerSe label values map to anatomical vertebra names."""

from omnimedseg.converters.ct.verse_labels import VERSE_LABELS


def test_verse_label_names():
    assert [VERSE_LABELS[i] for i in (1, 7, 8, 19, 20, 24, 25, 28)] == ["C1", "C7", "T1", "T12", "L1", "L5", "L6", "T13"]
    assert 26 not in VERSE_LABELS and 27 not in VERSE_LABELS  # sacrum, coccyx: not labelled in VerSe
    assert len(set(VERSE_LABELS.values())) == len(VERSE_LABELS) == 26
