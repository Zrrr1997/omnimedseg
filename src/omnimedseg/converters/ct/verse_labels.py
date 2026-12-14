"""Vertebra names of the VerSe label values (shared by VERSE_2019 and VERSE_2020).

From the VerSe README (github.com/anjany/verse): 1-7 cervical C1-C7, 8-19 thoracic T1-T12,
20-25 lumbar L1-L6, 26 sacrum and 27 coccyx (not labelled in the dataset), 28 an extra
13th thoracic vertebra T13.
"""

VERSE_LABELS = {
    **{i: f'C{i}' for i in range(1, 8)},
    **{i: f'T{i - 7}' for i in range(8, 20)},
    **{i: f'L{i - 19}' for i in range(20, 26)},
    28: 'T13',
}
