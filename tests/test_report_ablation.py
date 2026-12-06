"""Protect the controls that make the localization ablation interpretable."""
import numpy as np
import pytest
from tools.localizer_report_ablation import uniform_indices, selected_indices, positions_for


def test_uniform_selection_uses_visible_range_without_lesion_information():
    assert uniform_indices([10, 20, 30, 40, 50]).tolist() == [20, 30, 40]
    with pytest.raises(ValueError):
        uniform_indices([1, 2])


@pytest.mark.parametrize("sequences", [("t1n", "t1c", "t2w", "t2f"), ("DWI", "ADC"), ("FLAIR", "T1")])
def test_parent_selected_slice_roundtrip_and_position_types(sequences):
    # The five-domain parent cache uses t2f/t1n names for FLAIR/T1.
    positions = positions_for([29, 64, 97], sequences, 137)
    assert selected_indices(positions, 137, len(sequences)).tolist() == [29, 64, 97]
    if sequences == ("DWI", "ADC"):
        assert positions[0, -2:].tolist() == [1, 0]
        assert positions[9, -2:].tolist() == [0, 1]
    if sequences == ("FLAIR", "T1"):
        assert positions[0, :5].tolist() == [0, 0, 0, 1, 0]


def test_invalid_parent_selection_is_rejected():
    with pytest.raises(ValueError):
        selected_indices(positions_for([5, 5, 10], ["DWI", "ADC"], 30), 30, 2)
