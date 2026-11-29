import pytest
from unittest.mock import patch

from mp254.stage4 import (
    calculate_psi,
    should_promote_v2,
    validate_input_files,
)


def test_psi_is_zero_for_identical_distributions():
    values = [10, 20, 30, 40, 50, 60]
    assert calculate_psi(values, values) == pytest.approx(0.0)


def test_psi_detects_distribution_shift():
    reference = [10, 20, 30, 40, 50, 60, 70, 80]
    current = [100, 110, 120, 130, 140, 150, 160, 170]

    assert calculate_psi(reference, current) > 0


def test_v2_promoted_at_exactly_eight_percent_improvement():
    assert should_promote_v2(100, 92) is True


def test_v2_not_promoted_below_eight_percent():
    assert should_promote_v2(100, 93) is False


def test_v2_promoted_above_eight_percent():
    assert should_promote_v2(100, 80) is True


def test_v2_not_promoted_when_v1_mae_is_zero():
    assert should_promote_v2(0, 0) is False
def test_psi_is_non_negative():
    reference = [1, 2, 3, 4, 5]
    current = [2, 3, 4, 5, 6]

    assert calculate_psi(reference, current) >= 0


def test_v2_not_promoted_when_mae_is_equal():
    assert should_promote_v2(50, 50) is False


def test_v2_not_promoted_when_improvement_is_less_than_threshold():
    assert should_promote_v2(50, 46.5) is False
def test_validate_input_files_raises_when_file_missing():
    with patch("os.path.exists", return_value=False):
        with pytest.raises(FileNotFoundError):
            validate_input_files()