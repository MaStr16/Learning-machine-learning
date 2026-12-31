"""Oddělená kalibrace regresních predikčních intervalů (split conformal)."""
import math
import numpy as np
from sklearn.model_selection import train_test_split

LEVELS = (25, 50, 80, 95)
LEGACY_LEVELS = (50, 80, 95)
DEFAULT_CALIBRATION_SIZE = 0.1


def split_indices(n, test_size, seed, calibration_size=0.0):
    """Podíly jsou vztaženy k celému datasetu, ne ke zbytku po testu."""
    if not math.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError('Testovací podíl musí být mezi 0 a 100 %.')
    if (not math.isfinite(calibration_size) or calibration_size < 0
            or test_size + calibration_size >= 1):
        raise ValueError('Pro trénování musí zbýt část dat.')
    train, test = train_test_split(np.arange(n), test_size=test_size, random_state=seed)
    if not calibration_size:
        return train, np.array([], dtype=int), test
    count = math.ceil(n * calibration_size)
    if len(train) - count < 2:
        raise ValueError('Příliš málo trénovacích dat. Zmenši testovací nebo kalibrační podíl.')
    train, calibration = train_test_split(train, test_size=count, random_state=seed)
    return train, calibration, test


def conformal_radius(errors, level):
    """Korekce konečného vzorku: k = ceil((n+1)*p), bez interpolace."""
    scores = np.asarray(errors, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Neplatné kalibrační chyby.')
    if level not in LEVELS:
        raise ValueError('Neplatné pokrytí.')
    k = ((len(scores) + 1) * level + 99) // 100
    # Pokud k > n, jediný garantovaný interval je neomezený.
    return None if k > len(scores) else float(np.partition(scores, k - 1)[k - 1])


def calibrate(actual, predicted, test_actual, test_predicted):
    """Poloměry a nezávislé testovací pokrytí pro každý výstup a hladinu."""
    actual, predicted, test_actual, test_predicted = [
        np.asarray(a, dtype=float) for a in (actual, predicted, test_actual, test_predicted)]
    if (actual.ndim != 2 or actual.shape != predicted.shape
            or test_actual.ndim != 2 or test_actual.shape != test_predicted.shape
            or actual.shape[1] != test_actual.shape[1]
            or not len(actual) or not len(test_actual)):
        raise ValueError('Neplatné rozměry kalibračních a testovacích dat.')
    errors = np.abs(actual - predicted)
    test_errors = np.abs(test_actual - test_predicted)
    if not np.isfinite(errors).all() or not np.isfinite(test_errors).all():
        raise ValueError('Neplatné kalibrační nebo testovací chyby.')
    radii, coverage = [], []
    for col in range(errors.shape[1]):
        row = [conformal_radius(errors[:, col], level) for level in LEVELS]
        radii.append(row)
        coverage.append([None if r is None else float((test_errors[:, col] <= r).mean()) for r in row])
    return dict(count=len(errors), test_count=len(test_errors),
                levels=list(LEVELS), radii=radii, coverage=coverage)


def calibration_levels(calibration):
    """Hladiny starších .lml souborů jsou implicitně 50, 80 a 95 %."""
    levels = tuple(calibration.get('levels', LEGACY_LEVELS))
    if levels not in (LEVELS, LEGACY_LEVELS):
        raise ValueError('Neplatné hladiny kalibrace.')
    return levels


def intervals(calibration, output, prediction):
    """Vrátí (hladina, dolní mez, horní mez, testovací pokrytí)."""
    return [
        (level, None if r is None else prediction - r,
         None if r is None else prediction + r, coverage)
        for level, r, coverage in zip(calibration_levels(calibration), calibration['radii'][output],
                                      calibration['coverage'][output], strict=True)
    ]


def validate_calibration(data, outputs):
    """Kontrola přenosných metadat bez původního datasetu."""
    try:
        if not isinstance(data, dict):
            raise ValueError
        n, test_n = data['count'], data['test_count']
        if type(n) is not int or type(test_n) is not int or min(n, test_n) < 1:
            raise ValueError
        levels = calibration_levels(data)
        if len(data['radii']) != outputs or len(data['coverage']) != outputs:
            raise ValueError
        for row, coverage in zip(data['radii'], data['coverage']):
            if len(row) != len(levels) or len(coverage) != len(levels):
                raise ValueError
            last = 0
            for level, r, c in zip(levels, row, coverage):
                if ((n + 1) * level + 99) // 100 > n:
                    if r is not None or c is not None:
                        raise ValueError
                else:
                    if (r is None or c is None or not math.isfinite(r)
                            or r < last or not math.isfinite(c) or not 0 <= c <= 1):
                        raise ValueError
                    last = r
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Neplatná kalibrační metadata modelu.') from exc
    return data
