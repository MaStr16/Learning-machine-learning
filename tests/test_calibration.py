"""Oddělení dat, konformní intervaly, export a zobrazení bez displeje."""
from unittest.mock import Mock
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from sklearn.model_selection import train_test_split

from lml.data.dataset import Project
from lml.network.calibration import (split_indices, conformal_radius,
                                     calibrate, intervals, validate_calibration)
from lml.network.trainer import train
from lml.network.predictor import Predictor
from lml.storage.model_io import export_model, import_model
from lml.visualization.interval_plot import draw_intervals
from lml.visualization.network_preview import architecture
from lml.gui.training_window import TrainingGUI


def project(task='regression'):
    x = np.arange(120, dtype=float)
    y = (x % 5).astype(int)
    z = (x % 3).astype(int)
    if task == 'classification':
        y, z = y.astype(str), z.astype(str)
    return Project(pd.DataFrame({'X': x, 'Y': y, 'Z': z}),
                   ['X'], ['Y', 'Z'], task, 'Test', 'Test', 'Predikce', {})


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_split():
    a, c, b = split_indices(120, .2, 69, .2)
    assert (len(a), len(c), len(b)) == (72, 24, 24)
    assert len(set(a) | set(c) | set(b)) == 120
    assert not (set(a) & set(c) or set(a) & set(b) or set(c) & set(b))
    for x, y in zip((a, c, b), split_indices(120, .2, 69, .2)):
        np.testing.assert_array_equal(x, y)


def test_original_split_unchanged():
    a, c, b = split_indices(120, .2, 69)
    expected_a, expected_b = train_test_split(np.arange(120), test_size=.2, random_state=69)
    np.testing.assert_array_equal(a, expected_a)
    np.testing.assert_array_equal(b, expected_b)
    assert not len(c)


@pytest.mark.parametrize('test,cal', [(.2, -.1), (.5, .5), (.9, .2), (.2, float('nan')), (0, .1)])
def test_bad_split(test, cal):
    with pytest.raises(ValueError):
        split_indices(100, test, 69, cal)


def test_too_few_training():
    with pytest.raises(ValueError, match='Příliš málo'):
        split_indices(4, .25, 69, .5)


@pytest.mark.parametrize('n,level,expected', [(19,95,19),(18,95,None),(4,80,4),(3,80,None),
                                               (1,50,1),(10,50,6),(10,80,9),(1,25,1),(10,25,3)])
def test_radius_rank(n, level, expected):
    assert conformal_radius(np.arange(n, 0, -1), level) == expected


def test_distinct_outputs_and_coverage():
    actual = np.zeros((20, 2))
    predictions = np.column_stack((np.arange(1,21), np.arange(1,21)*2))
    test = np.array([[0, 0], [100, 100]])
    result = calibrate(actual, predictions, test, np.zeros_like(test))
    assert result['levels'] == [25, 50, 80, 95]
    assert result['radii'] == [[6,11,17,20],[12,22,34,40]]
    assert result['coverage'] == [[.5,.5,.5,.5],[.5,.5,.5,.5]]
    assert intervals(result, 0, 10)[0] == (25, 4, 16, .5)
    assert intervals(result, 0, 10)[1] == (50, -1, 21, .5)
    assert validate_calibration(result, 2) is result


@pytest.mark.parametrize('loss', ['MSELoss', 'L1Loss', 'PoissonNLLLoss'])
def test_training_and_roundtrip(loss, tmp_path):
    p = project()
    r = train(p, hidden_layers=[4], epochs=3, loss_function=loss, calibration_size=.2)
    b = r['bundle']
    info = b['calibration']
    a, c, t = split_indices(len(p.data), .2, 69, .2)
    assert info['count'] == len(c) and info['test_count'] == len(t)
    scaler = b['prep'].named_transformers_['numeric'].named_steps['standardscaler']
    assert scaler.mean_[0] == pytest.approx(p.data.X.iloc[a].mean())
    assert [row['inputs'][0] for row in r['test_predictions']] == p.data.X.iloc[t].tolist()
    predictor = Predictor(b)
    def predictions(indices):
        return [ [v for v, _ in predictor.predict({'X': p.data.X.iloc[i]})] for i in indices]
    expected = calibrate(p.data[p.outputs].iloc[c], predictions(c),
                         p.data[p.outputs].iloc[t], predictions(t))
    np.testing.assert_allclose(info['radii'], expected['radii'], rtol=1e-5, atol=1e-6)
    assert info['coverage'] == expected['coverage']
    assert joblib.load('project_metadata.pkl')['calibration'] == info
    path = tmp_path / 'model.lml'
    export_model(b, path)
    restored = import_model(path)
    assert restored['calibration'] == info
    assert Predictor(restored).predict({'X': 5}) == predictor.predict({'X': 5})


def test_classification_ignores_calibration():
    p = project('classification')
    first = train(p, epochs=1, calibration_size=.2)
    baseline = train(p, epochs=1)
    assert 'calibration' not in first['bundle']
    assert first['test_predictions'] == baseline['test_predictions']
    assert first['losses'] == baseline['losses']


def test_regression_without_calibration(tmp_path):
    b = train(project(), epochs=1, loss_function='MSELoss')['bundle']
    assert 'calibration' not in b
    path = tmp_path/'old.lml'
    export_model(b, path)
    assert 'calibration' not in import_model(path)


def test_preview_matches_calibrated_model():
    p = project()
    _, c, _ = split_indices(len(p.data), .2, 69, .2)
    p.data['Category'] = 'ordinary'
    p.data.loc[c, 'Category'] = 'calibration only'
    p.inputs.append('Category')
    layers = architecture(p, [4], 'regression', .2, 69, .2)
    b = train(p, hidden_layers=[4], epochs=1, loss_function='MSELoss', calibration_size=.2)['bundle']
    linear = [m for m in b['model'].network if isinstance(m, torch.nn.Linear)]
    assert [linear[0].in_features, *[m.out_features for m in linear]] == list(map(len, layers))
    assert not any('calibration only' in name for name in layers[0])


def test_render_and_replot():
    data = calibrate(np.zeros((4,2)), np.ones((4,2)), np.zeros((2,2)), np.zeros((2,2)))
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    first = draw_intervals(ax, data, 0, 12)
    canvas.draw()
    assert first[3][1] is None
    assert [row[0] for row in first] == [25, 50, 80, 95]
    assert 'nedostupný' in ax.get_yticklabels()[-1].get_text()
    assert len(ax.lines) == 7
    second = draw_intervals(ax, data, 1, 24)
    canvas.draw()
    assert second[0][1:3] == (23,25)
    assert len(ax.lines) == 7


def test_corrupt_calibration():
    data = {'count':20,'test_count':5,'radii':[[1,2,-3]],'coverage':[[.5,.8,1]]}
    with pytest.raises(ValueError, match='kalibrační metadata'):
        validate_calibration(data, 1)


def test_gui_calibration_switch():
    gui = TrainingGUI.__new__(TrainingGUI)
    gui.vars = {'task': Mock()}
    gui.calibration_enabled = Mock()
    gui.calibration_percent = Mock()
    gui.vars['task'].get.return_value = 'Regrese'
    gui.calibration_percent.get.return_value = '10,5'
    gui.calibration_enabled.get.return_value = True
    assert gui.calibration_size() == pytest.approx(.105)
    gui.calibration_enabled.get.return_value = False
    assert gui.calibration_size() == 0
    gui.vars['task'].get.return_value = 'Klasifikace'
    gui.calibration_enabled.get.return_value = True
    gui.calibration_percent.get.return_value = 'invalid'
    assert gui.calibration_size() == 0



def test_legacy_calibrated_model_roundtrip(tmp_path):
    b = train(project(), epochs=1, loss_function='MSELoss', calibration_size=.2)['bundle']
    info = b['calibration']
    # Původní verze ukládala jen tři hladiny bez klíče levels.
    info.pop('levels')
    info['radii'] = [row[1:] for row in info['radii']]
    info['coverage'] = [row[1:] for row in info['coverage']]
    path = tmp_path / 'legacy.lml'
    export_model(b, path)
    restored = import_model(path)
    assert restored['calibration'] == info
    fig = Figure()
    ax = fig.add_subplot()
    rows = draw_intervals(ax, restored['calibration'], 0, 12)
    FigureCanvasAgg(fig).draw()
    assert [row[0] for row in rows] == [50, 80, 95]
    assert len(ax.lines) == 7


def test_invalid_level_metadata():
    data = {'levels': [25, 95], 'count': 20, 'test_count': 5,
            'radii': [[1, 2]], 'coverage': [[.2, 1]]}
    with pytest.raises(ValueError, match='kalibrační metadata'):
        validate_calibration(data, 1)
