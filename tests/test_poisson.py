"""Testy Poissonovy regrese, predikce a přenosu modelu."""
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from lml.data.dataset import Project
from lml.gui.training_window import TrainingGUI
from lml.network.trainer import train
from lml.network.predictor import Predictor
from lml.storage.model_io import export_model, import_model


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def project():
    x = np.arange(60) % 4
    return Project(pd.DataFrame({'X': x, 'HomeGoals': x, 'AwayGoals': 3-x}),
                   ['X'], ['HomeGoals', 'AwayGoals'], 'regression',
                   'Test', 'Test', 'Predikovat', {})


def fit(p):
    return train(p, hidden_layers=[8], epochs=80, learning_rate=.01,
                 loss_function='PoissonNLLLoss')


@pytest.mark.parametrize('task, available', [('Regrese', True), ('Klasifikace', False)])
def test_menu(task, available):
    gui = TrainingGUI.__new__(TrainingGUI)
    gui.vars = {'task': Mock(), 'loss_function': Mock()}
    gui.vars['task'].get.return_value = task
    gui.loss_box = Mock()
    gui.update_loss_choices()
    choices = gui.loss_box.configure.call_args.kwargs['values']
    assert ('PoissonNLLLoss' in choices) == available


@pytest.mark.parametrize('invalid', [-1, 1.5])
def test_invalid_counts(invalid):
    p = project()
    p.data['HomeGoals'] = p.data['HomeGoals'].astype(float)
    p.data.loc[0, 'HomeGoals'] = invalid
    with pytest.raises(ValueError, match='nezáporné celočíselné'):
        fit(p)


def test_classification_rejected():
    p = project()
    p.task = 'classification'
    with pytest.raises(ValueError, match='Pro klasifikaci'):
        fit(p)


@pytest.mark.parametrize('multiple', [False, True])
def test_training_and_roundtrip(multiple, tmp_path):
    p = project()
    if not multiple:
        p.outputs = ['HomeGoals']
    result = fit(p)
    bundle = result['bundle']
    assert np.isfinite(result['losses']).all()
    assert result['losses'][-1] < result['losses'][0]
    assert np.isfinite(result['test_loss'])
    for row in result['test_predictions']:
        assert 0 in p.data[p.outputs].to_numpy()
        assert all(v >= 0 for v in row['predicted'])
        prediction = Predictor(bundle).predict({'X': row['inputs'][0]})
        assert [v for v, _ in prediction] == pytest.approx(row['predicted'])
    values = {'X': 2}
    expected = Predictor(bundle).predict(values)
    path = tmp_path / 'model.lml'
    export_model(bundle, path)
    assert joblib.load(path)['version'] == 2
    restored = import_model(path)
    assert restored['loss_function'] == 'PoissonNLLLoss'
    assert Predictor(restored).predict(values) == expected
    assert joblib.load(tmp_path / 'project_metadata.pkl')['loss_function'] == 'PoissonNLLLoss'
    assert torch.load(tmp_path / 'class.pt', weights_only=True)['loss_function'] == 'PoissonNLLLoss'


def test_prediction_exponential_and_overflow(monkeypatch):
    bundle = fit(project())['bundle']
    monkeypatch.setattr(bundle['model'], 'forward',
                        lambda x: torch.log(torch.tensor([[2.5, 0.4]])))
    assert [v for v, _ in Predictor(bundle).predict({'X': 2})] == pytest.approx([2.5, .4])
    monkeypatch.setattr(bundle['model'], 'forward',
                        lambda x: torch.tensor([[1000., 0.]]))
    with pytest.raises(ValueError, match='Neplatná predikce'):
        Predictor(bundle).predict({'X': 2})
