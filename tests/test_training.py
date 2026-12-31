import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from sklearn.model_selection import train_test_split
from types import SimpleNamespace
from unittest.mock import Mock, call

from lml.gui.training_detail import (
    TrainingDetail, regression_errors, regression_tag, format_error,
    DEFAULT_REGRESSION_LOWER_TOLERANCE, DEFAULT_REGRESSION_TOLERANCE,
)
from lml.data.dataset import Project
from lml.network.trainer import train, optimizers, CLASSIFICATION_LOSSES


# =============================================================================
# TESTOVACÍ DATA A SPOLEČNÁ KONFIGURACE
# =============================================================================

@pytest.fixture(autouse=True)
def isolated_training(tmp_path, monkeypatch):
    # Modely ukládáme do dočasného adresáře, nikoli do projektu.
    monkeypatch.chdir(tmp_path)
    # Malé sítě nepotřebují mnoho vláken; původní nastavení obnovíme.
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_project(task='regression', multiple=False):
    # Deterministický dataset s číselným a kategoriálním vstupem.
    x = np.linspace(-1, 1, 60)
    df = pd.DataFrame({'X': x, 'Category': np.where(x > 0, 'A', 'B')})
    if task == 'classification':
        df['Y'] = np.where(x > 0, 'yes', 'no')
        df['Z'] = np.where(np.arange(60) % 3 == 0, 'one', 'two')
    else:
        df['Y'] = 2 * x + 1
        df['Z'] = -3 * x + 2
    return Project(data=df, inputs=['X', 'Category'],
                   outputs=['Y', 'Z'] if multiple else ['Y'], task=task,
                   title='Test', heading='Test', button='Predict', labels={})


def run_training(project, **kwargs):
    # Krátké trénování s pevnými seedy pro rychlé a opakovatelné testy.
    settings = dict(hidden_layers=[8], epochs=5, learning_rate=0.01,
                    optimizer='Adam', test_size=0.2, random_seed_1=67,
                    random_seed_2=69, show_plot=False,
                    loss_function='CrossEntropyLoss' if project.task == 'classification' else 'MSELoss')
    settings.update(kwargs)
    return train(project, **settings)


# =============================================================================
# 1. KLASIFIKACE A REGRESE
# =============================================================================

@pytest.mark.parametrize('task', ['classification', 'regression'])
@pytest.mark.parametrize('multiple', [False, True])
def test_training_task(task, multiple):
    # Ověřujeme všechny čtyři kombinace typu úlohy a počtu výstupů.
    project = make_project(task, multiple)
    result = run_training(project)
    bundle = result['bundle']
    count = len(project.outputs)
    assert bundle['sizes'] == [2 if task == 'classification' else 1] * count
    assert len(result['losses']) == 5
    assert np.isfinite(result['losses']).all()
    assert np.isfinite(result['test_loss'])
    assert result['metric'].startswith('Accuracy:' if task == 'classification' else 'MAE:')
    assert len(result['test_predictions']) == 12
    for row in result['test_predictions']:
        assert len(row['actual']) == len(row['predicted']) == count
        if task == 'classification':
            for i, encoder in enumerate(bundle['encoders']):
                assert row['predicted'][i] in encoder.classes_
            assert bool(row['correct']) == (row['actual'] == row['predicted'])
        else:
            assert np.isfinite(row['predicted']).all()
            assert row['correct'] is None


# =============================================================================
# 2. OPTIMALIZÁTORY A ZTRÁTOVÉ FUNKCE
# =============================================================================

@pytest.mark.parametrize('optimizer', list(optimizers))
def test_optimizers(optimizer):
    # Každý podporovaný optimalizátor musí zvládnout několik epoch.
    result = run_training(make_project('classification'), optimizer=optimizer)
    assert len(result['losses']) == 5
    assert np.isfinite(result['losses']).all()


@pytest.mark.parametrize('loss_function', CLASSIFICATION_LOSSES)
def test_classification_losses(loss_function):
    # Klasifikace podporuje CE, NLL i MSE/L1 s one-hot cíli.
    result = run_training(make_project('classification', True), loss_function=loss_function)
    assert np.isfinite(result['losses']).all()
    assert np.isfinite(result['test_loss'])


@pytest.mark.parametrize('loss_function', ['MSELoss', 'L1Loss'])
def test_regression_losses(loss_function):
    # Regrese používá přímo číselné výstupy bez softmaxu.
    result = run_training(make_project(multiple=True), loss_function=loss_function)
    assert np.isfinite(result['losses']).all()
    assert np.isfinite(result['test_loss'])


@pytest.mark.parametrize('loss_function', ['CrossEntropyLoss', 'NLLLoss'])
def test_incompatible_regression_loss(loss_function):
    # Klasifikační loss nesmí být použita pro regresi.
    with pytest.raises(ValueError, match='Pro regresi'):
        run_training(make_project(), loss_function=loss_function)


@pytest.mark.parametrize('task', [None, 'unknown'])
def test_invalid_task(task):
    # Trénování nesmí začít bez platného ručně vybraného typu úlohy.
    project = make_project()
    project.task = task
    with pytest.raises(ValueError, match='Vyber klasifikaci nebo regresi'):
        run_training(project)


# =============================================================================
# 3. PRŮBĚH TRÉNOVÁNÍ A REPRODUKOVATELNOST
# =============================================================================

@pytest.mark.parametrize('epochs', [1, 3, 10])
def test_epochs_and_callback(epochs):
    # Každá epocha musí zaznamenat loss a právě jednou informovat GUI.
    calls = []
    result = run_training(make_project(), epochs=epochs,
                          progress_callback=lambda *args: calls.append(args))
    assert len(result['losses']) == len(calls) == epochs
    assert [c[0] for c in calls] == list(range(1, epochs + 1))
    assert all(c[1] == epochs for c in calls)
    assert [c[2] for c in calls] == result['losses']


def test_random_seed():
    # Stejné seedy musí v témže CPU prostředí dát stejné výsledky.
    first = run_training(make_project())
    second = run_training(make_project())
    np.testing.assert_allclose(first['losses'], second['losses'], rtol=0, atol=1e-7)
    assert first['test_predictions'] == second['test_predictions']
    for a, b in zip(first['bundle']['model'].parameters(), second['bundle']['model'].parameters()):
        torch.testing.assert_close(a, b)


@pytest.mark.parametrize('test_size', [0.2, 0.3, 0.5])
def test_data_split(test_size):
    # Kontrolujeme počet i konkrétní identitu testovacích řádků.
    project = make_project()
    a, b = train_test_split(np.arange(len(project.data)), test_size=test_size, random_state=69)
    result = run_training(project, test_size=test_size)
    rows = result['test_predictions']
    assert len(rows) == len(b)
    assert len(a) + len(b) == len(project.data)
    assert not set(a).intersection(b)
    assert [r['inputs'] for r in rows] == project.data[project.inputs].iloc[b].values.tolist()


def test_learning_simple_relation():
    # Lineární síť se učí jednoduchý vztah Y = 2X + 1.
    # Nevyžadujeme obecný pokles loss v každé jednotlivé epoše.
    result = run_training(make_project(), hidden_layers=[], epochs=100,
                          optimizer='SGD', learning_rate=0.05)
    assert result['losses'][-1] < result['losses'][0] * 0.1
    assert result['test_loss'] < 0.05


# =============================================================================
# 4. PŘEDZPRACOVÁNÍ DAT A DATA LEAKAGE
# =============================================================================


def test_preprocessing_no_data_leakage():
    # Extrémní hodnota a nová kategorie existují pouze v testovacích datech.
    # Nesmí ovlivnit scaler ani slovník kategorií naučený při trénování.
    project = make_project()
    a, b = train_test_split(np.arange(60), test_size=0.2, random_state=69)
    project.data.loc[b, 'X'] = 100.0
    project.data.loc[b, 'Category'] = 'TEST_ONLY'
    result = run_training(project)
    prep = result['bundle']['prep']
    scaler = prep.named_transformers_['numeric'].named_steps['standardscaler']
    encoder = prep.named_transformers_['category'].named_steps['onehotencoder']
    assert scaler.mean_[0] == pytest.approx(project.data.loc[a, 'X'].mean())
    assert scaler.var_[0] == pytest.approx(project.data.loc[a, 'X'].var(ddof=0))
    assert 'TEST_ONLY' not in encoder.categories_[0]
    transformed = prep.transform(project.data.loc[b, project.inputs])
    assert np.isfinite(transformed).all()
    assert np.all(transformed[:, 1:] == 0)


def test_missing_inputs_imputed():
    # Medián se počítá pouze z trénovacích hodnot; chybějící kategorie
    # se doplní samostatnou kategorií a výsledný tensor je konečný.
    project = make_project()
    a, b = train_test_split(np.arange(60), test_size=0.2, random_state=69)
    project.data.loc[a[0], 'X'] = np.nan
    project.data.loc[a[1], 'Category'] = np.nan
    project.data.loc[b[0], 'X'] = np.nan
    result = run_training(project)
    prep = result['bundle']['prep']
    imputer = prep.named_transformers_['numeric'].named_steps['simpleimputer']
    encoder = prep.named_transformers_['category'].named_steps['onehotencoder']
    assert imputer.statistics_[0] == pytest.approx(project.data.loc[a, 'X'].median())
    assert '(missing)' in encoder.categories_[0]
    assert np.isfinite(prep.transform(project.data[project.inputs])).all()


def test_unknown_target_class():
    # Třída pouze v testovací množině nemůže být naučena modelem.
    project = make_project('classification')
    _, b = train_test_split(np.arange(60), test_size=0.2, random_state=69)
    project.data.loc[b[0], 'Y'] = 'unknown'
    with pytest.raises(ValueError, match='neznámou třídu'):
        run_training(project)


def test_single_target_class():
    # Klasifikační výstup musí mít alespoň dvě trénovací třídy.
    project = make_project('classification')
    project.data['Y'] = 'only'
    with pytest.raises(ValueError, match='méně než dvě třídy'):
        run_training(project)


# =============================================================================
# 5. ULOŽENÍ MODELU A METADAT
# =============================================================================


def test_saved_model(tmp_path):
    # Kontrolujeme existenci souborů i jejich obsah, nikoli jen přípony.
    project = make_project('classification', True)
    result = run_training(project)
    checkpoint = torch.load(tmp_path / 'class.pt', map_location='cpu', weights_only=True)
    metadata = joblib.load(tmp_path / 'project_metadata.pkl')
    bundle = result['bundle']
    assert checkpoint['num_classes'] == sum(bundle['sizes'])
    assert checkpoint['num_inputs'] == bundle['prep'].transform(project.data[project.inputs]).shape[1]
    assert checkpoint['hidden_layers'] == [8]
    assert checkpoint['activation_function'] == 'ReLU'
    for name, value in bundle['model'].state_dict().items():
        torch.testing.assert_close(checkpoint['model_state_dict'][name], value)
    assert metadata['inputs'] == project.inputs
    assert metadata['outputs'] == project.outputs
    assert metadata['task'] == project.task
    assert metadata['sizes'] == bundle['sizes']
    np.testing.assert_allclose(metadata['prep'].transform(project.data[project.inputs]),
                               bundle['prep'].transform(project.data[project.inputs]))


@pytest.mark.parametrize(
    'actual,predicted,errors,maximum',
    [
        ([2], [2], [0], 0),
        ([2], [1.5], [-0.5], 0.5),
        ([1, 3], [2.5, 2.5], [1.5, -0.5], 1.5),
        ([0, 0], [1, -1], [1, -1], 1),
    ],
)
def test_regression_errors(actual, predicted, errors, maximum):
    # Odchylky se nesmějí při více výstupech vzájemně vyrušit.
    assert regression_errors(actual, predicted) == (errors, maximum)


@pytest.mark.parametrize(
    'error,tolerance,expected',
    [
        (0, 1, 'regression_exact'),
        (0, 0, 'regression_exact'),
        (1e-10, 1, 'regression_acceptable'),
        (0.5, 1, 'regression_acceptable'),
        (1, 1, 'regression_acceptable'),
        (1.01, 1, 'regression_large'),
        (0.1, 0, 'regression_large'),
    ],
)
def test_regression_tag(error, tolerance, expected):
    assert regression_tag(error, tolerance) == expected


def test_small_error_does_not_display_as_zero():
    assert format_error(1e-10) != '0'
    assert format_error(0) == '0'


def detail(regression=True):
    gui = TrainingDetail.__new__(TrainingDetail)
    gui.status = Mock()
    gui.summary = Mock()
    gui.test_table = Mock()
    gui.test_table.insert.side_effect = ['row1', 'row2', 'row3']
    gui.regression = regression
    gui.lower_tolerance = DEFAULT_REGRESSION_LOWER_TOLERANCE
    gui.tolerance = DEFAULT_REGRESSION_TOLERANCE
    gui.regression_row_errors = {}
    gui.lower_tolerance_value = Mock()
    gui.lower_tolerance_value.get.return_value = str(gui.lower_tolerance)
    gui.tolerance_value = Mock()
    gui.tolerance_value.get.return_value = str(gui.tolerance)
    gui.tolerance_message = Mock()
    return gui


def result(rows):
    return {'losses': [1.0], 'test_loss': 1.0, 'metric': 'Test',
            'test_predictions': rows}


def row(actual, predicted, correct=None):
    return dict(inputs=[9], actual=actual, predicted=predicted, correct=correct)


def test_finish_regression_and_change_tolerance():
    gui = detail()
    gui.finish(result([
        row([1, 1], [1, 1]),
        row([2, 1], [1.5, 2]),
        row([1, 3], [2.5, 2.5]),
    ]))
    assert gui.test_table.insert.call_args_list == [
        call('', 'end', values=[1, 9, '1', '1', '1', '1', '0', '0', '0'],
             tags=('regression_exact',)),
        call('', 'end', values=[2, 9, '2', '1', '1.5', '2', '-0.5', '+1', '1'],
             tags=('regression_acceptable',)),
        call('', 'end', values=[3, 9, '1', '3', '2.5', '2.5', '+1.5', '-0.5', '1.5'],
             tags=('regression_large',)),
    ]

    gui.lower_tolerance_value.get.return_value = '1,0'
    gui.tolerance_value.get.return_value = '1,5'
    gui.apply_tolerance()
    assert gui.lower_tolerance == 1.0
    assert gui.tolerance == 1.5
    assert gui.test_table.item.call_args_list == [
        call('row1', tags=('regression_exact',)),
        call('row2', tags=('regression_exact',)),
        call('row3', tags=('regression_acceptable',)),
    ]
    assert gui.test_table.insert.call_count == 3


@pytest.mark.parametrize('invalid', ['', '-1', 'nan', 'inf', 'abc'])
@pytest.mark.parametrize('field', ['lower_tolerance_value', 'tolerance_value'])
def test_invalid_tolerance_keeps_colors(invalid, field):
    gui = detail()
    gui.regression_row_errors = {'row1': 0.5}
    getattr(gui, field).get.return_value = invalid
    gui.apply_tolerance()
    assert gui.lower_tolerance == DEFAULT_REGRESSION_LOWER_TOLERANCE
    assert gui.tolerance == DEFAULT_REGRESSION_TOLERANCE
    gui.test_table.item.assert_not_called()
    assert 'nezáporné' in gui.tolerance_message.config.call_args.kwargs['text']


@pytest.mark.parametrize(
    'error,lower,upper,expected',
    [
        (0, 0.1, 1, 'regression_exact'),
        (0.05, 0.1, 1, 'regression_exact'),
        (0.1, 0.1, 1, 'regression_exact'),
        (0.10001, 0.1, 1, 'regression_acceptable'),
        (1, 0.1, 1, 'regression_acceptable'),
        (1.00001, 0.1, 1, 'regression_large'),
        (0.5, 0.5, 0.5, 'regression_exact'),
        (0.50001, 0.5, 0.5, 'regression_large'),
    ],
)
def test_regression_tag_two_thresholds(error, lower, upper, expected):
    assert regression_tag(error, upper, lower) == expected


def test_reversed_tolerances_keep_colors():
    gui = detail()
    gui.regression_row_errors = {'row1': 0.5}
    gui.lower_tolerance_value.get.return_value = '2'
    gui.tolerance_value.get.return_value = '1'
    gui.apply_tolerance()
    assert gui.lower_tolerance == DEFAULT_REGRESSION_LOWER_TOLERANCE
    assert gui.tolerance == DEFAULT_REGRESSION_TOLERANCE
    gui.test_table.item.assert_not_called()
    assert 'nesmí být vyšší' in gui.tolerance_message.config.call_args.kwargs['text']


def test_equal_tolerances_are_valid():
    gui = detail()
    gui.regression_row_errors = {'row1': 0.5, 'row2': 0.6}
    gui.lower_tolerance_value.get.return_value = '0,5'
    gui.tolerance_value.get.return_value = '0,5'
    gui.apply_tolerance()
    assert gui.lower_tolerance == gui.tolerance == 0.5
    assert gui.test_table.item.call_args_list == [
        call('row1', tags=('regression_exact',)),
        call('row2', tags=('regression_large',)),
    ]


def test_classification_unchanged():
    gui = detail(False)
    gui.finish(result([
        row(['A'], ['A'], True),
        row(['A'], ['B'], False),
    ]))
    assert gui.test_table.insert.call_args_list == [
        call('', 'end', values=[1, 9, 'A', 'A', 'Správně'], tags=('correct',)),
        call('', 'end', values=[2, 9, 'A', 'B', 'Chybně'], tags=('wrong',)),
    ]


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_table_columns_and_mode(monkeypatch, task):
    # Konstruktor vyzkoušíme s náhradami Tk objektů, bez otevření okna.
    from lml.gui import training_detail as module

    monkeypatch.setattr(module.tk, 'Toplevel', Mock())
    for name in ('Frame', 'Label', 'Notebook'):
        monkeypatch.setattr(module.ttk, name, Mock())
    table = Mock()
    monkeypatch.setattr(TrainingDetail, 'table', table)
    TrainingDetail(Mock(), 5, SimpleNamespace(task=task, inputs=['X'], outputs=['Y', 'Z']))
    columns = table.call_args.args[2]
    assert columns[:6] == ['#', 'X: X', 'Skutečnost: Y', 'Skutečnost: Z',
                           'Predikce: Y', 'Predikce: Z']
    if task == 'regression':
        assert columns[6:] == ['Odchylka: Y', 'Odchylka: Z', 'Max. abs. chyba']
    else:
        assert columns[6:] == ['Výsledek']
    assert table.call_args.kwargs['regression'] == (task == 'regression')
