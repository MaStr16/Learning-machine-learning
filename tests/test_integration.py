import joblib
import numpy as np
import pandas as pd
import pytest
import torch

from lml.data.dataset import Project, load_data, clean
from lml.network.trainer import Model, train
from lml.gui.prediction_window import Predictor


# =============================================================================
# TESTOVACÍ DATA A IZOLACE PROJEKTU
# =============================================================================

@pytest.fixture(autouse=True)
def isolated_project(tmp_path, monkeypatch):
    # Modely a metadata nesmějí přepsat skutečné soubory aplikace.
    monkeypatch.chdir(tmp_path)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def make_dataset(task):
    # Jednoduché vztahy, které se síť může naučit.
    x = np.linspace(-1, 1, 80)
    df = pd.DataFrame({'X': x, 'Category': np.where(x > 0, 'A', 'B'),
                       'Unused': np.arange(len(x))})
    if task == 'classification':
        df['Y'] = np.where(x > 0, 'yes', 'no')
        df['Z'] = np.where(x > 0, 'high', 'low')
    else:
        df['Y'] = 2*x + 1
        df['Z'] = -3*x + 2
    return df


def make_project(df, outputs):
    # Stejně jako v úvodním okně není typ úlohy ještě vybrán.
    return Project(data=df, inputs=['X', 'Category'], outputs=outputs,
                   task=None, title='Vlastní predikce', heading='Výsledky',
                   button='Vypočítat', labels={'X': 'Hodnota', 'Category': 'Skupina',
                                              'Y': 'První', 'Z': 'Druhý'})


def run_training(project):
    # Pevné seedy a jednoduchá síť zajišťují opakovatelnost testů.
    return train(project, hidden_layers=[8], activation_function='ReLU',
                 epochs=150, learning_rate=0.03, optimizer='Adam',
                 loss_function='CrossEntropyLoss' if project.task == 'classification' else 'MSELoss',
                 test_size=0.2, random_seed_1=67, random_seed_2=69, show_plot=False)


# =============================================================================
# 1. KOMPLETNÍ PROCES OD SOUBORU K PREDIKCI (8 VARIANT)
# =============================================================================

@pytest.mark.parametrize('extension', ['csv', 'xlsx'])
@pytest.mark.parametrize('task', ['classification', 'regression'])
@pytest.mark.parametrize('multiple', [False, True])
def test_end_to_end(tmp_path, extension, task, multiple):
    # Vytvoříme skutečný CSV nebo Excel a načteme jej funkcí aplikace.
    path = tmp_path / f'dataset.{extension}'
    df = make_dataset(task)
    if extension == 'csv':
        df.to_csv(path, sep=';', index=False)
    else:
        df.to_excel(path, index=False)
    loaded = load_data(str(path))
    outputs = ['Y', 'Z'] if multiple else ['Y']
    project = make_project(loaded, outputs)

    # Základní kontrola dat ještě před ruční volbou typu úlohy.
    assert project.task is None
    assert list(clean(project).columns) == project.inputs + outputs
    project.task = task

    # Skutečné trénování a kontrola výsledků na testovací množině.
    result = run_training(project)
    assert len(result['losses']) == 150
    assert np.isfinite(result['losses']).all()
    assert result['losses'][-1] < result['losses'][0]
    assert len(result['test_predictions']) == 16
    assert np.isfinite(result['test_loss'])
    assert (tmp_path / 'class.pt').is_file()
    assert (tmp_path / 'project_metadata.pkl').is_file()

    # Predikujeme dva nové vstupy a kontrolujeme skutečný naučený vztah.
    predictor = Predictor(result['bundle'])
    for x, category in [(-0.75, 'B'), (0.75, 'A')]:
        predictions = predictor.predict({'X': str(x), 'Category': category})
        assert len(predictions) == len(outputs)
        if task == 'classification':
            expected = ['yes', 'high'] if x > 0 else ['no', 'low']
            for (value, probabilities), label in zip(predictions, expected):
                assert value == label
                assert sum(p for _, p in probabilities) == pytest.approx(1.0)
        else:
            expected = [2*x+1, -3*x+2]
            for (value, probabilities), target in zip(predictions, expected):
                assert value == pytest.approx(target, abs=0.25)
                assert probabilities == []


# =============================================================================
# 2. OBNOVENÍ ULOŽENÉHO MODELU A METADAT (2 VARIANTY)
# =============================================================================

@pytest.mark.parametrize('task', ['classification', 'regression'])
def test_saved_model_roundtrip(tmp_path, task):
    # Ověříme, že uložené soubory skutečně stačí k obnovení predikce.
    project = make_project(make_dataset(task), ['Y', 'Z'])
    project.task = task
    result = run_training(project)
    values = {'X': '0.75', 'Category': 'A'}
    original = Predictor(result['bundle']).predict(values)

    # Načítáme pouze vlastní důvěryhodné soubory vytvořené tímto testem.
    checkpoint = torch.load(tmp_path / 'class.pt', map_location='cpu', weights_only=True)
    metadata = joblib.load(tmp_path / 'project_metadata.pkl')
    model = Model(checkpoint['num_inputs'], checkpoint['num_classes'],
                  checkpoint['hidden_layers'], checkpoint['activation_function'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    restored_project = Project(data=pd.DataFrame(), **{key: metadata[key] for key in
        ['inputs', 'outputs', 'task', 'title', 'heading', 'button', 'labels']})
    restored = Predictor(dict(model=model, project=restored_project,
                              **{key: metadata[key] for key in ['prep', 'encoders', 'sizes', 'numeric']}))
    assert restored.predict(values) == original
    assert restored_project.title == project.title
    assert restored_project.heading == project.heading
    assert restored_project.button == project.button
    assert restored_project.labels == project.labels


# =============================================================================
# 3. NEPLATNÁ KONFIGURACE PO NAČTENÍ SOUBORU (2 VARIANTY)
# =============================================================================

@pytest.mark.parametrize('task', [None, 'regression'])
def test_invalid_project_does_not_save_model(tmp_path, task):
    # Textové výstupy lze načíst, ale nelze je použít pro regresi.
    # Bez zvoleného typu úlohy také nelze zahájit trénování.
    path = tmp_path / 'invalid.csv'
    make_dataset('classification').to_csv(path, index=False)
    project = make_project(load_data(str(path)), ['Y'])
    assert len(clean(project)) == 80
    project.task = task
    with pytest.raises(ValueError):
        run_training(project)
    assert not (tmp_path / 'class.pt').exists()
    assert not (tmp_path / 'project_metadata.pkl').exists()


# =============================================================================
# NÁVRAT NA VÝBĚR DAT (bez grafického displeje)
# =============================================================================

@pytest.mark.parametrize('running', [False, True])
def test_back_to_data_selection(running):
    from unittest.mock import Mock
    from lml.gui.training_window import TrainingGUI

    # Skutečné metody GUI, ale simulované objekty Tkinteru.
    gui = TrainingGUI.__new__(TrainingGUI)
    gui.root = Mock()
    gui.running = running
    gui.active = True
    gui.on_back = Mock()
    gui.poll_job = 'poll'
    gui.preview_job = 'preview'
    gui.prediction_window = Mock()
    gui.detail = Mock()
    gui.go_back()

    if running:
        # Během trénování návrat nesmí zrušit běžící úlohu.
        gui.on_back.assert_not_called()
        gui.root.after_cancel.assert_not_called()
        assert gui.active
    else:
        # Po návratu nesmějí zůstat staré callbacky ani pomocná okna.
        assert not gui.active
        assert gui.poll_job is None and gui.preview_job is None
        assert [c.args for c in gui.root.after_cancel.call_args_list] == [('poll',), ('preview',)]
        gui.prediction_window.destroy.assert_called_once()
        gui.detail.window.destroy.assert_called_once()
        gui.on_back.assert_called_once()
        # Opakovaný návrat ani opožděný poll už nesmí nic spustit.
        gui.go_back()
        gui.poll()
        gui.on_back.assert_called_once()
        gui.root.after.assert_not_called()


@pytest.mark.parametrize('task', ['classification', 'regression'])
def test_export_import_model(tmp_path, task):
    # Export musí fungovat bez původního datasetu a zachovat predikce.
    from lml.storage.model_io import export_model, import_model, rename_model
    project = make_project(make_dataset(task), ['Y', 'Z'])
    project.task = task
    bundle = run_training(project)['bundle']
    values = {'X':'0.75','Category':'A'}
    expected = Predictor(bundle).predict(values)
    path = tmp_path / 'model.lml'
    export_model(bundle, path)
    loaded = import_model(path)
    assert loaded['project'].data.empty
    assert Predictor(loaded).predict(values) == expected
    # Změna popisků nesmí změnit interní názvy ani predikci.
    renamed = rename_model(loaded, {'X':'Nový vstup','Y':'Nový výstup'}, 'Nový model','Nadpis','Predikovat')
    assert renamed['project'].inputs == project.inputs
    assert renamed['project'].labels['X'] == 'Nový vstup'
    assert renamed['project'].labels['Y'] == 'Nový výstup'
    assert Predictor(renamed).predict(values) == expected
    assert loaded['project'].labels == project.labels
    export_model(renamed,path)
    assert import_model(path)['project'].title == 'Nový model'


def test_import_invalid_version(tmp_path):
    from lml.storage.model_io import import_model
    path = tmp_path / 'invalid.lml'
    joblib.dump({'version': 999},path)
    with pytest.raises(ValueError,match='Nepodporovaný'):
        import_model(path)
