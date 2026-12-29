import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.model_selection import train_test_split

from lml.data.dataset import Project
from lml.network.trainer import train
from lml.network.predictor import Predictor


# =============================================================================
# TESTOVACÍ DATA A MODELY
# =============================================================================

@pytest.fixture(scope='module', params=['classification', 'regression'])
def bundle(request, tmp_path_factory):
    # Pro každý typ úlohy vytvoříme model se dvěma výstupy.
    # Modely ukládáme mimo skutečný projekt a trénujeme pouze na CPU.
    x = np.linspace(-1, 1, 60)
    df = pd.DataFrame({'X': x, 'Category': np.where(x > 0, 'A', 'B')})
    # Řádek 1 patří při seedu 69 do trénovací množiny. Díky skutečné
    # chybějící kategorii se OneHotEncoder naučí i kategorii '(missing)'.
    df.loc[1, 'Category'] = np.nan
    task = request.param
    if task == 'classification':
        df['Y'] = np.where(x > 0, 'yes', 'no')
        df['Z'] = np.array(['one', 'two', 'three'] * 20)
    else:
        df['Y'] = 2*x + 1
        df['Z'] = -3*x + 2
    project = Project(data=df, inputs=['X', 'Category'], outputs=['Y', 'Z'],
                      task=task, title='Test', heading='Test', button='Predict', labels={})
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with pytest.MonkeyPatch.context() as mp:
            mp.chdir(tmp_path_factory.mktemp('prediction'))
            result = train(project, hidden_layers=[8], epochs=5,
                           random_seed_1=67, random_seed_2=69,
                           loss_function='CrossEntropyLoss' if task == 'classification' else 'MSELoss')
        yield result['bundle']
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def values():
    # Vstupy mají stejný formát jako hodnoty získané z Tkinteru.
    return {'X': '0.5', 'Category': 'A'}


# =============================================================================
# 1. VÝSTUPY A INTERPRETACE PREDIKCE
# =============================================================================

def test_prediction_outputs(bundle, values):
    # Každý výstupní sloupec musí mít právě jednu predikci.
    # Klasifikace vrací známou třídu, regrese konečné číslo bez softmaxu.
    results = Predictor(bundle).predict(values)
    assert len(results) == len(bundle['project'].outputs) == 2
    for i, (value, probabilities) in enumerate(results):
        if bundle['project'].task == 'classification':
            assert value in bundle['encoders'][i].classes_
            assert len(probabilities) == bundle['sizes'][i]
        else:
            assert isinstance(value, float)
            assert np.isfinite(value)
            assert probabilities == []


def test_softmax_or_raw_output(bundle, values):
    # Porovnáme predikci s přímým výpočtem modelu.
    # Softmax se musí počítat samostatně pro každý klasifikační výstup.
    # U regrese se nesmí aplikovat žádný softmax.
    row = pd.DataFrame([{'X': 0.5, 'Category': 'A'}])
    x = torch.tensor(bundle['prep'].transform(row), dtype=torch.float32)
    with torch.no_grad():
        raw = bundle['model'](x)[0]
    results = Predictor(bundle).predict(values)
    if bundle['project'].task == 'classification':
        for (value, probabilities), part, encoder in zip(
                results, raw.split(bundle['sizes']), bundle['encoders']):
            labels, probs = zip(*probabilities)
            assert list(labels) == list(encoder.classes_)
            assert all(0 <= p <= 1 for p in probs)
            assert sum(probs) == pytest.approx(1.0)
            np.testing.assert_allclose(probs, torch.softmax(part, 0).numpy(), rtol=1e-6)
            assert value == labels[int(np.argmax(probs))]
    else:
        np.testing.assert_allclose([v for v, _ in results], raw.numpy())


# =============================================================================
# 2. VALIDACE UŽIVATELSKÝCH VSTUPŮ
# =============================================================================

@pytest.mark.parametrize('invalid', ['abc', 'NaN', 'inf', '-inf'])
def test_invalid_numeric_input(bundle, values, invalid):
    # Nečíselný text a textové NaN či nekonečno musí být odmítnuty.
    # Prázdný text je naopak povolen jako chybějící vstup.
    values['X'] = invalid
    with pytest.raises(ValueError):
        Predictor(bundle).predict(values)

def test_decimal_comma(bundle, values):
    # Česká desetinná čárka musí dát stejnou predikci jako desetinná tečka.
    predictor = Predictor(bundle)
    expected = predictor.predict(values)
    values['X'] = '0,5'
    assert predictor.predict(values) == expected


def test_unknown_category(bundle, values):
    # OneHotEncoder s handle_unknown='ignore' zakóduje neznámou kategorii nulami.
    # Predikce nesmí selhat a encoder se nesmí dodatečně učit novou kategorii.
    encoder = bundle['prep'].named_transformers_['category'].named_steps['onehotencoder']
    before = encoder.categories_[0].copy()
    values['Category'] = 'UNKNOWN'
    encoded = encoder.transform([['UNKNOWN']])
    assert np.count_nonzero(encoded) == 0
    results = Predictor(bundle).predict(values)
    assert len(results) == 2
    assert np.isfinite([p for _, probs in results for _, p in probs]).all()
    if bundle['project'].task == 'regression':
        assert np.isfinite([v for v, _ in results]).all()
    np.testing.assert_array_equal(encoder.categories_[0], before)


# =============================================================================
# 3. PŘEDZPRACOVÁNÍ A OPAKOVATELNOST
# =============================================================================

def test_preprocessing_used(bundle, values, monkeypatch):
    # Zachytíme skutečný tensor předaný modelu a ověříme, že odpovídá
    # transformaci původním scalerem a encoderem z trénování.
    prep = bundle['prep']
    expected = prep.transform(pd.DataFrame([{'X': 0.5, 'Category': 'A'}]))
    captured = []
    hook = bundle['model'].register_forward_pre_hook(
        lambda model, args: captured.append(args[0].detach().clone()))
    def forbidden_fit(*args, **kwargs):
        pytest.fail('Při predikci se předzpracování nesmí znovu učit.')
    monkeypatch.setattr(prep, 'fit', forbidden_fit)
    monkeypatch.setattr(prep, 'fit_transform', forbidden_fit)
    try:
        Predictor(bundle).predict(values)
    finally:
        hook.remove()
    assert len(captured) == 1
    torch.testing.assert_close(captured[0], torch.tensor(expected, dtype=torch.float32))


def test_repeated_prediction(bundle, values):
    # Opakovaná predikce musí být stejná a nesmí měnit váhy ani biasy.
    predictor = Predictor(bundle)
    before = {k: v.clone() for k, v in bundle['model'].state_dict().items()}
    expected = predictor.predict(values)
    for _ in range(3):
        assert predictor.predict(values) == expected
    for k, v in bundle['model'].state_dict().items():
        torch.testing.assert_close(v, before[k], rtol=0, atol=0)


def test_nonfinite_model_output(bundle, values, monkeypatch):
    # Pokud model vrátí NaN, Predictor musí odmítnout neplatnou predikci.
    monkeypatch.setattr(bundle['model'], 'forward',
                        lambda x: torch.full((len(x), sum(bundle['sizes'])), float('nan')))
    with pytest.raises(ValueError, match='Neplatná predikce'):
        Predictor(bundle).predict(values)

# =============================================================================
# 4. PREDIKCE S NEÚPLNÝMI VSTUPY
# =============================================================================

def assert_imputed_input(bundle, values, completed, monkeypatch):
    # Očekávaný tensor vytvoříme z ručně doplněných hodnot.
    # Zachytíme zároveň tabulku před předzpracováním i skutečný vstup sítě.
    prep = bundle['prep']
    expected = prep.transform(pd.DataFrame([completed]))
    original_transform = prep.transform
    rows = []
    tensors = []

    def capture_transform(row):
        rows.append(row.copy(deep=True))
        return original_transform(row)

    def forbidden_fit(*args, **kwargs):
        pytest.fail('Při predikci se předzpracování nesmí znovu učit.')

    monkeypatch.setattr(prep, 'transform', capture_transform)
    # Stejně jako scaler a encoder se ani imputery nesmějí znovu učit.
    for component in [prep, *prep.named_transformers_.values()]:
        monkeypatch.setattr(component, 'fit', forbidden_fit)
        monkeypatch.setattr(component, 'fit_transform', forbidden_fit)
        for step in getattr(component, 'named_steps', {}).values():
            monkeypatch.setattr(step, 'fit', forbidden_fit)
            monkeypatch.setattr(step, 'fit_transform', forbidden_fit)

    hook = bundle['model'].register_forward_pre_hook(
        lambda model, args: tensors.append(args[0].detach().clone()))
    try:
        result = Predictor(bundle).predict(values)
    finally:
        hook.remove()

    assert len(rows) == len(tensors) == 1
    assert list(rows[0].columns) == bundle['project'].inputs
    for column, value in values.items():
        if pd.isna(value) or (isinstance(value, str) and not value.strip()):
            assert pd.isna(rows[0].loc[0, column])
    assert torch.isfinite(tensors[0]).all()
    torch.testing.assert_close(tensors[0], torch.tensor(expected, dtype=torch.float32))
    return result


@pytest.mark.parametrize('missing', ['', ' ', None, np.nan])
def test_missing_numeric_input(bundle, values, missing, monkeypatch):
    # Chybějící číslo se doplní mediánem trénovacích dat, nikoli nulou
    # nebo mediánem vypočteným z právě zadávaných hodnot.
    numeric = bundle['prep'].named_transformers_['numeric']
    imputer = numeric.named_steps['simpleimputer']
    data = bundle['project'].data
    train_indices, _ = train_test_split(np.arange(len(data)), test_size=0.2,
                                        random_state=69)
    median = float(data['X'].iloc[train_indices].median())
    assert imputer.strategy == 'median'
    assert imputer.statistics_[0] == pytest.approx(median)

    predictor = Predictor(bundle)
    expected = predictor.predict({'X': median, 'Category': values['Category']})
    values['X'] = missing
    actual = assert_imputed_input(bundle, values,
                                   {'X': median, 'Category': values['Category']},
                                   monkeypatch)
    assert actual == expected


@pytest.mark.parametrize('missing', ['', ' ', None, np.nan])
def test_missing_categorical_input(bundle, values, missing, monkeypatch):
    # Chybějící kategorie musí být nahrazena právě kategorií '(missing)'.
    # Ověříme, že nejde pouze o vektor nul pro neznámou kategorii.
    category = bundle['prep'].named_transformers_['category']
    imputer = category.named_steps['simpleimputer']
    encoder = category.named_steps['onehotencoder']
    assert imputer.strategy == 'constant'
    assert imputer.statistics_[0] == '(missing)'
    assert '(missing)' in encoder.categories_[0]
    encoded = encoder.transform([['(missing)']])
    assert np.count_nonzero(encoded) == 1
    assert encoded[0, list(encoder.categories_[0]).index('(missing)')] == 1

    predictor = Predictor(bundle)
    expected = predictor.predict({'X': values['X'], 'Category': '(missing)'})
    values['Category'] = missing
    actual = assert_imputed_input(bundle, values,
                                   {'X': float(values['X']), 'Category': '(missing)'},
                                   monkeypatch)
    assert actual == expected


@pytest.mark.parametrize('column', ['X', 'Category'])
def test_missing_input_key(bundle, values, column):
    # Vynechaný klíč má stejný význam jako prázdná vstupní hodnota.
    predictor = Predictor(bundle)
    values[column] = ''
    expected = predictor.predict(values)
    del values[column]
    assert predictor.predict(values) == expected


@pytest.mark.parametrize('missing', ['', ' ', None, np.nan])
def test_all_inputs_missing(bundle, missing):
    # Predikce bez jediného zadaného vstupu musí být odmítnuta.
    with pytest.raises(ValueError, match='Zadejte alespoň jednu vstupní hodnotu'):
        Predictor(bundle).predict({'X': missing, 'Category': missing})


def test_empty_input_dictionary(bundle):
    # Zcela prázdný slovník se rovněž odmítne.
    with pytest.raises(ValueError, match='Zadejte alespoň jednu vstupní hodnotu'):
        Predictor(bundle).predict({})


def test_all_inputs_missing_mixed(bundle):
    # Každé pole může být prázdné jiným způsobem.
    with pytest.raises(ValueError, match='Zadejte alespoň jednu vstupní hodnotu'):
        Predictor(bundle).predict({'X': None, 'Category': '  '})


# =============================================================================
# 5. PREDIKCE S NEÚPLNÝMI VSTUPY PO EXPORTU A IMPORTU
# =============================================================================

@pytest.mark.parametrize('values', [{'Category': 'A'}, {'X': '0.5'}])
def test_missing_input_after_model_import(bundle, values, tmp_path):
    # Importovaný model již nemá původní dataset. Musí přesto zachovat
    # naučené imputery i predikci s jedním vynechaným vstupem.
    from lml.storage.model_io import export_model, import_model

    expected = Predictor(bundle).predict(values)
    path = tmp_path / 'model.lml'
    export_model(bundle, path)
    restored = import_model(path)

    assert restored['project'].data.empty
    for name in ['numeric', 'category']:
        original_imputer = bundle['prep'].named_transformers_[name].named_steps['simpleimputer']
        restored_imputer = restored['prep'].named_transformers_[name].named_steps['simpleimputer']
        np.testing.assert_array_equal(restored_imputer.statistics_, original_imputer.statistics_)
    assert Predictor(restored).predict(values) == expected
