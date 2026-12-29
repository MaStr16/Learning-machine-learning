import numpy as np
import pandas as pd
import pytest
import torch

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
    # Prázdný text, nečíselný text a nekonečné hodnoty musí být odmítnuty.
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

@pytest.mark.parametrize('missing', ['', ' ', None, np.nan])
def test_missing_numeric_input(bundle, values, missing):
    # Chybějící numerická hodnota musí být nahrazena mediánem
    # vypočítaným z trénovacích dat.

    predictor = Predictor(bundle)

    imputer = (
        bundle['prep']
        .named_transformers_['numeric']
        .named_steps['simpleimputer']
    )

    median = float(imputer.statistics_[0])

    values['X'] = str(median)
    expected = predictor.predict(values)

    values['X'] = missing
    actual = predictor.predict(values)

    assert actual == expected


@pytest.mark.parametrize('missing', ['', ' ', None, np.nan])
def test_missing_categorical_input(bundle, values, missing):
    # Chybějící kategoriální hodnota musí být nahrazena
    # speciální kategorií (missing).

    predictor = Predictor(bundle)

    values['Category'] = '(missing)'
    expected = predictor.predict(values)

    values['Category'] = missing
    actual = predictor.predict(values)

    assert actual == expected


@pytest.mark.parametrize('column', ['X', 'Category'])
def test_missing_input_key(bundle, values, column):
    # Chybějící klíč musí mít stejný význam
    # jako prázdná vstupní hodnota.

    predictor = Predictor(bundle)

    values[column] = ''
    expected = predictor.predict(values)

    del values[column]
    actual = predictor.predict(values)

    assert actual == expected


@pytest.mark.parametrize('missing', ['', ' ', None, np.nan])
def test_all_inputs_missing(bundle, missing):
    # Predikce bez jediného zadaného vstupu
    # musí být odmítnuta.

    values = {
        'X': missing,
        'Category': missing
    }

    with pytest.raises(
        ValueError,
        match='Zadejte alespoň jednu vstupní hodnotu'
    ):
        Predictor(bundle).predict(values)


def test_empty_input_dictionary(bundle):
    # Zcela prázdný slovník musí být odmítnut.

    with pytest.raises(
        ValueError,
        match='Zadejte alespoň jednu vstupní hodnotu'
    ):
        Predictor(bundle).predict({})