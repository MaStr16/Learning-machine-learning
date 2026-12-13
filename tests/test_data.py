import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from lml.data.dataset import Project, load_data, clean

# =============================================================================
# TESTOVACÍ DATA (FIXTURES)
# =============================================================================

# Vytvoření jednoduchého testovacího datasetu.
# Obsahuje 6 řádků a 3 sloupce:
# Income  - číselný vstup
# Country - kategoriální vstup
# LE      - číselný výstup
#
# Každý test, který využívá tuto fixture, dostane vlastní dataset.

@pytest.fixture
def data():
    return pd.DataFrame({
        'Income': [10, 20, 30, 40, 50, 60],
        'Country': ['A', 'B', 'A', 'B', 'A', 'B'],
        'LE': [60, 65, 70, 75, 80, 85]
    })


# Vytvoření testovací konfigurace projektu.
# Jako vstupy používáme Income a Country.
# Jako výstup používáme LE.
# Typ úlohy je nastaven na regresi.

@pytest.fixture
def project(data):
    return Project(
        data=data,
        inputs=['Income', 'Country'],
        outputs=['LE'],
        task='regression',
        title='Test',
        heading='Test',
        button='Predict',
        labels={}
    )


# =============================================================================
# 1. NAČÍTÁNÍ DAT (LOADING DATA)
# =============================================================================

# -----------------------------------------------------------------------------
# 1–3. Načítání CSV s různými oddělovači
# -----------------------------------------------------------------------------
# Ověřujeme, zda aplikace správně načte CSV soubory,
# které používají různé oddělovače jednotlivých hodnot:
# - čárku
# - středník
# - tabulátor

@pytest.mark.parametrize('separator', [',', ';', '\t'])
def test_load_csv(tmp_path, data, separator):
    path = tmp_path / 'data.csv'
    data.to_csv(path, sep=separator, index=False)

    assert_frame_equal(
        load_data(str(path), separator=separator),
        data
    )


# -----------------------------------------------------------------------------
# 4. Automatická detekce oddělovače CSV
# -----------------------------------------------------------------------------
# Ověřujeme, zda aplikace dokáže sama rozpoznat oddělovač,
# aniž by jej uživatel musel ručně nastavit.
#
# Vytvoříme CSV se středníkem a při načítání oddělovač nezadáme.

def test_csv_auto_separator(tmp_path, data):
    path = tmp_path / 'data.csv'
    data.to_csv(path, sep=';', index=False)

    assert_frame_equal(load_data(str(path)), data)


# -----------------------------------------------------------------------------
# 5. Desetinná čárka v CSV
# -----------------------------------------------------------------------------
# Ověřujeme podporu českého formátu desetinných čísel.
#
# Hodnoty 1,5 a 2,5 musí být načteny jako čísla 1.5 a 2.5,
# nikoliv jako textové řetězce.

def test_csv_decimal_comma(tmp_path):
    path = tmp_path / 'data.csv'
    path.write_text('X;Y\n1,5;2,5\n', encoding='utf-8')

    result = load_data(
        str(path),
        separator=';',
        decimal=','
    )

    assert result.iloc[0].tolist() == [1.5, 2.5]


# -----------------------------------------------------------------------------
# 6. Načítání Excelu
# -----------------------------------------------------------------------------
# Ověřujeme, zda aplikace správně načte soubor ve formátu XLSX.
#
# Vytvoříme dočasný Excel a porovnáme načtená data
# s původním datasetem.

def test_load_excel(tmp_path, data):
    path = tmp_path / 'data.xlsx'
    data.to_excel(path, index=False)

    assert_frame_equal(load_data(str(path)), data)


# -----------------------------------------------------------------------------
# 7. Výběr konkrétního listu Excelu
# -----------------------------------------------------------------------------
# Vytvoříme Excel obsahující dva různé listy.
# První list obsahuje pouze jeden řádek.
# Druhý list obsahuje celý dataset.
#
# Ověřujeme, že aplikace načte skutečně požadovaný list,
# nikoliv automaticky první list souboru.

def test_excel_sheet(tmp_path, data):
    path = tmp_path / 'data.xlsx'

    with pd.ExcelWriter(path) as writer:
        data.iloc[:1].to_excel(
            writer,
            sheet_name='First',
            index=False
        )

        data.to_excel(
            writer,
            sheet_name='Second',
            index=False
        )

    assert_frame_equal(
        load_data(str(path), sheet='Second'),
        data
    )


# -----------------------------------------------------------------------------
# 8. Načítání neexistujícího souboru
# -----------------------------------------------------------------------------
# Ověřujeme, že při pokusu o načtení neexistujícího souboru
# vznikne odpovídající výjimka FileNotFoundError.
#
# Test projde pouze tehdy, pokud je tato výjimka vyvolána.

def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(str(tmp_path / 'missing.csv'))


# -----------------------------------------------------------------------------
# 9. Načítání prázdného CSV
# -----------------------------------------------------------------------------
# Ověřujeme chování aplikace při načítání zcela prázdného souboru.
#
# Očekáváme výjimku EmptyDataError, protože soubor
# neobsahuje žádná data ani názvy sloupců.

def test_empty_csv(tmp_path):
    path = tmp_path / 'empty.csv'
    path.touch()

    with pytest.raises(pd.errors.EmptyDataError):
        load_data(str(path), separator=',')


# =============================================================================
# 2. ČIŠTĚNÍ A VALIDACE DAT (DATA CLEANING)
# =============================================================================

# -----------------------------------------------------------------------------
# 10. Zachování pouze vybraných sloupců
# -----------------------------------------------------------------------------
# Do datasetu přidáme nepotřebný sloupec Unused.
#
# Ověřujeme, že funkce clean() zachová pouze sloupce,
# které uživatel vybral jako vstupy nebo výstupy.

def test_selected_columns(project):
    project.data['Unused'] = 1

    assert list(clean(project).columns) == [
        'Income',
        'Country',
        'LE'
    ]


# -----------------------------------------------------------------------------
# 11. Zachování původního datasetu
# -----------------------------------------------------------------------------
# Ověřujeme, že čištění dat nemění původní dataset.
#
# Vytvoříme jeho nezávislou kopii a po zavolání funkce
# clean() porovnáme původní data s touto kopií.
#
# To umožňuje například opakované trénování modelu
# nad stejným původním datasetem.

def test_original_data_unchanged(project):
    original = project.data.copy(deep=True)

    clean(project)

    assert_frame_equal(project.data, original)


# -----------------------------------------------------------------------------
# 12. Odstranění řádků s chybějícím výstupem
# -----------------------------------------------------------------------------
# Jeden řádek nebude obsahovat požadovanou výstupní hodnotu.
#
# Takový řádek nelze v našem modelu využít pro učení
# s učitelem, protože neznáme jeho správný výstup.
#
# Ověřujeme, že:
# - počet řádků klesne ze 6 na 5,
# - žádný výstup neobsahuje NaN,
# - řádek s původním indexem 0 byl odstraněn.

def test_missing_output_removed(project):
    project.data.loc[0, 'LE'] = np.nan

    result = clean(project)

    assert len(result) == 5
    assert result['LE'].notna().all()
    assert 0 not in result.index


# -----------------------------------------------------------------------------
# 13. Zachování řádků s chybějícím vstupem
# -----------------------------------------------------------------------------
# Na rozdíl od chybějícího výstupu nemusí chybějící vstup
# znamenat odstranění celého řádku.
#
# Chybějící vstup může být později doplněn například mediánem.
#
# Ověřujeme, že:
# - dataset stále obsahuje všech 6 řádků,
# - chybějící hodnota zůstala zachována jako NaN.

def test_missing_input_preserved(project):
    project.data.loc[0, 'Income'] = np.nan

    result = clean(project)

    assert len(result) == 6
    assert pd.isna(result.loc[0, 'Income'])


# -----------------------------------------------------------------------------
# 14. Nahrazení nekonečné hodnoty
# -----------------------------------------------------------------------------
# Neuronová síť ani normalizace nemohou bezpečně pracovat
# s nekonečnými hodnotami.
#
# Do datasetu vložíme kladné nekonečno (np.inf).
# Ověřujeme, že je nahrazeno chybějící hodnotou (NaN),
# kterou lze později vhodně zpracovat.

def test_infinite_input_replaced(project):
    project.data['Income'] = project.data['Income'].astype(float)
    project.data.loc[0, 'Income'] = np.inf

    assert pd.isna(clean(project).loc[0, 'Income'])


# -----------------------------------------------------------------------------
# 15. Převod číselných vstupů na desetinná čísla
# -----------------------------------------------------------------------------
# Ověřujeme, že číselné vstupy jsou převedeny na datový typ
# float, i když původně obsahovaly pouze celá čísla.
#
# Tím se sjednocuje datový typ pro další zpracování.

def test_numeric_input_float(project):
    assert pd.api.types.is_float_dtype(
        clean(project)['Income']
    )


# -----------------------------------------------------------------------------
# 16. Sjednocení kategoriálních hodnot
# -----------------------------------------------------------------------------
# Kategoriální sloupec může obsahovat kombinaci textových
# a číselných hodnot.
#
# Ověřujeme, že číselná hodnota 2 v kategoriálním sloupci
# bude převedena na textový řetězec '2'.
#
# Tím předcházíme problémům při následném kódování kategorií.

def test_categorical_input_string(project):
    project.data['Country'] = pd.Series(
        ['A', 2, 'A', 'B', 'A', 'B'],
        dtype=object
    )

    assert clean(project).loc[1, 'Country'] == '2'


# -----------------------------------------------------------------------------
# 17. Odmítnutí zcela prázdného vstupního sloupce
# -----------------------------------------------------------------------------
# Všechny hodnoty ve vstupním sloupci Income nahradíme NaN.
#
# Takový sloupec neposkytuje žádnou informaci a nelze
# z něj vypočítat například medián pro doplnění hodnot.
#
# Očekáváme výjimku ValueError obsahující text 'Prázdný vstup'.

def test_empty_input_rejected(project):
    project.data['Income'] = np.nan

    with pytest.raises(ValueError, match='Prázdný vstup'):
        clean(project)


# -----------------------------------------------------------------------------
# 18. Nedostatečný počet řádků
# -----------------------------------------------------------------------------
# Současná aplikace vyžaduje minimálně čtyři datové řádky.
#
# Dataset zmenšíme na pouhé tři řádky a ověříme,
# že jej aplikace odmítne.
#
# Jde o minimální technický požadavek aplikace,
# nikoliv o dostatečné množství dat pro kvalitní model.

def test_too_few_rows(project):
    project.data = project.data.iloc[:3]

    with pytest.raises(ValueError, match='čtyři'):
        clean(project)


# -----------------------------------------------------------------------------
# 19. Výběr neexistujícího sloupce
# -----------------------------------------------------------------------------
# Do konfigurace vstupů přidáme sloupec Unknown,
# který se ve skutečném datasetu nenachází.
#
# Ověřujeme, že aplikace neplatný výběr odmítne
# vyvoláním výjimky KeyError.

def test_missing_column(project):
    project.inputs.append('Unknown')

    with pytest.raises(KeyError):
        clean(project)


# -----------------------------------------------------------------------------
# 20. Neplatný výstup regresní úlohy
# -----------------------------------------------------------------------------
# Regresní model musí pracovat s číselnými výstupy.
#
# Všechny výstupní hodnoty nahradíme textem 'invalid',
# který nelze převést na číslo.
#
# Ověřujeme, že funkce clean() takový dataset odmítne.

def test_invalid_regression_output(project):
    project.data['LE'] = ['invalid'] * 6

    with pytest.raises(ValueError):
        clean(project)


# -----------------------------------------------------------------------------
# 21. Převod textových čísel na číselné výstupy
# -----------------------------------------------------------------------------
# Číselné hodnoty mohou být v Excelu nebo CSV uloženy jako text.
#
# Například '60' místo čísla 60.
#
# Ověřujeme, že funkce clean() dokáže takové hodnoty
# převést zpět na číselný datový typ a umožnit jejich
# využití při regresi.

def test_numeric_regression_output(project):
    project.data['LE'] = project.data['LE'].astype(str)

    assert pd.api.types.is_numeric_dtype(
        clean(project)['LE']
    )

# 22. Před výběrem typu úlohy nesmí být textové výstupy odmítnuty.
def test_unselected_task_preserves_text_output(project):
    project.task = None
    project.data['LE'] = ['A', 'B'] * 3
    assert clean(project)['LE'].tolist() == ['A', 'B'] * 3


# 23. Klasifikace umožňuje textové výstupní třídy.
def test_classification_text_output(project):
    project.task = 'classification'
    project.data['LE'] = ['A', 'B'] * 3
    assert clean(project)['LE'].tolist() == ['A', 'B'] * 3


# 24. Neplatný typ úlohy nesmí projít validací.
def test_invalid_task(project):
    project.task = 'unknown'
    with pytest.raises(ValueError, match='Neplatný typ úlohy'):
        clean(project)
