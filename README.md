# Learning Machine Learning (LML)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-blue)
![pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

**Interaktivní výuková aplikace pro tvorbu, trénování, vizualizaci a pochopení neuronových sítí.**

Learning Machine Learning (LML) je vzdělávací projekt, jehož cílem je přiblížit principy strojového učení studentům, učitelům a dalším zájemcům o umělou inteligenci.

Aplikace umožňuje vytvářet a trénovat vlastní neuronové sítě nad libovolnými vhodně strukturovanými daty, experimentovat s jejich architekturou a trénovacími parametry, sledovat průběh učení a následně využívat natrénované modely k predikcím.

Hlavním cílem projektu není pouze vytvoření funkčního modelu, ale především pochopení principů, na kterých neuronové sítě fungují, a to bez nutnosti znalosti programování.

## Cíle projektu

- Zpřístupnit strojové učení začátečníkům.
- Názorně demonstrovat principy fungování umělých neuronových sítí.
- Umožnit experimentování s architekturou sítí a parametry trénování.
- Vizualizovat strukturu neuronových sítí a průběh jejich učení.
- Propojit teoretické znalosti s praktickými aplikacemi.
- Vytvořit univerzální nástroj využitelný při výuce informatiky.
- Podporovat samostatné objevování zákonitostí strojového učení.

## Současná funkcionalita

### Práce s daty

Aplikace umožňuje trénování neuronových sítí nad vlastními tabulkovými daty.

- Import datových sad ve formátu CSV a Excel.
- Uživatelský výběr vstupních a výstupních sloupců.
- Podpora numerických a kategoriálních dat.
- Automatické předzpracování dat.
- Zpracování chybějících hodnot.
- Standardizace numerických hodnot.
- Kódování kategoriálních hodnot pomocí One-Hot Encoding.
- Rozdělení dat na trénovací a testovací množinu.
- Podpora více vstupních i výstupních proměnných.

### Podporované úlohy strojového učení

| Typ úlohy | Popis | Stav |
|---|---|---|
| Klasifikace | Předpovídání kategoriálních hodnot | Implementováno |
| Regrese | Předpovídání numerických hodnot | Implementováno |
| Vícevýstupová klasifikace | Predikce více kategoriálních proměnných | Implementováno |
| Vícevýstupová regrese | Predikce více numerických proměnných | Implementováno |
| Klasifikace obrázků | Rozpoznávání obrazových dat | Plánováno |
| Učení bez učitele | Hledání struktur v neoznačených datech | Zvažováno |

### Konfigurace neuronové sítě

Uživatel může vytvářet vlastní plně propojené neuronové sítě (Multilayer Perceptron, MLP) a experimentovat s jejich nastavením.

Mezi nastavitelné parametry patří:

- Počet skrytých vrstev.
- Počet neuronů v jednotlivých vrstvách.
- Aktivační funkce.
- Počet epoch.
- Rychlost učení (Learning Rate).
- Optimalizátor (Optimizer).
- Ztrátová funkce (Loss Function).
- Poměr trénovacích a testovacích dat.
- Náhodné seedy pro reprodukovatelnost experimentů.

#### Podporované aktivační funkce

- ReLU
- Sigmoid
- Tanh
- Leaky ReLU
- ELU
- GELU
- Identity

#### Podporované optimalizátory

- Adam
- AdamW
- SGD
- RMSprop
- Adagrad

#### Podporované ztrátové funkce

- Cross-Entropy Loss
- Negative Log-Likelihood Loss
- Mean Squared Error (MSE)
- Mean Absolute Error (L1 Loss)

### Vizualizace architektury neuronové sítě

Ještě před zahájením trénování aplikace zobrazuje dynamický náhled vytvářené neuronové sítě.

Vizualizace zohledňuje:

- Počet vstupních neuronů.
- Počet skrytých vrstev.
- Počet neuronů v jednotlivých vrstvách.
- Počet výstupních neuronů.
- Propojení jednotlivých vrstev.
- Zvolenou aktivační funkci.
- Způsob reprezentace vstupních a výstupních dat.

Náhled se automaticky aktualizuje při změně relevantních parametrů.

### Trénování a vyhodnocování modelu

Během trénování může uživatel sledovat průběh učení neuronové sítě a vývoj hodnoty ztrátové funkce.

Aplikace poskytuje:

- Průběžné informace o stavu trénování.
- Graf vývoje hodnoty Loss.
- Přehled hodnot Loss v jednotlivých epochách.
- Vyhodnocení modelu na testovacích datech.
- Přesnost klasifikace (Accuracy).
- Průměrnou absolutní chybu u regresních úloh (MAE).
- Porovnání skutečných a predikovaných hodnot.
- Detailní přehled jednotlivých testovacích vzorků.

### Interaktivní predikční aplikace

Po dokončení trénování je automaticky vytvořeno grafické rozhraní pro praktické využití natrénovaného modelu.

Uživatel může zadávat nové vstupní hodnoty a získávat predikce neuronové sítě.

Predikční rozhraní podporuje:

- Zadávání numerických hodnot.
- Výběr kategoriálních hodnot.
- Klasifikační i regresní predikce.
- Zobrazení predikovaných pravděpodobností jednotlivých tříd.
- Více výstupních proměnných.
- Vlastní pojmenování vstupních a výstupních polí.
- Vlastní název aplikace, nadpis a text predikčního tlačítka.

Díky tomu lze nad různými datovými sadami vytvářet vlastní jednoduché aplikace využívající strojové učení.

### Import a export modelů

Natrénované modely lze exportovat a následně importovat prostřednictvím nativního formátu `.lml`.

Exportovaný model obsahuje informace potřebné k jeho opětovnému použití bez nutnosti dalšího trénování:

- Architekturu neuronové sítě.
- Natrénované váhy a biasy.
- Parametry předzpracování dat.
- Informace o kódování výstupních hodnot.
- Definice vstupních a výstupních proměnných.
- Typ úlohy strojového učení.
- Konfiguraci predikčního rozhraní.

Původní trénovací datová sada není součástí exportovaného modelu.

Při importu lze upravit názvy vstupních a výstupních polí i další prvky predikčního rozhraní.

V budoucnu je plánována podpora dalších formátů, které umožní využívat natrénované modely také mimo prostředí aplikace LML.

**Bezpečnostní upozornění:** Současný formát využívá serializaci Python objektů. Importujte pouze modely z důvěryhodných zdrojů.

## Instalace a spuštění

### 1. Stažení projektu

```bash
git clone https://github.com/MaStr16/Learning-machine-learning.git
cd Learning-machine-learning
```

### 2. Vytvoření virtuálního prostředí

```bash
python -m venv .venv
```

Aktivace virtuálního prostředí ve Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

Aktivace v Linuxu nebo macOS:

```bash
source .venv/bin/activate
```

### 3. Instalace závislostí

```bash
python -m pip install -r requirements.txt
```

Aplikace rovněž vyžaduje funkční instalaci knihovny Tkinter, která je běžně součástí distribuce Pythonu. Na některých systémech může být nutné ji doinstalovat samostatně.

### 4. Spuštění aplikace

```bash
python main.py
```

## Práce s aplikací

1. Spusťte aplikaci.
2. Vyberte datovou sadu ve formátu CSV nebo Excel.
3. Určete vstupní a výstupní proměnné.
4. Zvolte klasifikaci nebo regresi.
5. Nastavte vzhled výsledného predikčního rozhraní.
6. Nakonfigurujte architekturu neuronové sítě.
7. Nastavte parametry trénování.
8. Spusťte trénování.
9. Sledujte průběh učení a vyhodnoťte výsledky.
10. Používejte natrénovaný model k predikcím.
11. Volitelně exportujte model pro pozdější použití.

Alternativně lze přímo importovat již natrénovaný model ve formátu `.lml`.

## Architektura projektu

Projekt je rozdělen do několika Python balíčků podle jejich odpovědnosti. Toto rozdělení usnadňuje orientaci ve zdrojovém kódu, testování, údržbu a další rozšiřování aplikace.

### Struktura projektu

```text
Learning-machine-learning/
│
├── .github/
│   └── workflows/
│
├── lml/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py
│   │
│   ├── network/
│   │   ├── __init__.py
│   │   └── trainer.py
│   │
│   ├── gui/
│   │   ├── __init__.py
│   │   ├── setup_window.py
│   │   ├── training_window.py
│   │   ├── prediction_window.py
│   │   ├── training_detail.py
│   │   └── model_dialog.py
│   │
│   ├── visualization/
│   │   ├── __init__.py
│   │   └── network_preview.py
│   │
│   └── storage/
│       ├── __init__.py
│       └── model_io.py
│
├── tests/
│   ├── test_data.py
│   ├── test_model.py
│   ├── test_training.py
│   ├── test_prediction.py
│   ├── test_network_preview.py
│   └── test_integration.py
│
├── main.py
├── requirements.txt
└── README.md
```

### Odpovědnosti jednotlivých balíčků

| Balíček | Odpovědnost |
|---|---|
| `lml.data` | Načítání, čištění a validace dat |
| `lml.network` | Architektura neuronových sítí, trénování a vyhodnocování |
| `lml.gui` | Grafické uživatelské rozhraní |
| `lml.visualization` | Vizualizace architektury neuronových sítí |
| `lml.storage` | Ukládání, import a export modelů |
| `tests` | Automatizované testování |
| `main.py` | Vstupní bod aplikace |

Architektura projektu je průběžně rozvíjena s důrazem na modularitu, čitelnost zdrojového kódu a oddělení aplikační logiky od grafického rozhraní.

## Testování

Součástí projektu je sada automatizovaných jednotkových a integračních testů využívajících framework pytest.

Cílem testování je ověřovat správnost jednotlivých komponent, jejich vzájemnou spolupráci a předcházet regresním chybám při dalším vývoji.

### Testované oblasti

| Testovací modul | Testovaná funkcionalita |
|---|---|
| `test_data.py` | Načítání, čištění a validace dat |
| `test_model.py` | Architektura neuronových sítí, aktivační a ztrátové funkce |
| `test_training.py` | Trénování, optimalizátory a vyhodnocování modelů |
| `test_prediction.py` | Predikce natrénovaných modelů |
| `test_network_preview.py` | Správnost vizualizované architektury |
| `test_integration.py` | Spolupráce komponent, navigace, import a export modelů |

### Spuštění všech testů

```bash
python -m pytest tests/ -v
```

### Spuštění testů se stručným výpisem

```bash
python -m pytest tests/ -q
```

### Spuštění konkrétního testovacího modulu

```bash
python -m pytest tests/test_training.py -v
```

### Kontinuální integrace (CI)

Projekt využívá GitHub Actions pro automatizované spouštění testů.

Automatizované testování pomáhá udržovat kvalitu zdrojového kódu a ověřovat, že nové funkce a architektonické změny nenarušují již existující funkcionalitu.

## Plány dalšího vývoje (Roadmap)

Projekt je ve fázi aktivního vývoje. Další rozvoj se zaměří především na rozšíření didaktických možností, podporu dalších architektur neuronových sítí, interoperabilitu modelů a kvalitu zdrojového kódu.

### 1. Import a export modelů

- [x] Export modelů ve formátu `.lml`.
- [x] Import modelů ve formátu `.lml`.
- [x] Úprava predikčního rozhraní importovaných modelů.
- [ ] Export modelů ve formátu ONNX.
- [ ] Import kompatibilních modelů ve formátu ONNX.
- [ ] Export modelů ve standardním formátu PyTorch.
- [ ] Export architektury, vah a biasů ve formátu JSON.
- [ ] Export modelů jako samostatných predikčních aplikací.
- [ ] Rozšíření možností využití modelů mimo prostředí LML.
- [ ] Zvýšení bezpečnosti serializace modelů.
- [ ] Zlepšení zpětné kompatibility exportovaných modelů.

### 2. Architektury neuronových sítí

- [x] Plně propojené neuronové sítě (MLP).
- [x] Konfigurovatelný počet skrytých vrstev.
- [x] Konfigurovatelný počet neuronů.
- [x] Podpora různých aktivačních funkcí.
- [ ] Konvoluční neuronové sítě (CNN).
- [ ] Podpora obrazových datových sad.
- [ ] Konfigurovatelné konvoluční vrstvy.
- [ ] Konfigurovatelné filtry a konvoluční jádra.
- [ ] Pooling vrstvy.
- [ ] Vizualizace příznakových map (Feature Maps).
- [ ] Podpora dalších architektur neuronových sítí.

### 3. Trénování a vyhodnocování modelů

- [x] Konfigurovatelné parametry trénování.
- [x] Podpora více optimalizátorů.
- [x] Podpora více ztrátových funkcí.
- [x] Vizualizace průběhu trénování.
- [x] Detailní přehled testovacích predikcí.
- [ ] Trénování po dávkách (Mini-batch Training).
- [ ] Nastavitelná velikost dávky (Batch Size).
- [ ] Rozdělení dat na trénovací, validační a testovací množinu.
- [ ] Porovnávání trénovací a validační ztráty.
- [ ] Předčasné ukončení trénování (Early Stopping).
- [ ] Dropout a další regularizační techniky.
- [ ] Vizualizace matice záměn (Confusion Matrix).
- [ ] Další hodnoticí metriky (Precision, Recall, F1-score).
- [ ] Porovnávání více natrénovaných modelů.
- [ ] Ukládání a porovnávání trénovacích experimentů.

### 4. Didaktické a vizualizační funkce

- [x] Dynamická vizualizace architektury neuronové sítě.
- [x] Interaktivní experimentování s parametry.
- [x] Vizualizace průběhu učení.
- [ ] Didaktické popisy jednotlivých parametrů.
- [ ] Kontextová nápověda a vysvětlivky odborných pojmů.
- [ ] Interaktivní vizualizace aktivačních funkcí.
- [ ] Vizualizace vah a biasů jednotlivých neuronů.
- [ ] Sledování změn vah v průběhu trénování.
- [ ] Krokování dopředného průchodu (Forward Propagation).
- [ ] Vizualizace zpětného šíření chyby (Backpropagation).
- [ ] Vizualizace gradientního sestupu.
- [ ] Demonstrace přeučení a nedoučení modelu (Overfitting, Underfitting).
- [ ] Názorná demonstrace fungování konvolučních filtrů.
- [ ] Interaktivní experimenty s neuronovými sítěmi.
- [ ] Připravené výukové datové sady.
- [ ] Výukové scénáře a pracovní listy pro studenty.
- [ ] Metodické materiály pro učitele.

### 5. Uživatelské rozhraní

- [x] Grafické rozhraní pro konfiguraci dat.
- [x] Grafické rozhraní pro konfiguraci neuronové sítě.
- [x] Automaticky generované predikční rozhraní.
- [x] Uživatelské pojmenování vstupů a výstupů.
- [ ] Modernizace grafického rozhraní.
- [ ] Rozšíření možností přizpůsobení vzhledu.
- [ ] Vícejazyčné uživatelské rozhraní.
- [ ] Ukládání a načítání konfigurací trénování.
- [ ] Správa více natrénovaných modelů.
- [ ] Distribuce aplikace bez nutnosti samostatné instalace Pythonu.

### 6. Architektura projektu a kvalita kódu

- [x] Sjednocení pojmenování modulů.
- [x] Rozdělení projektu do Python balíčků.
- [x] Automatizované jednotkové a integrační testování.
- [x] Integrace GitHub Actions.
- [ ] Oddělení architektury modelu od trénovací logiky.
- [ ] Samostatný modul pro předzpracování dat.
- [ ] Samostatné moduly pro predikci a vyhodnocování.
- [ ] Sjednocení předzpracování dat pro trénování a vizualizaci.
- [ ] Zavedení typovaných datových tříd.
- [ ] Oddělení trénování od ukládání modelů.
- [ ] Znovupoužitelné komponenty grafického rozhraní.
- [ ] Centralizované řízení aplikace.
- [ ] Rozšíření pokrytí automatizovanými testy.
- [ ] Dokumentace pro vývojáře.

## Použité technologie

| Technologie | Využití |
|---|---|
| Python | Hlavní programovací jazyk |
| PyTorch | Tvorba a trénování neuronových sítí |
| scikit-learn | Předzpracování a rozdělování dat |
| pandas | Práce s datovými sadami |
| NumPy | Numerické operace |
| Tkinter | Grafické uživatelské rozhraní |
| Matplotlib | Vizualizace dat a neuronových sítí |
| Joblib | Serializace modelů |
| openpyxl | Práce se soubory Excel |
| pytest | Automatizované testování |
| GitHub Actions | Kontinuální integrace |

## Didaktická koncepce projektu

Strojové učení by nemělo být vnímáno pouze jako černá skříňka, která přijímá vstupní data a poskytuje výsledky.

Learning Machine Learning se snaží uživatelům přiblížit souvislosti mezi vstupními daty, architekturou neuronové sítě, parametry trénování a výslednou kvalitou modelu.

Namísto výhradní orientace na dosažení co nejvyšší přesnosti modelu projekt podporuje experimentování, formulování hypotéz a pozorování důsledků jednotlivých rozhodnutí.

Aplikace by měla uživatelům pomoci hledat odpovědi například na následující otázky:

- Jak ovlivňuje počet neuronů schopnost sítě učit se?
- Co se stane, pokud přidáme další skrytou vrstvu?
- Proč potřebujeme aktivační funkce?
- Jak ovlivňuje Learning Rate průběh trénování?
- Jaký je rozdíl mezi jednotlivými optimalizátory?
- Proč rozdělujeme data na trénovací a testovací množinu?
- Proč může model dosahovat dobrých výsledků na trénovacích datech, ale selhávat na nových datech?
- Jak se v průběhu učení mění váhy a biasy neuronů?
- Jak neuronová síť reprezentuje informace?

Dlouhodobým cílem projektu je vytvořit komplexní interaktivní prostředí, ve kterém si uživatelé mohou principy strojového učení nejen teoreticky osvojit, ale také prakticky vyzkoušet.

## Stav projektu

Projekt je v aktivním vývoji. Nové funkce, architektonická vylepšení a výukové materiály budou přidávány postupně.

Jednotlivé položky roadmapy představují plánované nebo zvažované směry dalšího vývoje, nikoliv závazný harmonogram.
