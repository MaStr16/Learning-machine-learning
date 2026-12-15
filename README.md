# Learning Machine Learning (LML)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-blue)
![pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?logo=pytest&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

**Interaktivní výukové prostředí pro objevování, tvorbu, trénování a pochopení neuronových sítí.**

Learning Machine Learning (LML) je vzdělávací projekt zaměřený na praktickou výuku strojového učení, neuronových sítí a umělé inteligence. Je určen především studentům a učitelům informatiky, ale také všem zájemcům, kteří chtějí porozumět principům fungování moderních systémů umělé inteligence.

Aplikace umožňuje vytvářet vlastní neuronové sítě, trénovat je nad reálnými daty, experimentovat s jejich architekturou a parametry, sledovat průběh učení a následně využívat natrénované modely k praktickým predikcím.

To vše prostřednictvím grafického uživatelského rozhraní, bez nutnosti psát vlastní programový kód.

Hlavním cílem projektu není pouze vytvořit funkční model, ale především pochopit, **jak a proč se neuronová síť učí**.

## Obsah

- [Didaktická koncepce](#didaktická-koncepce)
- [Současná funkcionalita](#současná-funkcionalita)
- [Cvičná datová sada](#cvičná-datová-sada)
- [Instalace a spuštění](#instalace-a-spuštění)
- [Práce s aplikací](#práce-s-aplikací)
- [Architektura projektu](#architektura-projektu)
- [Testování](#testování)
- [Plány dalšího vývoje](#plány-dalšího-vývoje)
- [Použité technologie](#použité-technologie)

## Didaktická koncepce

Strojové učení by nemělo být vnímáno pouze jako černá skříňka, která přijímá vstupní data a poskytuje výsledky.

Projekt LML se snaží zpřístupnit jednotlivé principy strojového učení prostřednictvím praktického experimentování. Studenti mohou samostatně měnit parametry neuronových sítí, formulovat hypotézy, pozorovat výsledky a hledat souvislosti mezi architekturou modelu, kvalitou dat a průběhem trénování.

Namísto výhradní orientace na dosažení co nejvyšší přesnosti modelu se projekt zaměřuje na pochopení samotného procesu učení.

Aplikace umožňuje hledat odpovědi například na následující otázky:

- Jak ovlivňuje počet neuronů schopnost sítě učit se?
- Co se stane, pokud přidáme další skrytou vrstvu?
- Jakou roli mají aktivační funkce?
- Jak ovlivňuje rychlost učení průběh trénování?
- Jaký je rozdíl mezi jednotlivými optimalizátory?
- Proč rozdělujeme data na trénovací a testovací množinu?
- Jak ovlivňuje kvalita vstupních dat výslednou predikci?
- Proč složitější neuronová síť nemusí být vždy lepší?
- Jakým způsobem se v neuronových sítích reprezentují informace?

Dlouhodobým cílem je vytvořit komplexní výukové prostředí pokrývající nejen klasické plně propojené neuronové sítě, ale také konvoluční sítě, vektorové reprezentace informací (embeddingy) a další principy využívané moderní umělou inteligencí.

## Současná funkcionalita

### Práce s daty

Aplikace umožňuje trénování neuronových sítí nad vlastními tabulkovými daty.

- Import datových sad ve formátu CSV a Excel.
- Uživatelský výběr vstupních a výstupních proměnných.
- Podpora numerických a kategoriálních dat.
- Automatické předzpracování dat.
- Zpracování chybějících hodnot.
- Standardizace numerických vstupů.
- Kódování kategoriálních vstupů pomocí One-Hot Encoding.
- Rozdělení dat na trénovací a testovací množinu.
- Podpora více vstupních i výstupních proměnných.

### Podporované oblasti strojového učení

| Oblast | Popis | Stav |
|---|---|---|
| Klasifikace | Predikce kategoriálních hodnot | Implementováno |
| Regrese | Predikce numerických hodnot | Implementováno |
| Vícevýstupová klasifikace | Predikce více kategoriálních proměnných | Implementováno |
| Vícevýstupová regrese | Predikce více numerických proměnných | Implementováno |
| Konvoluční neuronové sítě | Zpracování a rozpoznávání obrazových dat | Plánováno |
| Embeddingy | Učení a analýza vektorových reprezentací informací | Plánováno |
| Zpracování přirozeného jazyka | Práce s textovými daty a jejich reprezentací | Plánováno |
| Učení bez učitele | Hledání struktur v neoznačených datech | Zvažováno |

### Konfigurace neuronové sítě

Uživatel může vytvářet vlastní plně propojené neuronové sítě (Multilayer Perceptron, MLP) a experimentovat s jejich architekturou i parametry trénování.

| Parametr | Význam |
|---|---|
| Hidden Layers | Počet skrytých vrstev a neuronů |
| Activation Function | Aktivační funkce skrytých neuronů |
| Epochs | Počet průchodů trénovacími daty |
| Learning Rate | Velikost kroku při aktualizaci parametrů modelu |
| Optimizer | Algoritmus aktualizace vah a biasů |
| Loss Function | Funkce vyjadřující chybu modelu |
| Test Size | Podíl dat vyhrazených pro testování |
| Random Seeds | Nastavení náhodnosti pro reprodukovatelnost experimentů |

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

Dostupnost jednotlivých ztrátových funkcí závisí na zvoleném typu úlohy.

### Vizualizace architektury neuronové sítě

Ještě před zahájením trénování aplikace zobrazuje dynamický náhled vytvářené neuronové sítě.

Vizualizace zohledňuje:

- Počet vstupních neuronů.
- Počet skrytých vrstev.
- Počet neuronů v jednotlivých vrstvách.
- Počet výstupních neuronů.
- Propojení jednotlivých vrstev.
- Zvolenou aktivační funkci.
- Reprezentaci numerických a kategoriálních dat.

Náhled se automaticky aktualizuje při změně relevantních parametrů. Studenti tak mohou okamžitě pozorovat, jak jejich rozhodnutí ovlivňují výslednou architekturu modelu.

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
- Klasifikační a regresní predikce.
- Zobrazení predikovaných pravděpodobností jednotlivých tříd.
- Více výstupních proměnných.
- Vlastní pojmenování vstupních a výstupních polí.
- Vlastní název aplikace, nadpis a text predikčního tlačítka.

Studenti tak mohou vytvářet vlastní jednoduché aplikace využívající umělou inteligenci, aniž by museli programovat jejich uživatelské rozhraní.

### Import a export modelů

Natrénované modely lze exportovat a následně importovat prostřednictvím nativního formátu `.lml`.

Exportovaný model obsahuje:

- Architekturu neuronové sítě.
- Natrénované váhy a biasy.
- Parametry předzpracování dat.
- Informace o kódování výstupních hodnot.
- Definice vstupních a výstupních proměnných.
- Typ úlohy strojového učení.
- Konfiguraci predikčního rozhraní.

Původní trénovací datová sada není součástí exportovaného modelu.

Model lze po importu okamžitě používat k predikcím bez nutnosti opětovného trénování. Současně lze upravit názvy vstupních a výstupních polí i další prvky predikčního rozhraní.

Do budoucna je plánována podpora dalších formátů umožňujících využívat natrénované modely také mimo prostředí LML.

> **Bezpečnostní upozornění:** Současný formát využívá serializaci Python objektů. Importujte pouze modely z důvěryhodných zdrojů.

## Cvičná datová sada

Součástí repozitáře je připravená cvičná datová sada `GDPDILEX_class.xlsx`, vytvořená na základě reálných statistických dat dostupných prostřednictvím projektu Gapminder.

Datová sada je určena především pro první experimenty se strojovým učením. Studenti tak nemusí před zahájením práce vyhledávat vlastní data ani je samostatně připravovat.

### Možnosti využití ve výuce

- Hledání souvislostí mezi statistickými ukazateli.
- Trénování klasifikačních a regresních modelů.
- Experimentování s výběrem vstupních a výstupních proměnných.
- Zkoumání vlivu jednotlivých vstupních parametrů na kvalitu predikce.
- Porovnávání různých architektur neuronových sítí.
- Porovnávání různých optimalizátorů a aktivačních funkcí.
- Zkoumání vlivu velikosti trénovací a testovací množiny.
- Diskuse o spolehlivosti a omezeních predikcí umělé inteligence.
- Diskuse o rozdílu mezi statistickou souvislostí a příčinnou závislostí.

### Příklady výukových experimentů

| Experiment | Zkoumaný problém |
|---|---|
| Změna počtu neuronů | Je větší neuronová síť vždy přesnější? |
| Změna počtu vrstev | Jak ovlivňuje hloubka sítě její schopnost učit se? |
| Změna Learning Rate | Co se stane, pokud se síť učí příliš rychle nebo příliš pomalu? |
| Změna počtu epoch | Jak dlouho je vhodné model trénovat? |
| Změna optimalizátoru | Učí se všechny optimalizátory stejně rychle? |
| Odebrání vstupní proměnné | Jak důležitá je daná informace pro výslednou predikci? |
| Změna velikosti testovací množiny | Jak množství trénovacích dat ovlivňuje výsledky? |
| Změna náhodného seedu | Proč mohou stejně nakonfigurované modely dosahovat různých výsledků? |

Pro smysluplné porovnávání experimentů je vhodné měnit vždy pouze jeden parametr a ostatní nastavení ponechat stejné.

### Zdroj dat cvičné datové sady

**Gapminder Foundation**

- Webové stránky: https://www.gapminder.org/
- Datové sady: https://www.gapminder.org/data/

Cvičná datová sada byla připravena pro vzdělávací účely na základě dat dostupných prostřednictvím Gapminderu.

## Instalace a spuštění

### Požadavky

- Python
- Funkční instalace knihovny Tkinter
- PyCharm nebo jiné vývojové prostředí (volitelné)
- Git (volitelné)

Pro školní prostředí je doporučen Python 3.13. Novější verze Pythonu mohou mít omezenou kompatibilitu s některými knihovnami využívanými pro strojové učení.

### Varianta A – instalace pro studenty bez Gitu

Pro používání aplikace není nutné mít nainstalovaný Git ani vlastnit účet na GitHubu.

1. [Stáhněte aktuální verzi projektu ve formátu ZIP](https://github.com/MaStr16/Learning-machine-learning/archive/refs/heads/main.zip).
2. Rozbalte stažený archiv.
3. Spusťte PyCharm.
4. Pomocí tlačítka **Open** otevřete rozbalenou složku projektu.
5. Nastavte Python interpreter a vytvořte virtuální prostředí (`.venv`).
6. V terminálu PyCharmu spusťte:

```bash
python -m pip install -r requirements.txt
```

7. Spusťte soubor `main.py`.

Takto stažený projekt není propojen s GitHubem. Pro získání novější verze aplikace je nutné stáhnout nový ZIP archiv.

### Varianta B – instalace pomocí Gitu

Stažení repozitáře:

```bash
git clone https://github.com/MaStr16/Learning-machine-learning.git
cd Learning-machine-learning
```

Vytvoření virtuálního prostředí:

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

Instalace závislostí:

```bash
python -m pip install -r requirements.txt
```

Spuštění aplikace:

```bash
python main.py
```

### Řešení problémů s aktivací virtuálního prostředí

Pokud Windows blokuje aktivaci virtuálního prostředí prostřednictvím PowerShellu, lze přímo použít jeho Python interpreter:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Aplikaci následně spustíte příkazem:

```powershell
.\.venv\Scripts\python.exe main.py
```

## Práce s aplikací

1. Spusťte aplikaci.
2. Vyberte vlastní nebo přiloženou cvičnou datovou sadu.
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

### Zjednodušená struktura projektu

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

Testování zahrnuje mimo jiné ověřování různých konfigurací neuronových sítí, klasifikačních a regresních úloh, předzpracování dat a zachování predikčního chování modelu po jeho exportu a následném importu.

### Spuštění všech testů

```bash
python -m pytest tests/ -v
```

### Stručný výpis výsledků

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

Výsledky automatizovaných testů jsou dostupné v sekci [Actions](https://github.com/MaStr16/Learning-machine-learning/actions).

## Plány dalšího vývoje

Learning Machine Learning je dlouhodobý vzdělávací projekt. Jeho další rozvoj se zaměří na rozšiřování podporovaných oblastí strojového učení, názornější vysvětlování jejich principů a větší možnosti praktického využití natrénovaných modelů.

### 1. Import a export modelů

Cílem je umožnit využívání modelů i mimo samotnou aplikaci LML a přiblížit studentům skutečné nasazování modelů strojového učení.

- [x] Export modelů ve formátu `.lml`.
- [x] Import modelů ve formátu `.lml`.
- [x] Úprava predikčního rozhraní importovaných modelů.
- [ ] Export modelů ve formátu ONNX.
- [ ] Import kompatibilních modelů ve formátu ONNX.
- [ ] Export a import kompatibilních modelů ve formátech PyTorch.
- [ ] Export architektury, vah a biasů ve formátu JSON.
- [ ] Export parametrů předzpracování dat.
- [ ] Export modelů jako samostatných predikčních aplikací.
- [ ] Generování Python kódu pro použití natrénovaného modelu.
- [ ] Zvýšení bezpečnosti serializace modelů.
- [ ] Zlepšení zpětné kompatibility exportovaných modelů.

### 2. Konvoluční neuronové sítě (CNN)

Další významnou oblastí vývoje bude podpora neuronových sítí určených především pro zpracování obrazových dat.

Studenti by měli mít možnost nejen trénovat vlastní klasifikátory obrázků, ale také názorně pozorovat, jak konvoluční sítě postupně získávají z obrazových dat jednotlivé příznaky.

- [ ] Import obrazových datových sad.
- [ ] Tvorba vlastních konvolučních neuronových sítí.
- [ ] Konfigurovatelné konvoluční vrstvy.
- [ ] Nastavení počtu a velikosti konvolučních filtrů.
- [ ] Nastavení parametrů Stride a Padding.
- [ ] Max Pooling a Average Pooling.
- [ ] Vizualizace konvolučních jader.
- [ ] Vizualizace příznakových map (Feature Maps).
- [ ] Názorná demonstrace fungování konvoluce.
- [ ] Rozpoznávání ručně psaných číslic.
- [ ] Klasifikace vlastních obrázků.
- [ ] Interaktivní kreslicí plocha pro testování modelů.

### 3. Embeddingy a vektorová reprezentace informací

Samostatnou oblastí dalšího vývoje bude práce s embeddingy, tedy učenými vektorovými reprezentacemi slov, tokenů a dalších objektů.

Cílem je studentům přiblížit, jak mohou neuronové sítě reprezentovat informace pomocí číselných vektorů a jak mohou vztahy mezi těmito vektory odrážet vztahy mezi reprezentovanými objekty.

Tato část projektu by měla sloužit také jako praktický úvod do zpracování přirozeného jazyka (Natural Language Processing, NLP) a principů využívaných velkými jazykovými modely (LLM).

- [ ] Import a zpracování textových datových sad.
- [ ] Základní tokenizace textu.
- [ ] Tvorba slovníku tokenů.
- [ ] Demonstrace One-Hot Encoding textových dat.
- [ ] Porovnání One-Hot Encoding a hustých vektorových reprezentací.
- [ ] Trénování vlastních slovních embeddingů.
- [ ] Demonstrace principů Word2Vec.
- [ ] Implementace architektury Continuous Bag of Words (CBOW).
- [ ] Implementace architektury Skip-gram.
- [ ] Nastavitelná dimenze embeddingů.
- [ ] Nastavitelná velikost kontextového okna.
- [ ] Vizualizace matice embeddingů.
- [ ] Výpočet kosinové podobnosti mezi vektory.
- [ ] Vyhledávání nejpodobnějších slov.
- [ ] Vizualizace matice podobnosti slov.
- [ ] Vizualizace vektorového prostoru ve 2D a 3D.
- [ ] Redukce dimenzionality pomocí PCA nebo dalších metod.
- [ ] Experimentování s vektorovými operacemi a slovními analogiemi.
- [ ] Sledování změn embeddingů v průběhu trénování.
- [ ] Porovnávání embeddingů vytvořených nad různými textovými korpusy.
- [ ] Import a export natrénovaných embeddingů.
- [ ] Demonstrace rozdílu mezi statickými a kontextovými embeddingy.

#### Příklady budoucích výukových experimentů

- Jakým způsobem lze slovo reprezentovat pomocí čísel?
- Proč se slova vyskytující se v podobných kontextech mohou nacházet blízko sebe ve vektorovém prostoru?
- Jak ovlivňuje velikost textového korpusu kvalitu embeddingů?
- Jaký vliv má velikost kontextového okna?
- Co se stane, pokud změníme počet dimenzí embeddingu?
- Jak lze matematicky vyjádřit podobnost dvou slov?
- Jaké vztahy mezi slovy lze zachytit pomocí vektorových operací?
- Jak se liší reprezentace stejného slova v různých kontextech?

Dlouhodobým cílem této části je vytvořit názorný přechod od klasických neuronových sítí k principům moderních jazykových modelů.

### 4. Trénování a vyhodnocování modelů

- [x] Konfigurovatelné parametry trénování.
- [x] Podpora více optimalizátorů a ztrátových funkcí.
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
- [ ] Možnost přerušení a pokračování trénování.

### 5. Didaktické a vizualizační funkce

Jedním z hlavních směrů dalšího vývoje je rozšiřování aplikace o interaktivní výukové prvky, které studentům umožní nahlédnout do vnitřních mechanismů neuronových sítí.

- [x] Dynamická vizualizace architektury neuronové sítě.
- [x] Interaktivní experimentování s parametry.
- [x] Vizualizace průběhu učení.
- [x] Přiložená cvičná datová sada založená na datech Gapminderu.
- [ ] Didaktické popisy jednotlivých parametrů.
- [ ] Kontextová nápověda a vysvětlivky odborných pojmů.
- [ ] Interaktivní slovník pojmů strojového učení.
- [ ] Interaktivní vizualizace aktivačních funkcí.
- [ ] Vizualizace vah a biasů jednotlivých neuronů.
- [ ] Sledování změn vah v průběhu trénování.
- [ ] Krokování dopředného průchodu (Forward Propagation).
- [ ] Vizualizace zpětného šíření gradientů (Backpropagation).
- [ ] Vizualizace gradientního sestupu.
- [ ] Demonstrace přeučení a nedoučení modelu (Overfitting, Underfitting).
- [ ] Vizualizace rozhodovacích hranic neuronových sítí.
- [ ] Názorná demonstrace fungování konvolučních filtrů.
- [ ] Interaktivní vizualizace embeddingů.
- [ ] Další připravené výukové datové sady.
- [ ] Řízené výukové experimenty.
- [ ] Výukové scénáře a pracovní listy pro studenty.
- [ ] Metodické materiály pro učitele.

### 6. Uživatelské rozhraní a dostupnost

- [x] Grafické rozhraní pro konfiguraci dat.
- [x] Grafické rozhraní pro konfiguraci neuronové sítě.
- [x] Automaticky generované predikční rozhraní.
- [x] Uživatelské pojmenování vstupů a výstupů.
- [ ] Modernizace grafického rozhraní.
- [ ] Rozšíření možností přizpůsobení vzhledu.
- [ ] Vícejazyčné uživatelské rozhraní.
- [ ] Ukládání a načítání konfigurací trénování.
- [ ] Správa více natrénovaných modelů.
- [ ] Publikování stabilních verzí prostřednictvím GitHub Releases.
- [ ] Distribuce aplikace bez nutnosti samostatné instalace Pythonu.

### 7. Architektura projektu a kvalita kódu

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

### 8. Další zvažované oblasti

V dlouhodobém horizontu může být projekt rozšířen také o další oblasti strojového učení a umělé inteligence.

- [ ] Učení bez učitele (Unsupervised Learning).
- [ ] Shlukování dat (Clustering).
- [ ] Autoenkodéry.
- [ ] Redukce dimenzionality.
- [ ] Posilované učení (Reinforcement Learning).
- [ ] Rekurentní neuronové sítě (RNN).
- [ ] Mechanismus pozornosti (Attention).
- [ ] Zjednodušené demonstrace architektury Transformer.
- [ ] Demonstrace predikce následujícího tokenu.
- [ ] Základní principy fungování jazykových modelů.

Tyto oblasti představují možné dlouhodobé směry rozvoje, nikoliv závazný harmonogram implementace.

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

## Stav projektu

Projekt je v aktivním vývoji a je postupně rozšiřován na základě zkušeností s praktickou výukou strojového učení.

Dlouhodobou vizí je vytvořit jednotné interaktivní výukové prostředí, ve kterém bude možné postupně objevovat principy umělé inteligence – od jednoduchého neuronu přes plně propojené a konvoluční neuronové sítě až po embeddingy a základní mechanismy jazykových modelů.