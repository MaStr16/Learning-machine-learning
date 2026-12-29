# Learning Machine Learning (LML)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-blue)
![pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?logo=pytest&logoColor=white)
![Version](https://img.shields.io/badge/Version-1.1.0-blue)
[![Python tests](https://github.com/MaStr16/Learning-machine-learning/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MaStr16/Learning-machine-learning/actions/workflows/tests.yml)
![Status](https://img.shields.io/badge/Status-Active%20Development-green)

**Interaktivní výukové prostředí pro objevování, tvorbu, trénování a pochopení neuronových sítí.**

Learning Machine Learning (LML) je vzdělávací projekt zaměřený na praktickou výuku strojového učení, neuronových sítí a umělé inteligence. Je určen především studentům a učitelům informatiky, ale také všem zájemcům, kteří chtějí porozumět principům fungování moderních systémů umělé inteligence.

Aplikace umožňuje vytvářet vlastní neuronové sítě, trénovat je nad reálnými daty, experimentovat s jejich architekturou a parametry, sledovat průběh učení a následně využívat natrénované modely k praktickým predikcím.

To vše prostřednictvím grafického uživatelského rozhraní, bez nutnosti psát vlastní programový kód.

Hlavním cílem projektu není pouze vytvořit funkční model, ale především pochopit, **jak a proč se neuronová síť učí**.

## Obsah

- [Didaktická koncepce](#didaktická-koncepce)
- [Novinky ve verzi 1.1.0](#novinky-ve-verzi-110)
- [Současná funkcionalita – plně propojené neuronové sítě](#současná-funkcionalita--plně-propojené-neuronové-sítě)
- [Omezení verze 1.1](#omezení-verze-11)
- [Cvičná datová sada](#cvičná-datová-sada)
- [Instalace a spuštění](#instalace-a-spuštění)
- [Práce s aplikací](#práce-s-aplikací)
- [Architektura projektu](#architektura-projektu)
- [Testování](#testování)
- [Plány dalšího vývoje](#plány-dalšího-vývoje)
- [Použité technologie](#použité-technologie)
- [Verze a stav projektu](#verze-a-stav-projektu)
- [Historie změn](CHANGELOG.md)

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

## Novinky ve verzi 1.1.0

Hlavní novinkou je **predikce s neúplnými vstupy**. Uživatel již nemusí znát všechny vstupní hodnoty, aby mohl využít natrénovaný model.

- Numerické vstupy lze ponechat prázdné; doplní se mediánem trénovacích dat.
- Kategoriální vstupy lze ponechat prázdné; zpracují se jako chybějící kategorie.
- Stačí vyplnit alespoň jeden platný vstup. Zcela prázdný formulář je odmítnut.
- Funkce je dostupná pro klasifikační i regresní modely, včetně modelů importovaných ze souboru `.lml`.
- Predikční okno upozorňuje, že při neúplných vstupech může být predikce méně spolehlivá.
- Rozšířené automatizované testy ověřují správnost imputace a její zachování po exportu a importu.

Podrobný přehled změn je v souboru [CHANGELOG.md](CHANGELOG.md).

## Současná funkcionalita – plně propojené neuronové sítě

LML pokrývá celý pracovní postup učení s učitelem nad tabulkovými daty: od importu a přípravy dat přes konfiguraci a trénování modelu až po vyhodnocení, predikci a sdílení natrénované sítě.

### Práce s daty

Aplikace umožňuje trénování neuronových sítí nad vlastními tabulkovými daty.

- Import datových sad ve formátu CSV a Excel.
- Uživatelský výběr vstupních a výstupních proměnných.
- Podpora numerických a kategoriálních dat.
- Automatické předzpracování dat.
- Zpracování chybějících vstupních hodnot při trénování i predikci pomocí SimpleImputeru: numerické hodnoty se doplňují mediánem vypočteným z trénovací množiny, kategoriální hodnoty speciální kategorií `(missing)`. Při predikci se využívá již naučené předzpracování.
- Odstranění záznamů s chybějícími výstupními hodnotami.
- Čištění a validace dat.
- Standardizace numerických vstupů.
- Kódování kategoriálních vstupů pomocí One-Hot Encoding.
- Kódování tříd klasifikačních výstupů pomocí LabelEncoder.
- Rozdělení dat na trénovací a testovací množinu.
- Podpora více vstupních i výstupních proměnných.

![Úvodní okno pro výběr zdrojových dat, vstupů a výstupů a nastavení predikčního rozhraní.](docs/images/01_uvodni_okno.png)

*Úvodní okno pro výběr zdrojových dat, vstupů a výstupů a nastavení predikčního rozhraní.*

### Podporované oblasti strojového učení

| Oblast | Popis | Stav |
|---|---|---|
| Binární a vícetřídní klasifikace | Predikce kategoriálních hodnot | Implementováno |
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
| Hidden Layers | Počet skrytých vrstev a neuronů v každé vrstvě; možnost modelu bez skrytých vrstev |
| Activation Function | Aktivační funkce skrytých neuronů |
| Epochs | Počet průchodů trénovacími daty |
| Learning Rate | Parametr ovlivňující velikost aktualizace parametrů modelu |
| Optimizer | Algoritmus aktualizace vah a biasů |
| Loss Function | Funkce kvantifikující nesoulad mezi predikcí a očekávaným výstupem |
| Test Size | Podíl dat vyhrazených pro testování |
| Random Seeds | Nastavení náhodných seedů pro zvýšení reprodukovatelnosti experimentů |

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

![Náhled klasifikační sítě se třemi skrytými vrstvami (16, 8 a 8 neuronů) a devíti výstupními třídami.](docs/images/02_pred_treninkem.png)

*Náhled klasifikační sítě se třemi skrytými vrstvami (16, 8 a 8 neuronů) a devíti výstupními třídami.*

### Trénování a vyhodnocování modelu

Během trénování může uživatel sledovat průběh učení neuronové sítě a vývoj hodnoty ztrátové funkce.

Aplikace poskytuje:

- Trénování pomocí PyTorch a zpětného šíření gradientů (Backpropagation).
- Trénování na pozadí bez blokování hlavního grafického rozhraní.
- Průběžné informace o stavu trénování.
- Graf vývoje hodnoty Loss.
- Přehled hodnot Loss v jednotlivých epochách.
- Vyhodnocení modelu a výpočet testovací ztráty na testovacích datech.
- Přesnost klasifikace (Accuracy).
- Průměrnou absolutní chybu u regresních úloh (MAE).
- Porovnání skutečných a predikovaných hodnot.
- Detailní přehled jednotlivých testovacích vzorků v samostatném okně.
- Opakované trénování s různými konfiguracemi a návrat k výběru dat bez restartování aplikace.

![Graf trénovací ztráty po 100 epochách a souhrn výsledků na testovacích datech.](docs/images/03_po_treninku.png)

*Graf trénovací ztráty po 100 epochách a souhrn výsledků na testovacích datech.*

![Detail hodnot ztrátové funkce a jejich změn v jednotlivých epochách.](docs/images/04_detail1.png)

*Detail hodnot ztrátové funkce a jejich změn v jednotlivých epochách.*

![Porovnání skutečných a predikovaných tříd na testovacích datech; zeleně správné a červeně chybné predikce.](docs/images/05_detail2.png)

*Porovnání skutečných a predikovaných tříd na testovacích datech; zeleně správné a červeně chybné predikce.*

Uvedená přesnost 45,69 % je výsledkem konkrétního ukázkového experimentu, nikoli obecnou mírou přesnosti aplikace.

### Interaktivní predikční aplikace

Po dokončení trénování je automaticky vytvořeno grafické rozhraní pro praktické využití natrénovaného modelu.

Uživatel může zadávat nové vstupní hodnoty a získávat predikce neuronové sítě.

Predikční rozhraní podporuje:

- Zadávání numerických hodnot s desetinnou čárkou nebo tečkou.
- Validace a automatické předzpracování vstupních hodnot.
- Výběr kategoriálních hodnot z rozbalovacích seznamů, včetně prázdné volby.
- Predikce s neúplnými vstupy bez opětovného trénování.
- Klasifikační a regresní predikce.
- Zobrazení skóre Softmaxu jednotlivých tříd (nejde nutně o kalibrované pravděpodobnosti správnosti).
- Více výstupních proměnných.
- Vlastní pojmenování vstupních a výstupních polí.
- Vlastní název predikčního okna, nadpis a text predikčního tlačítka.
- Oddělení zobrazovaných popisků od interních názvů sloupců.
- Opakované predikce bez dalšího trénování.

Studenti tak mohou vytvářet vlastní jednoduché aplikace využívající umělou inteligenci, aniž by museli programovat jejich uživatelské rozhraní.

![Ukázka klasifikace očekávané délky života do devíti tříd podle příjmu a HDP na osobu, včetně skóre Softmaxu.](docs/images/06_predikce.png)

*Ukázka klasifikace očekávané délky života do devíti tříd podle příjmu a HDP na osobu, včetně skóre Softmaxu.*

#### Predikce s neúplnými vstupy (SimpleImputer)

Například pokud síť predikuje očekávanou délku života (LE) na základě GDP a Income, lze zadat pouze GDP a pole Income ponechat prázdné. Model použije pro Income medián vypočtený z trénovacích dat.

| Typ vstupu | Způsob zpracování chybějící hodnoty |
|---|---|
| Numerický | Nahrazení mediánem trénovací množiny a následná standardizace. |
| Kategoriální | Nahrazení hodnotou `(missing)` a následný One-Hot Encoding. Pokud se encoder s touto kategorií při trénování nesetkal, zakóduje ji jako neznámou kategorii (samé nuly v příslušném bloku). |
| Všechny vstupy prázdné | Predikce se neprovede; aplikace vyžádá alespoň jednu hodnotu. |

Doplňování chybějících hodnot neznamená, že síť zná jejich skutečné hodnoty. Jde o předzpracování dat, nikoli o samostatnou predikci chybějících vstupů. Model se při predikci znovu netrénuje a jeho váhy se nemění.

**Didaktický experiment:** Studenti mohou porovnat predikci se všemi vstupy s predikcemi po postupném vynechání jednotlivých hodnot. Získají tak představu o citlivosti modelu na dostupnost vstupních informací. Změna výsledku sama o sobě není důkazem příčinné závislosti ani přesnosti predikce.

### Import a export modelů

Natrénované modely lze exportovat a následně importovat prostřednictvím nativního formátu `.lml`.

Exportovaný model obsahuje:

- Architekturu neuronové sítě.
- Natrénované váhy a biasy.
- Parametry předzpracování dat včetně naučených imputerů, standardizace a kódování kategorií.
- Informace o kódování výstupních hodnot.
- Definice vstupních a výstupních proměnných.
- Typ úlohy strojového učení.
- Konfiguraci predikčního rozhraní.

Původní trénovací datová sada není součástí exportovaného modelu. Parametry imputace jsou však uloženy spolu s modelem, takže funkce predikce s neúplnými vstupy nevyžaduje původní dataset. Verze formátu `.lml` zůstává stejná (1).

Model lze importovat z úvodního i predikčního okna. Model lze po importu okamžitě používat k predikcím bez nutnosti opětovného trénování. Současně lze upravit názvy vstupních a výstupních polí i další prvky predikčního rozhraní.

Do budoucna je plánována podpora dalších formátů umožňujících využívat natrénované modely také mimo prostředí LML.

> **Bezpečnostní upozornění:** Současný formát využívá serializaci Python objektů. Načtení nedůvěryhodného souboru může spustit libovolný kód. Importujte pouze modely z důvěryhodných zdrojů. Kompatibilita závisí také na verzích použitých knihoven.

![Úprava zobrazovaných popisků a vzhledu při importu natrénovaného modelu.](docs/images/07_import.png)

*Úprava zobrazovaných popisků a vzhledu při importu natrénovaného modelu.*

## Omezení verze 1.1

- Podpora plně propojených sítí a tabulkových dat, nikoli CNN nebo textových modelů.
- Pouze učení s učitelem; všechny výstupy jednoho modelu mají stejný typ úlohy (klasifikace nebo regrese).
- Při interaktivní predikci musí být zadán alespoň jeden platný vstup.
- Imputace využívá jednoduché pevné strategie; při velkém počtu chybějících hodnot nebo neobvyklých vstupech může být predikce méně spolehlivá. Aplikace automaticky nevyhodnocuje míru nejistoty způsobenou imputací.
- Rozdělení dat na trénovací a testovací množinu bez samostatné validační množiny.
- Omezený výběr hodnoticích metrik a regularizačních technik.
- Export pouze do nativního formátu `.lml`; pro použití je potřeba kompatibilní prostředí LML.
- Aplikace vyžaduje Python a příslušné knihovny.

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
| Vynechání hodnoty při predikci | Jak se výsledek změní, pokud model některý údaj nezná? |
| Změna velikosti testovací množiny | Jak množství trénovacích dat ovlivňuje výsledky? |
| Změna náhodného seedu | Proč mohou stejně nakonfigurované modely dosahovat různých výsledků? |

Pro smysluplné porovnávání experimentů je vhodné měnit vždy pouze jeden parametr a ostatní nastavení včetně seedu rozdělení dat ponechat stejné. Opakované vybírání konfigurace podle testovacích výsledků může vést k optimistickému odhadu kvality modelu; pro nezávislé závěrečné hodnocení je vhodné použít další, dosud nepoužitá data.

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

1. Stáhněte ZIP archiv z [GitHub Releases](https://github.com/MaStr16/Learning-machine-learning/releases), pokud je požadované vydání publikováno, nebo [aktuální vývojovou verzi z větve main](https://github.com/MaStr16/Learning-machine-learning/archive/refs/heads/main.zip).
2. Rozbalte stažený archiv.
3. Spusťte PyCharm.
4. Pomocí tlačítka **Open** otevřete rozbalenou složku projektu.
5. Nastavte Python interpreter a vytvořte virtuální prostředí (`.venv`).
6. V terminálu PyCharmu spusťte:

   ```bash
   python -m pip install -r requirements.txt
   ```

7. Spusťte soubor `main.py`.

Takto stažený projekt není propojen s GitHubem. Pro získání novější verze aplikace je nutné stáhnout nový ZIP archiv. Pro společnou výuku je vhodné, aby všichni studenti používali stejné vydání.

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
10. Používejte natrénovaný model k predikcím; neznámé vstupy můžete ponechat prázdné, pokud zadáte alespoň jednu platnou hodnotu.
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
├── docs/
│   └── images/
│       └── ...
│
├── datasets/
│   └── GDPDILEX_class.xlsx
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
│   │   ├── trainer.py
│   │   └── predictor.py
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
├── .gitignore
├── CHANGELOG.md
├── main.py
├── requirements.txt
└── README.md
```

### Odpovědnosti jednotlivých balíčků

| Balíček | Odpovědnost |
|---|---|
| `lml.data` | Načítání, čištění a validace dat |
| `lml.network` | Architektura neuronových sítí, trénování, vyhodnocování a predikce |
| `lml.gui` | Grafické uživatelské rozhraní |
| `lml.visualization` | Vizualizace architektury neuronových sítí |
| `lml.storage` | Ukládání, import a export modelů |
| `datasets` | Připravené výukové datové sady |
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
| `test_prediction.py` | Predikce natrénovaných modelů, validace vstupů, imputace a její zachování po importu |
| `test_network_preview.py` | Správnost vizualizované architektury |
| `test_integration.py` | Spolupráce komponent, navigace, import a export modelů |

Testování zahrnuje mimo jiné ověřování různých konfigurací neuronových sítí, klasifikačních a regresních úloh, předzpracování dat a zachování predikčního chování modelu po jeho exportu a následném importu.

Při ověření verze 1.1.0 prošlo všech **169 testovacích případů**, z toho 58 v modulu `test_prediction.py`. Testy neúplných vstupů pokrývají klasifikaci i regresi, ověřují medián trénovacích dat, kódování chybějících kategorií, skutečný tensor předávaný síti, odmítnutí prázdného zadání a zachování imputace po exportu a importu. Předzpracování se při predikci nesmí znovu učit.

### Spuštění všech testů

Pokud pytest ještě není nainstalovaný, spusťte nejprve:

```bash
python -m pip install pytest
```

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
- [ ] Export parametrů předzpracování dat do samostatného přenositelného formátu.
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
- [x] Samostatný modul pro predikci.
- [ ] Samostatný modul pro vyhodnocování modelů.
- [ ] Sjednocení předzpracování dat pro trénování a vizualizaci.
- [ ] Rozšíření typových anotací a datových tříd pro konfiguraci a výsledky.
- [ ] Oddělení trénování od ukládání modelů.
- [ ] Znovupoužitelné komponenty grafického rozhraní.
- [ ] Centralizované řízení aplikace.
- [ ] Rozšíření pokrytí automatizovanými testy.
- [ ] Dokumentace pro vývojáře.

### 8. Zpracování dat a neúplných vstupů

- [x] Standardizace numerických vstupů.
- [x] One-Hot Encoding kategoriálních vstupů.
- [x] Doplňování chybějících vstupních hodnot při trénování (SimpleImputer).
- [x] Predikce s neúplnými vstupy pomocí již naučeného předzpracování.
- [x] Zachování funkčnosti imputace po exportu a importu modelu.
- [x] Automatizované testování predikcí s neúplnými vstupy.
- [ ] Volitelné metody doplňování chybějících hodnot (KNNImputer, IterativeImputer).
- [ ] Indikátory chybějících hodnot (Missing Indicators).
- [ ] Trénování s náhodně vynechávanými vstupy (Feature Dropout).
- [ ] Porovnávání metod reprezentace kategoriálních dat včetně učených embeddingů.

### 9. Další zvažované oblasti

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

## Verze a stav projektu

Verze **1.0.0** představuje první ucelené vydání LML zaměřené na plně propojené neuronové sítě. Verze **1.1.0** přidává podporu predikcí s neúplnými vstupy a rozšiřuje související testování.

Projekt používá verzování ve formátu MAJOR.MINOR.PATCH: zásadní nekompatibilní změny, zpětně kompatibilní nové funkce a opravy chyb. Verze aplikace je nezávislá na verzi souborového formátu `.lml`.

Projekt je nadále v aktivním vývoji a je postupně rozšiřován na základě zkušeností s praktickou výukou strojového učení. Historii změn jednotlivých verzí najdete v souboru [CHANGELOG.md](CHANGELOG.md).

Přehled publikovaných vydání je dostupný v sekci [Releases](https://github.com/MaStr16/Learning-machine-learning/releases).

Dlouhodobou vizí je vytvořit jednotné interaktivní výukové prostředí, ve kterém bude možné postupně objevovat principy umělé inteligence – od jednoduchého neuronu přes plně propojené a konvoluční neuronové sítě až po embeddingy a základní mechanismy jazykových modelů.
