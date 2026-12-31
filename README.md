# Learning Machine Learning (LML)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Tkinter](https://img.shields.io/badge/GUI-Tkinter-blue)
![pytest](https://img.shields.io/badge/Testing-pytest-0A9EDC?logo=pytest&logoColor=white)
![Version](https://img.shields.io/badge/Version-1.2.0-blue)
[![Python tests](https://github.com/MaStr16/Learning-machine-learning/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/MaStr16/Learning-machine-learning/actions/workflows/tests.yml)
![Status](https://img.shields.io/badge/Status-Active%20Development-green)

**Interaktivní výukové prostředí pro objevování, tvorbu, trénování a pochopení neuronových sítí.**

Learning Machine Learning (LML) je vzdělávací projekt zaměřený na praktickou výuku strojového učení, neuronových sítí a umělé inteligence. Je určen především studentům a učitelům informatiky, ale také všem zájemcům, kteří chtějí porozumět principům fungování moderních systémů umělé inteligence.

Aplikace umožňuje vytvářet vlastní neuronové sítě, trénovat je nad reálnými daty, experimentovat s jejich architekturou a parametry, sledovat průběh učení a následně využívat natrénované modely k praktickým predikcím.

To vše prostřednictvím grafického uživatelského rozhraní, bez nutnosti psát vlastní programový kód.

Hlavním cílem projektu není pouze vytvořit funkční model, ale především pochopit, **jak a proč se neuronová síť učí**.

## Obsah

- [Didaktická koncepce](#didaktická-koncepce)
- [Novinky ve verzi 1.2.0](#novinky-ve-verzi-120)
- [Současná funkcionalita – plně propojené neuronové sítě](#současná-funkcionalita--plně-propojené-neuronové-sítě)
- [Omezení verze 1.2](#omezení-verze-12)
- [Cvičné datové sady](#cvičné-datové-sady)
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
- Proč oddělujeme trénovací, kalibrační a testovací data a jaký je mezi nimi rozdíl?
- Jak velká je chyba regresního modelu a jak interpretovat predikční interval?
- Jak ovlivňuje kvalita vstupních dat výslednou predikci?
- Proč složitější neuronová síť nemusí být vždy lepší?
- Jakým způsobem se v neuronových sítích reprezentují informace?

Dlouhodobým cílem je vytvořit komplexní výukové prostředí pokrývající nejen klasické plně propojené neuronové sítě, ale také konvoluční sítě, vektorové reprezentace informací (embeddingy) a další principy využívané moderní umělou inteligencí.

## Novinky ve verzi 1.2.0

Verze **1.2.0** rozšiřuje regresní úlohy o názornější vyhodnocení chyb, kalibraci predikčních intervalů a podporu predikce celočíselných počtů.

- **PoissonNLLLoss** – nová ztrátová funkce pro regresi nezáporných celočíselných počtů, například vstřelených gólů.
- **Detail regresního testování** – skutečné a předpovězené hodnoty, podepsané odchylky jednotlivých výstupů a maximální absolutní chyba.
- **Barevné hodnocení chyb** – nastavitelná spodní a horní hranice pro zelené, žluté a červené označení testovacích vzorků. Barvy lze změnit bez dalšího trénování.
- **Volitelná kalibrační množina** – nezávislá data pro výpočet predikčních intervalů; kalibrace je dostupná se všemi podporovanými regresními loss funkcemi.
- **Predikční intervaly 25 %, 50 %, 80 % a 95 %** – číselné i grafické zobrazení pro každý regresní výstup.
- **Export a import kalibrovaných modelů** – parametry intervalů se ukládají do souborů `.lml`, takže je lze zobrazovat i bez původní datové sady.
- **Nové cvičné datové sady** – Iris pro klasifikaci, Real Estate Valuation pro regresi a fotbalová data s předzápasovým útočným a obranným Elo, výhodou domácího prostředí a skutečným počtem gólů.
- Rozšířené testování Poissonovy regrese, hraničních hodnot chyb, oddělení dat, kalibrace, vizualizace a zpětné kompatibility modelů.

Funkce predikce s neúplnými vstupy z verze 1.1.0 zůstává zachována. Klasifikace nadále používá své původní rozdělení dat a zobrazení skóre Softmaxu.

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
- Rozdělení dat na trénovací a testovací množinu; u regrese volitelně také na samostatnou kalibrační množinu.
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
| Calibration Size | Volitelný podíl kalibračních dat u regrese (v procentech celé datové sady) |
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

| Funkce | Klasifikace | Regrese | Účel |
|---|---|---|---|
| CrossEntropyLoss | ano | ne | Standardní klasifikace z logitů |
| NLLLoss | ano | ne | Klasifikace s logaritmem pravděpodobností |
| MSELoss | ano | ano | Průměrná kvadratická chyba |
| L1Loss | ano | ano | Průměrná absolutní chyba |
| PoissonNLLLoss | ne | ano | Modelování nezáporných celočíselných počtů |

U klasifikace s MSELoss či L1Loss se porovnávají skóre Softmaxu s one-hot reprezentací tříd. U běžné regrese se porovnávají přímo numerické hodnoty.

**Poissonova regrese:** LML ověřuje, že všechny platné cílové hodnoty jsou nezáporné a celočíselné (například počet gólů). Lineární výstup reprezentuje logaritmus očekávaného počtu; před zobrazením predikce a výpočtem MAE se převede exponenciálou zpět do původních jednotek. Výsledná predikce je očekávaný počet, a proto může být desetinná. Nejde o pravděpodobnost konkrétního skóre zápasu.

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
- Podepsaná odchylka každého regresního výstupu a barevné hodnocení maximální absolutní chyby.
- Opakované trénování s různými konfiguracemi a návrat k výběru dat bez restartování aplikace.

![Graf trénovací ztráty po 100 epochách a souhrn výsledků na testovacích datech.](docs/images/03_po_treninku.png)

*Graf trénovací ztráty po 100 epochách a souhrn výsledků na testovacích datech.*

![Detail hodnot ztrátové funkce a jejich změn v jednotlivých epochách.](docs/images/04_detail1.png)

*Detail hodnot ztrátové funkce a jejich změn v jednotlivých epochách.*

![Porovnání skutečných a predikovaných tříd na testovacích datech; zeleně správné a červeně chybné predikce.](docs/images/05_detail2.png)

*Porovnání skutečných a predikovaných tříd na testovacích datech; zeleně správné a červeně chybné predikce.*

Uvedená přesnost 45,69 % je výsledkem konkrétního ukázkového experimentu, nikoli obecnou mírou přesnosti aplikace.

#### Barevné hodnocení regresních chyb

Odchylka je definována jako **predikce − skutečnost**. Záporná odchylka znamená podhodnocení, kladná nadhodnocení. U více výstupů rozhoduje o barvě celého řádku největší absolutní odchylka.

| Barva | Podmínka |
|---|---|
| 🟢 Zelená | Chyba je nejvýše rovna spodní hranici |
| 🟡 Žlutá | Chyba je nad spodní hranicí, ale nejvýše rovna horní hranici |
| 🔴 Červená | Chyba překračuje horní hranici |

Výchozí hranice jsou 0,1 a 1,0 v původních jednotkách výstupů. Uživatel je může upravit pomocí tlačítka **Použít** bez změny modelu, predikcí nebo loss. Přípustné jsou nezáporné konečné hodnoty, spodní hranice nesmí překročit horní. Při porovnávání různých modelů je vhodné používat stejné hranice; u výstupů s různými jednotkami je nutné interpretovat maximum s ohledem na rozdílné měřítko.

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
- Predikční intervaly u kalibrovaných regresních modelů včetně výběru jednotlivých výstupních proměnných.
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

#### Kalibrace a predikční intervaly u regrese

Regresní predikce sama o sobě neudává, jak velkou odchylku lze u nové skutečné hodnoty očekávat. LML proto umožňuje zapnout volitelnou konformní kalibraci (*split conformal prediction*), nezávislou na zvolené regresní ztrátové funkci.

Při výchozím nastavení (testovací podíl 20 %, kalibrační podíl 10 %) se data rozdělí přibližně takto:

| Množina | Podíl | Účel |
|---|---:|---|
| Trénovací | 70 % | Naučení předzpracování vstupů a vah neuronové sítě |
| Kalibrační | 10 % | Odhad šířky predikčních intervalů z absolutních chyb již natrénovaného modelu |
| Testovací | 20 % | Nezávislé hodnocení chyby a skutečného pokrytí intervalů |

Podíly lze změnit, kalibraci lze vypnout a skutečný počet řádků závisí na zaokrouhlení. Kalibrační ani testovací data se nepoužívají k učení předzpracování nebo vah.

Pro každý výstup se samostatně vypočtou absolutní kalibrační chyby. Pro požadovanou hladinu pokrytí p (vyjádřenou číslem od 0 do 1) je poloměr intervalu zvolen jako k-tá nejmenší chyba, kde k = ⌈(n + 1) · p⌉ a n je počet kalibračních vzorků. Interval je symetrický kolem bodové predikce. Při příliš malém počtu vzorků nelze některé hladiny konečně odhadnout; například pro 95 % je potřeba alespoň 19 kalibračních řádků.

V predikčním okně jsou dostupné intervaly **25 %, 50 %, 80 % a 95 %**. Čím vyšší požadované pokrytí, tím širší nebo stejně široký interval.

![Regresní predikce ceny nemovitosti se čtyřmi predikčními intervaly.](docs/images/08_predikce_regrese.png)

*Ukázka predikce ceny nemovitosti – čtyři hladiny konformních intervalů. Na obrázku jsou výsledky konkrétního modelu, nikoli obecná přesnost LML.*

**Interpretace:** Při statisticky srovnatelných (výměnných) kalibračních a budoucích pozorováních poskytuje konformní metoda požadované marginální pokrytí pro každý výstup. Nejde o individuální pravděpodobnost správnosti jedné konkrétní predikce ani o společnou garanci pokrytí všech výstupů. Šířka intervalu daného výstupu je při základní metodě konstantní; model ji nepřizpůsobuje konkrétním zadávaným hodnotám. Testovací pokrytí se počítá samostatně a ukládá do metadat, ale zjednodušené predikční okno zobrazuje pouze intervaly.

**Didaktický experiment:** Porovnejte různé velikosti kalibrační množiny, vliv nepřesnosti modelu na intervaly a rozdíl mezi bodovou predikcí a požadovaným pokrytím. Intervaly neřeší změnu rozdělení dat v čase; například u fotbalových predikcí je pro realistickou evaluaci vhodné oddělit budoucí zápasy časově.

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
- U modelů PoissonNLLLoss informaci o způsobu interpretace výstupu.
- U kalibrovaných regresních modelů hladiny, poloměry intervalů, počty kalibračních a testovacích řádků a testovací pokrytí.

Původní trénovací datová sada není součástí exportovaného modelu. Parametry imputace jsou však uloženy spolu s modelem, takže funkce predikce s neúplnými vstupy nevyžaduje původní dataset. Verze formátu `.lml` je 1 pro běžné modely a 2 pro modely PoissonNLLLoss, u nichž je nutné zachovat způsob interpretace výstupu. Kalibrační metadata jsou volitelná.

Model lze importovat z úvodního i predikčního okna. Model lze po importu okamžitě používat k predikcím bez nutnosti opětovného trénování. Současně lze upravit názvy vstupních a výstupních polí i další prvky predikčního rozhraní. Starší modely bez kalibrace zůstávají použitelné, ale nemají predikční intervaly. Aplikace načítá i dřívější kalibrované modely se třemi hladinami (50 %, 80 % a 95 %); k získání 25% intervalu je třeba nová kalibrace při trénování. Nové soubory nemusejí fungovat v předchozí verzi aplikace.

Do budoucna je plánována podpora dalších formátů umožňujících využívat natrénované modely také mimo prostředí LML.

> **Bezpečnostní upozornění:** Současný formát využívá serializaci Python objektů. Načtení nedůvěryhodného souboru může spustit libovolný kód. Importujte pouze modely z důvěryhodných zdrojů. Kompatibilita závisí také na verzích použitých knihoven.

![Úprava zobrazovaných popisků a vzhledu při importu natrénovaného modelu.](docs/images/07_import.png)

*Úprava zobrazovaných popisků a vzhledu při importu natrénovaného modelu.*

## Omezení verze 1.2

- Podpora plně propojených sítí a tabulkových dat, nikoli CNN nebo textových modelů.
- Pouze učení s učitelem; všechny výstupy jednoho modelu mají stejný typ úlohy (klasifikace nebo regrese).
- Při interaktivní predikci musí být zadán alespoň jeden platný vstup.
- Imputace využívá jednoduché pevné strategie; při velkém počtu chybějících hodnot nebo neobvyklých vstupech může být predikce méně spolehlivá. Aplikace automaticky nevyhodnocuje míru nejistoty způsobenou imputací.
- Volitelná kalibrační množina u regrese neslouží jako validační množina pro výběr hyperparametrů nebo předčasné ukončení trénování. Samostatná validační množina zatím není podporována.
- Konformní intervaly mají u daného výstupu konstantní šířku, předpokládají výměnnost pozorování a neodhadují individuální nejistotu či společné pokrytí více výstupů.
- Rozdělení dat je náhodné; časové rozdělení dat (například pro predikci budoucích sportovních zápasů) zatím není součástí grafického rozhraní.
- Omezený výběr hodnoticích metrik a regularizačních technik.
- Export pouze do nativního formátu `.lml`; pro použití je potřeba kompatibilní prostředí LML.
- Aplikace vyžaduje Python a příslušné knihovny.

## Cvičné datové sady

V adresáři `datasets/` jsou připravené datové sady pro různé typy výukových experimentů:

| Datová sada | Soubor                              | Doporučená úloha |
|---|-------------------------------------|---|
| Gapminder | `GDPDILEX_class.xlsx`               | Klasifikace nebo regrese očekávané délky života |
| Iris | `iris.csv`                          | Vícetřídní klasifikace druhů kosatce |
| Real Estate Valuation | `real_estate.xlsx`                  | Regrese ceny nemovitosti a predikční intervaly |
| Fotbalové zápasy | `elo_matches.csv`                   | Vícevýstupová regrese počtu gólů |
| Fotbalové Elo | `elo_ranking_not_for_training.xlsx` | Přehled hodnocení týmů pro zadávání predikcí |

### Gapminder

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
| Změna velikosti kalibrační množiny | Jak se mění šířka a dostupnost predikčních intervalů? |
| Porovnání MSELoss a PoissonNLLLoss | Jak se liší modely odhadu počtu fotbalových gólů? |
| Změna náhodného seedu | Proč mohou stejně nakonfigurované modely dosahovat různých výsledků? |

Pro smysluplné porovnávání experimentů je vhodné měnit vždy pouze jeden parametr a ostatní nastavení včetně seedu rozdělení dat ponechat stejné. Opakované vybírání konfigurace podle testovacích výsledků může vést k optimistickému odhadu kvality modelu; pro nezávislé závěrečné hodnocení je vhodné použít další, dosud nepoužitá data.

### Zdroj dat cvičné datové sady

**Gapminder Foundation**

- Webové stránky: https://www.gapminder.org/
- Datové sady: https://www.gapminder.org/data/

Cvičná datová sada byla připravena pro vzdělávací účely na základě dat dostupných prostřednictvím Gapminderu.

### Fotbalové Elo a predikce počtu gólů

V adresáři `datasets` jsou také soubory:

| Soubor                                                                          | Obsah |
|---------------------------------------------------------------------------------|---|
| [elo_matches.csv](datasets/elo_matches.csv)                                     | Zápasy anglických týmů s předzápasovými hodnotami útočného a obranného Elo, výhodou domácího prostředí a skutečnými góly obou týmů |
| [elo_ranking_not_for_training.xlsx](datasets/elo_ranking_not_for_training.xlsx) | Žebříček týmů podle Elo |

Pro vícevýstupovou regresi lze zvolit vstupy `HomeAttackElo`, `HomeDefenceElo`, `HomeAdvantage`, `AwayAttackElo`, `AwayDefenceElo` a výstupy `HomeGoals`, `AwayGoals`. Názvy týmů lze použít jako další kategoriální vstupy nebo je vynechat. **PoissonNLLLoss** je pro počet gólů vhodnou alternativou MSELoss a L1Loss. Výsledkem jsou očekávané počty gólů, nikoli automaticky pravděpodobnost výhry nebo přesného skóre.

Hodnoty Elo jsou odvozenými ukazateli z projektu [Football Elo Maker (MaStr16)](https://github.com/MaStr16/Football-Elo-Maker); nejde o oficiální ratingy společnosti Opta.

**Původní zdroj výsledků:** Sean Elvidge, *English Football League Data*, [England-football-results](https://github.com/seanelvidge/England-football-results), soubor [League_Results.csv](https://github.com/seanelvidge/England-football-results/blob/main/League_Results.csv). Licence původní kompilace a vlastních příspěvků autora je [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); podrobnosti a výjimky pro obsah třetích stran jsou v [LICENCE.md](https://github.com/seanelvidge/England-football-results/blob/main/LICENCE.md). Data byla zpracována do odvozených Elo hodnot a výukových tabulek. Při dalším šíření zachovejte zdroj, autora a licenční informace.

### Iris – klasifikace druhů kosatce

Datová sada obsahuje 150 pozorování tří druhů kosatců (po 50 vzorcích), čtyři numerické vstupy a jeden kategoriální výstup. Neobsahuje chybějící hodnoty a je vhodná pro první klasifikační experimenty.

| Vstup / výstup | Význam |
|---|---|
| Sepal length | Délka kališního lístku (cm) |
| Sepal width | Šířka kališního lístku (cm) |
| Petal length | Délka korunního lístku (cm) |
| Petal width | Šířka korunního lístku (cm) |
| Class / Species (výstup) | Setosa, Versicolor nebo Virginica |

V LML zvolte čtyři numerické sloupce jako vstupy a druh kosatce jako výstup. Doporučený první experiment: jedna skrytá vrstva s 8 neurony, ReLU, Adam, CrossEntropyLoss, learning rate 0,01, 200 epoch a testovací podíl 20 %. Nastavení je pouze výchozím bodem pro experimenty.

**Přiložený soubor:** `datasets/iris.csv`.

**Původní zdroj a licence:** R. A. Fisher (1936), *Iris*, UCI Machine Learning Repository. [Datová sada](https://archive.ics.uci.edu/dataset/53/iris) · [DOI: 10.24432/C56C76](https://doi.org/10.24432/C56C76) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pro snazší import do LML je datová sada poskytována v CSV podobě s hlavičkami sloupců.

### Real Estate Valuation – regrese ceny nemovitosti

Datová sada obsahuje 414 historických pozorování nemovitostí z oblasti Sindian (New Taipei City, Tchaj-wan), šest numerických vstupů a jeden numerický výstup. Neobsahuje chybějící hodnoty. Je vhodná pro názorné porovnávání bodových predikcí, skutečných hodnot a konformních predikčních intervalů.

| Sloupec | Význam | Role |
|---|---|---|
| No | Identifikátor záznamu | Nezahrnovat |
| X1 transaction date | Datum transakce | Vstup |
| X2 house age | Stáří nemovitosti v letech | Vstup |
| X3 distance to the nearest MRT station | Vzdálenost od stanice metra (m) | Vstup |
| X4 number of convenience stores | Počet dostupných obchodů | Vstup |
| X5 latitude | Zeměpisná šířka | Vstup |
| X6 longitude | Zeměpisná délka | Vstup |
| Y house price of unit area | Cena na jednotku plochy | Výstup |

Výstupní cena je vyjádřena v desítkách tisíc tchajwanských dolarů na jednotku plochy ping (přibližně 3,3 m²). Doporučený první experiment: skryté vrstvy 32 a 16 neuronů, ReLU, Adam, MSELoss, learning rate 0,01, 500 epoch a rozdělení dat 60 % trénovací, 20 % kalibrační, 20 % testovací. Pro barevné hodnocení regresních chyb lze začít spodní hranicí 3 a horní 8. Nejde o optimalizovanou konfiguraci ani o oficiální benchmark.

**Přiložený soubor:** `datasets/real_estate.xlsx`.

**Původní zdroj a licence:** I-Cheng Yeh (2018), *Real Estate Valuation*, UCI Machine Learning Repository. [Datová sada](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set) · [DOI: 10.24432/C5J30W](https://doi.org/10.24432/C5J30W) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Datová sada je poskytována ve formátu Excel pod zkráceným názvem souboru.

Licence CC BY 4.0 umožňuje sdílet a upravovat oba datasety při uvedení autora, zdroje, licence a případných změn. Při dalším šíření zachovejte tyto informace i případná původní upozornění. Licence dat není automaticky licencí zdrojového kódu LML.

### Další ověřené datové sady pro experimentování

Následující datové sady nejsou součástí repozitáře, lze je stáhnout samostatně z UCI Machine Learning Repository:

| Datová sada | Úloha | Zdroj |
|---|---|---|
| Auto MPG | Regrese spotřeby automobilů | [UCI Auto MPG](https://archive.ics.uci.edu/dataset/9/auto-mpg) |
| Concrete Compressive Strength | Regrese pevnosti betonu | [UCI Concrete Compressive Strength](https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength) |

Při převodu do CSV zachovejte hlavičky sloupců a při sdílení uveďte původní zdroj a licenční podmínky.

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
7. Nastavte parametry trénování. U regrese případně zapněte predikční intervaly a zvolte kalibrační podíl.
8. Spusťte trénování.
9. Sledujte průběh učení a vyhodnoťte výsledky. U regrese lze nastavit hranice barevného hodnocení testovacích chyb.
10. Používejte natrénovaný model k predikcím; neznámé vstupy můžete ponechat prázdné, pokud zadáte alespoň jednu platnou hodnotu. Kalibrované regresní modely zobrazují dostupné predikční intervaly.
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
│   ├── GDPDILEX_class.xlsx
│   ├── iris.csv
│   ├── real_estate.xlsx
│   ├── elo_matches.csv
│   └── elo_ranking_not_for_training.xlsx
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
│   │   ├── calibration.py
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
│   │   ├── network_preview.py
│   │   └── interval_plot.py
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
│   ├── test_integration.py
│   ├── test_poisson.py
│   └── test_calibration.py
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
| `lml.network` | Architektura neuronových sítí, trénování, vyhodnocování, kalibrace a predikce |
| `lml.gui` | Grafické uživatelské rozhraní |
| `lml.visualization` | Vizualizace architektury neuronových sítí a predikčních intervalů |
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
| `test_training.py` | Trénování, optimalizátory, vyhodnocování a barevné hodnocení regresních chyb |
| `test_prediction.py` | Predikce natrénovaných modelů, validace vstupů, imputace a její zachování po importu |
| `test_network_preview.py` | Správnost vizualizované architektury |
| `test_integration.py` | Spolupráce komponent, navigace, import a export modelů |
| `test_poisson.py` | Poissonova loss, validace celočíselných cílů, predikce a export/import |
| `test_calibration.py` | Nezávislé rozdělení dat, konformní kvantily, pokrytí, graf, export/import a starší modely |

Testování zahrnuje mimo jiné ověřování různých konfigurací neuronových sítí, klasifikačních a regresních úloh, předzpracování dat a zachování predikčního chování modelu po jeho exportu a následném importu.

Pro verzi 1.2.0 testovací sada pokrývá také obě nastavitelné hranice regresních chyb, chybné vstupy, všechny podporované regresní loss funkce s kalibrací, výpočet čtyř predikčních intervalů, zachování metadat po exportu/importu a kompatibilitu starších modelů. Předzpracování se při predikci ani kalibraci nesmí znovu učit. Při ověření verze 1.2.0 prošlo všech **242 testovacích případů** (oproti 169 ve verzi 1.1.0).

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
- [x] Zachování kalibračních parametrů a Poissonovy regrese při exportu/importu.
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
- [x] Barevné hodnocení regresních chyb s nastavitelnými hranicemi.
- [x] PoissonNLLLoss pro regresi počtů.
- [x] Volitelná kalibrační množina pro regresi a konformní predikční intervaly.
- [ ] Podpora časového rozdělení dat pro predikci budoucích pozorování.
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
- [x] Fotbalová cvičná data pro vícevýstupovou regresi.
- [x] Přiložené výukové datové sady Iris a Real Estate Valuation.
- [x] Grafické zobrazení predikčních intervalů.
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

Verze **1.0.0** představuje první ucelené vydání LML zaměřené na plně propojené neuronové sítě. Verze **1.1.0** přidává predikce s neúplnými vstupy. Verze **1.2.0** rozšiřuje regresi o PoissonNLLLoss, barevné hodnocení chyb a kalibrované predikční intervaly.

Projekt používá verzování ve formátu MAJOR.MINOR.PATCH: zásadní nekompatibilní změny, zpětně kompatibilní nové funkce a opravy chyb. Verze aplikace je nezávislá na verzi souborového formátu `.lml`.

Projekt je nadále v aktivním vývoji a je postupně rozšiřován na základě zkušeností s praktickou výukou strojového učení. Historii změn jednotlivých verzí najdete v souboru [CHANGELOG.md](CHANGELOG.md).

Přehled publikovaných vydání je dostupný v sekci [Releases](https://github.com/MaStr16/Learning-machine-learning/releases).

Dlouhodobou vizí je vytvořit jednotné interaktivní výukové prostředí, ve kterém bude možné postupně objevovat principy umělé inteligence – od jednoduchého neuronu přes plně propojené a konvoluční neuronové sítě až po embeddingy a základní mechanismy jazykových modelů.
