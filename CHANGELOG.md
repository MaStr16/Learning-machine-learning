# Historie změn

Záznam významných změn projektu Learning Machine Learning (LML).
Projekt používá verzování ve formátu MAJOR.MINOR.PATCH. Verze aplikace a verze formátu souboru `.lml` jsou na sobě nezávislé.

## [1.2.0] – 2026-12-31

### Přidáno

- PoissonNLLLoss pro regresi nezáporných celočíselných počtů; validace cílů a převod logaritmického výstupu na očekávaný počet.
- Detail regresních testovacích dat s odchylkami predikce od skutečnosti pro každý výstup a maximální absolutní chybou.
- Nastavitelné spodní a horní hranice absolutní chyby a barevné označení testovacích řádků (zelená, žlutá, červená).
- Volitelná kalibrační množina u regrese oddělená od trénovacích a testovacích dat; výchozí podíly 70 : 10 : 20.
- Konformní predikční intervaly 25 %, 50 %, 80 % a 95 % pro každý výstup, nezávisle na podporované regresní loss funkci.
- Grafické zobrazení intervalů v predikční aplikaci, přepínání výstupů a upozornění na nedostatečná kalibrační data.
- Ukládání kalibračních parametrů a testovacího pokrytí do exportovaných modelů.
- Cvičné fotbalové datové sady `elo_matches.csv` a `elo_ranking.xlsx` a ukázka regresní aplikace v dokumentaci.

### Změněno

- Kompatibilní nabídka ztrátových funkcí podle typu úlohy.
- Barevné hodnocení lze měnit bez opakovaného trénování; zobrazení intervalů je zjednodušené a seřazené od 25 % k 95 % shora dolů.
- Náhled architektury používá stejné rozdělení dat jako trénování.
- README rozšířeno o Poissonovu regresi, konformní kalibraci, výukové experimenty, omezení, zdroje dat a aktuální strukturu projektu.
- Odstranění verzovaných souborů `__pycache__` a `.pyc`.

### Testování

- Testy Poissonovy regrese včetně odmítnutí neplatných cílů, interpretace výstupu a exportu/importu.
- Testy obou hranic regresních chyb, přebarvení řádků, neplatných hodnot a více výstupů.
- Testy nezávislého rozdělení dat, konformních kvantilů, testovacího pokrytí, vykreslení grafu a zachování kalibračních metadat.
- Testy kompatibility starších modelů a nezměněného chování klasifikace.
- Celá testovací sada: 242 úspěšných případů (73 navíc oproti verzi 1.1.0).

### Kompatibilita

- Běžné modely nadále používají formát `.lml` verze 1, Poissonovy modely používají formát verze 2. Číslo formátu je nezávislé na verzi aplikace.
- Starší modely bez kalibrace lze importovat a používat; predikční intervaly získají až po novém trénování s kalibrací.
- Dřívější kalibrované modely se třemi hladinami lze načíst bez změny výsledků. Pro novou 25% hladinu je nutná nová kalibrace.
- Nové modely Poissonovy regrese nebo nové kalibrační struktury nemusejí být kompatibilní se staršími vydáními aplikace.

## [1.1.0] – 2026-12-29

### Přidáno

- Predikce s neúplnými numerickými i kategoriálními vstupy u klasifikace a regrese.
- Využití již naučeného předzpracování: chybějící numerické hodnoty se nahrazují mediánem trénovací množiny, kategoriální hodnoty kategorií `(missing)`.
- Prázdná volba v rozbalovacích seznamech kategoriálních vstupů.
- Upozornění v predikčním okně na možnou nižší spolehlivost predikce s neúplnými vstupy.

### Změněno

- Validace vstupů nyní vyžaduje alespoň jednu platnou hodnotu namísto všech vstupů.
- Predikční logika zpracovává prázdný text, mezery, None, NaN a vynechané klíče jako chybějící hodnoty. Neplatné číselné řetězce a nekonečné hodnoty jsou nadále odmítnuty.
- Metoda predikce přijímá numerické hodnoty nejen v textové podobě, ale také přímo jako čísla.
- Kategoriální pole již automaticky nepředvybírají první kategorii; ve výchozím stavu jsou prázdná.
- README rozšířeno o novou funkcionalitu, její omezení a didaktické využití.

### Testování

- Testy chybějících numerických a kategoriálních hodnot, vynechaných vstupů a zcela prázdného zadání.
- Ověření, že imputace používá medián trénovacích dat a že skutečný vstupní tensor obsahuje správně předzpracované hodnoty.
- Ověření, že se při predikci předzpracování znovu neučí.
- Ověření zachování imputačních parametrů a predikcí s neúplnými vstupy po exportu a importu modelu.
- 58 úspěšných predikčních testovacích případů; celá testovací sada: 169 úspěšných případů.

### Kompatibilita

- Verze formátu `.lml` zůstává 1. Nedošlo ke změně jeho struktury.
- Importované modely s kompatibilním předzpracováním lze využít k predikci s neúplnými vstupy bez opětovného trénování a bez původního datasetu.

## [1.0.0] – 2026-12-29

První stabilní vydání projektu LML zaměřené na plně propojené neuronové sítě a praktickou výuku strojového učení nad tabulkovými daty.

### Hlavní funkcionalita

- Import CSV a Excelu, výběr vstupních a výstupních sloupců a konfigurace predikčního rozhraní.
- Numerické i kategoriální vstupy, automatické předzpracování dat a rozdělení na trénovací a testovací množinu.
- Klasifikace a regrese, včetně více výstupních proměnných.
- Konfigurovatelná architektura plně propojených sítí, aktivační funkce, optimalizátory a parametry trénování.
- Náhled architektury neuronové sítě před trénováním, graf ztráty a výsledky na testovacích datech.
- Interaktivní predikční okno s vlastními popisky.
- Export a import modelů ve formátu `.lml`.
- Cvičný dataset založený na datech Gapminderu.
- Automatizované jednotkové a integrační testy a GitHub Actions.

[1.2.0]: https://github.com/MaStr16/Learning-machine-learning/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/MaStr16/Learning-machine-learning/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/MaStr16/Learning-machine-learning/tree/v1.0.0
