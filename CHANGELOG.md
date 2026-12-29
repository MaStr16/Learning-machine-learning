# Historie změn

Záznam významných změn projektu Learning Machine Learning (LML).
Projekt používá verzování ve formátu MAJOR.MINOR.PATCH. Verze aplikace a verze formátu souboru `.lml` jsou na sobě nezávislé.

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

[1.1.0]: https://github.com/MaStr16/Learning-machine-learning/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/MaStr16/Learning-machine-learning/tree/v1.0.0
