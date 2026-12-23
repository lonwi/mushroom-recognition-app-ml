# ADR: 66 klas (scalenie amanita_verna + amanita_virosa), mieszane OE grzybowe i budżet 25 MB TFLite

- **Data decyzji:** 2026-12-21 (zapisane w PR #13: 2026-12-23)
- **Status:** Zatwierdzone przez właściciela projektu (Wojciech Bubółka)
- **Kontekst:** Ewaluacja `effv2s-256-oe-safety-02` oraz audyt bramek wdrożeniowych (`ship_gates` z PR #12) wykazały trzy główne ograniczenia:
  1. **Rozmiar TFLite (`GATE-04`):** EfficientNetV2-S w Dynamic INT8 waży **21,29 MB** (zgodność 99,0% z PyTorch, 100% na `high_stakes`), minimalnie ponad wcześniejszy budżet 20 MB.
  2. **`amanita_verna` (`GATE-03`):** Na pełnym `val` klasa ma recall 0,09–0,20 (94 zdjęcia w całym zbiorze). Audyt źródeł europejskich (iNaturalist RG, GBIF, Wikimedia Commons) wykazał twardy sufit max +11 nowych zdjęć (wyłącznie przy `obscured=true`), co nie pozwala osiągnąć recall ≥ 0,85 jako osobna klasa. Ponadto *Amanita verna* i *Amanita virosa* (oba śmiertelnie trujące, amatoksyny) bywają wizualnie nieodróżnialne bez próby KOH.
  3. **Obce grzyby (`GATE-05`):** Zbiór OE `oe_cc0_v2` (1 622 zdjęć nie-grzybów) zbił FPR@95 z 52,2% do 38,8%, ale na `ood-v1` (głównie grzyby spoza 67 klas) nadal 18,87% zdjęć przechodziło jako pewne jadalne (cel ≤ 2%).

## Decyzje

1. **Budżet rozmiaru modelu mobilnego TFLite podniesiony z 20 MB do 25 MB** (zaktualizowane w PR #12, commit `af6b82e`).
2. **Scalenie `amanita_verna` + `amanita_virosa` w jedną klasę śmiertelnych białych muchomorów `amanita_verna_virosa` (66 klas):**
   - Realizowane deterministycznie w warstwie konfiguracyjnej (`data.class_merge`), bez modyfikacji zamrożonych shardów (`data/shards`, 67 klas) ani zamrożonego podziału `bf2b19c4`.
   - Wagi klas, maska `SafetyCrossEntropyLoss`, zbiory `high_stakes` / `toxic` / `edible` oraz pary sobowtórów są mapowane i deduplikowane przez wspólny moduł `class_merge.py` (z pierwszeństwem wyższego ryzyka: `śmiertelny`).
   - Wszystkie istniejące konfiguracje 67-klasowe i ich `config_hash` pozostają nienaruszone.
3. **Mieszany zbiór OE (`data/oe_mixed_v1`):** aktualizacja decyzji z 2026-11-28 dla gatunków spoza Top 100:
   - Wykorzystujemy **69 gatunków rezerwowych spoza Top 100** z rewizji HF `e14a78d9` (zero pokrycia z 67 klasami, Top 100 i `ood-v1`; zero licencji ND/ARR; licencje treningowe `CC0`, `CC BY`, `CC BY-SA`, `CC BY-NC`, `pd-self`).
   - Przed budową manifestu usuwamy wszystkie wiersze, których `author_key`, znormalizowany `author`, `observation_id`, `photo_id`, `sha256` lub `original_sha256` pokrywa się ze splitami `val`, `test` lub `ood` (z 104 724 zdjęć zostaje **80 588** czystych zdjęć grzybowych, 0 przecieku).
   - Łączymy je z 1 622 zdjęciami nie-grzybów z `data/oe_cc0_v2` (łącznie **82 210** wierszy) z ważonym próbkowaniem (`fungal_fraction = 0.75`, wyrównywanie per gatunek grzybowy `balance_fungal_species = true`).
   - Domyślny walidator `oe check` pozostaje ściśle CC0-only; akceptacja licencji rezerwowych HF wymaga jawnej flagi `--allow-hf-reserve-licenses` / `oe.allow_hf_reserve_licenses = true`.

## Konsekwencje i uwagi przed uruchomieniem treningu

- Nowy szablon treningowy: `configs/train_effv2s_256_66cls_mixed_oe.json` (`batch_size=32`, `grad_accum=2`, `oe.batch_size=8`, `safety_loss=true`, `num_classes=66`).
- Lokalnie na laptopie w `~/hf-768/upload` znajduje się obecnie 20 678 z 80 588 przefiltrowanych zdjęć grzybowych (21 gatunków); pozostałe 59 910 zdjęć (49 gatunków) wymaga pobrania (read-only) z rewizji HF `e14a78d9` przed startem pełnego treningu (albo tymczasowo `--only-existing`).
- Podział `test` pozostaje ZAMKNIĘTY (wykorzystano wyłącznie metadane autorów/haszy do wykluczenia przecieku ze zbioru treningowego OE).

