# Kontrakt danych: agent danych ↔ pipeline ML

> **Status:** szkic 1.0.2-draft z 2026-11-28, po przypięciu rewizji HF i decyzji o głowicy K=67 (wersja pakietu `grzybobranie-ml` pozostaje v0.1.0).
> **Strony:** agent danych (właściciel prywatnego datasetu HF `lonwi/grzybobranie-zdjecia`) i pipeline ML z tego repozytorium.
> **Przepis zdjęć:** `jpeg_q85_max768_v1` (`encode()` w `hf-768/scripts/common.py` po stronie danych).
> **Przypięta rewizja:** `lonwi/grzybobranie-zdjecia` @ `e14a78d9aa6b244bd193daaa7a29ac5ebefbdf61` (dodaje 113 zdjęć; rodzic `c68f0161…`, wcześniej `bf2b19c4…`). Podział zamrożony z `bf2b19c4…` (zob. §5).
> **Uwaga prawna:** sekcja 8 opisuje decyzje projektowe i nie jest poradą prawną. Przed zmianą modelu użycia (np. komercjalizacja) trzeba ją przeglądnąć z prawnikiem.

Reguły ogólne projektu (progi OOD, zakazane źródła, backbone'y) są w `README.md`, `AGENTS.md` i `docs/soul.md`. Ten plik opisuje wyłącznie **granicę danych**: co dostarcza agent danych i co z tym robi ML.

## 1. Podział odpowiedzialności

| Etap | Właściciel | Wynik |
|---|---|---|
| Pozyskanie, filtr źródeł, `jpeg_q85_max768_v1`, manifest | agent danych | prywatny dataset HF + `manifest_768.parquet` |
| `prepare_data` (normalizacja licencji, rozłączność z ood-v1, deduplikacja dokładna, podział, raporty) | ML | `data/splits/*` + raporty |
| `pack_shards` (WebDataset) | ML | `data/shards/{train,val,test}/` na ext4 |
| Trening, kalibracja OOD, eksport | ML | `artifacts/*` |

Agent danych **nie** buduje shardów. ML **nie** zmienia bajtów zdjęć i **nie** wylicza ścieżek z wzorca — zawsze korzysta z kolumny `path` manifestu.

## 2. Zdjęcia (`jpeg_q85_max768_v1`)

- Każde zdjęcie to **pojedynczy plik JPEG**, przepis `jpeg_q85_max768_v1`.
- **Bez powiększania.** `LANCZOS thumbnail` jest stosowany tylko gdy `max(w, h) > 768`, więc po przetworzeniu zawsze `max(width, height) ≤ 768`.
- Kodowanie: PIL, jakość **q85**, `optimize`, podpróbkowanie **4:2:0**, JPEG **baseline** (nie progresywny). Kanał alfa jest spłaszczany na białe tło. 16 bitów jest skalowane do 8 bitów.
- **Orientacja jest wypalona w pikselach, EXIF usunięty** (`has_exif` to błąd walidatora po stronie danych). Profil ICC jest konwertowany do sRGB i **nie jest osadzany** — ML zakłada sRGB. **Znane ryzyko:** gdy konwersja ICC się nie powiedzie, piksele zostają bez konwersji i **nie ma flagi** w manifeście.
- Skoro orientacja jest już wypalona, `exif_transpose` w preprocessingu P1 na tych plikach jest nieszkodliwym no-opem.
- **Bez ponownej kompresji w dół strumienia.** ML nigdy nie zapisuje zdjęć ponownie jako JPEG. Augmentacje i preprocessing działają na zdekodowanych pikselach. Do shardów trafiają **te same bajty** pliku z datasetu.
- **ood-v1 jest przetwarzany tym samym przepisem** i leży w tym samym datasecie; wiersze ood-v1 mają `set == "ood-v1"` (ML wylicza `is_ood`).
- `sha256` to skrót **pliku 768** (dokładnie tych bajtów), `original_sha256` to skrót pliku źródłowego sprzed resize. `original_width` / `original_height` to wymiary **po zastosowaniu orientacji EXIF**, przed zmniejszeniem.

## 3. Manifest

Kanoniczny plik to **`manifest_768.parquet`** (w przypiętej rewizji: **25 kolumn**, **bez kolumny `usage`**). CSV jest kopią (te same kolumny i typy). `prepare_data` czyta w pierwszej kolejności Parquet. **Jeden manifest obejmuje wszystkie zbiory**, rozróżniane kolumną `set`.

Ścieżki w HF **nie są jednolite**. Zawsze należy używać kolumny `path` i **nigdy** nie wyliczać ścieżek z wzorca katalogów.

| Kolumna | Typ | Wymagana | Opis |
|---|---|---|---|
| `path` | string | tak | ścieżka względem korzenia datasetu HF, separator `/`; jedyne źródło lokalizacji pliku |
| `sha256` | string (64 hex, małe litery) | tak | skrót pliku 768 |
| `original_sha256` | string (64 hex, małe litery) | tak | skrót pliku źródłowego. **Nie jest unikalny**: w starych setach jest 249 powtórzonych wartości (500 wierszy), a `sha256` ma 254 powtórzone wartości (510 wierszy) — to luki deduplikacji, opisane w pliku `data/dedup/duplicates_20261128.csv` (§4, §5 krok 4) |
| `species_slug` | string | tak* | slug gatunku (wcześniej w kontrakcie jako `species`); porównywany z kolumną `class` w `configs/pokrycie-67.csv` |
| `observation_id` | string | nie | identyfikator obserwacji, z prefiksem źródła; **może być pusty** (zob. niżej) |
| `author_key` | string | tak | stabilny identyfikator autora, z prefiksem źródła (np. `wikimedia_commons:per marstad`). We wcześniejszych wersjach kontraktu i w nocie decyzyjnej nazywany `author_id`; w przypiętej rewizji kolumna nazywa się **`author_key`** i to ją czyta `prepare_data` |
| `license` | string | tak | **surowa** etykieta z źródła (obecnie 28 wartości, np. `CC BY-NC`, `CC BY-NC 4.0`, `CC BY-SA 3.0 DE`, `CC0 1.0`, `Public domain`, `pd-self`) |
| `license_url` | string | prawie zawsze | URL licencji; ML używa go przy normalizacji do SPDX, gdy surowy napis nie ma wersji. W rewizji `2168f572…` pusty tylko w 4 wierszach; **pusty `license_url` = wiersz wyłącznie treningowy, nigdy w UI** (§8) |
| `source` | string | tak | dostawca, np. `inaturalist`, `wikimedia_commons`, `mushroom_observer`, `svampeatlas`, `artsobservasjoner`, `arter_dk`, `observation_org`, `ala` |
| `width`, `height` | int | tak | wymiary po `jpeg_q85_max768_v1`, px |
| `original_width`, `original_height` | int | tak | wymiary po orientacji EXIF, przed zmniejszeniem |
| `set` | string | tak | podzbiór; znana wartość `ood-v1`. ML wylicza `is_ood = (set == "ood-v1")` |
| `attribution`, `source_url` | string | nie | pomocnicze, do raportów i atrybucji |

Nie ma kolumny `tdm_optout` (zob. sekcja 8 i pytania otwarte). Nie ma też kolumny `usage` — podzbiór UI jest osobną listą ścieżek (sekcja 5.1).

Wymagania i wyjątki:

- \*`species_slug` jest wymagany dla wierszy treningowych. Dla `set == "ood-v1"` może być pusty lub pomocniczy i nie wchodzi do treningu.
- `pd-self` / `pd_self` występuje **tylko jako wartość licencji**, nie jako źródło. W manifeście nie ma wierszy źródłowych `pd_self` ani `local_drop`.
- **Puste `observation_id`:** w bieżących danych 648 wierszy (624 `artsobservasjoner`, 18 `arter_dk`, 5 `observation_org`, 1 `ala`). ML **nie** wpisuje w to miejsce sztucznego identyfikatora. Do **grupowania** (tylko) wylicza zapasowy token `anon:<source>:<original_sha256[:16]>`. To **nie** jest prawdziwe `observation_id` i nie trafia do `<key>.json` w shardach jako identyfikator obserwacji.
- `max(width, height) ≤ 768` oraz cechy JPEG przepisu (q85, baseline, 4:2:0) są weryfikowane w `prepare_data` (krok 1).

## 4. Przypięta rewizja HF

**Przypięta rewizja (15.12.2026, repin):** `lonwi/grzybobranie-zdjecia` @ `e14a78d9aa6b244bd193daaa7a29ac5ebefbdf61` (poprzednio `bf2b19c4…` od 13.12.2026).

**Repin 15.12.2026 (`bf2b19c4…` → `e14a78d9…`):** manifest ma 290 902 wierszy; pierwsze 290 789 wierszy jest identycznych z `bf2b19c4…`. Dopisano 113 wierszy: 27 `tricholoma_pardinum` (set `species-pardinum-20261213`, przez `c68f0161…`) oraz 86 zdjęć z 15.12: set `species-deadly-20261215` (27: amanita_verna 16, lepiota_brunneoincarnata 11) i set `species-deadly-sameobs-20261215` (59: lepiota 48, amanita_verna 11). sha256: `manifest_768.parquet` `5e1847cd…f9cb`, `manifest_768.csv` `e03cedb1…1953`. **Podział jest zamrożony** z `bf2b19c4…` (§5, tryb frozen).

**Poprzednia przypięta rewizja (13.12.2026, repin):** `lonwi/grzybobranie-zdjecia` @ `bf2b19c4f44ac62cd8ccfd0172665c217a6ac420` (poprzednio `2168f572…` od 28.11.2026 19:00, wcześniej `faf75dca…`).

**Repin 13.12.2026 (`2168f572…` → `bf2b19c4…`), commit wyłącznie metadanych:** 1997 zmienionych wierszy z 290 789; zdjęcia oraz kolumny `sha256` i `original_sha256` bez zmian. (a) Trzy poprawki licencji (wcześniej pusty `license_url` i `CC BY-NC`): `images/amanita_citrina/746650342.jpg` i `images/suillus_bovinus/746649347.jpg` → `CC BY` (4.0), `images/tylopilus_felleus/235526156.jpg` → `CC0`; `images/morchella_esculenta/32360241.jpg` nadal bez `license_url` (wyłącznie trening). (b) 1994 wiersze `geastrum_triplex`: kolumna `species` = `Geastrum michelianum` (wcześniej `Geastrum triplex`); `species_slug` i ścieżki bez zmian. Plik duplikatów i lista wyłączeń UI bez zmian (te same sha256). Weryfikacja: `manifest_768.parquet` sha256 `f4ad0b3c…0242`, `manifest_768.csv` sha256 `8f5eb136…b4d3`; podział train/val/test identyczny co do obrazu (odcisk soli `88dcce3d0285`), K = 67 bez zmian; shardy przepakowane (zmieniły się tylko 3 shardy z metadanymi licencji).

Poprzednia rewizja `faf75dca9cb5f012023003159f9351da9258f1ec` jest wycofana. Nowy commit jest **wyłącznie metadanymi**: zdjęcia, schemat manifestu (25 kolumn) i kolejność wierszy są bez zmian; zmieniła się tylko kolumna `license_url` oraz doszedł plik pomocniczy z duplikatami (poniżej).

W tej rewizji:

- **290 789** zdjęć, zweryfikowanych względem `SHA256SUMS` w rewizji `faf75dca…` (0 braków, 0 nadmiarowych, 0 niezgodnych skrótów; obrazy w `2168f572…` są niezmienione),
- **180** slugów treningowych oraz **91** slugów występujących wyłącznie w ood-v1 (**271** unikalnych `species_slug` łącznie),
- kanoniczny manifest: `manifest_768.parquet`, **25 kolumn**, **bez kolumny `usage`**,
- **`license_url` uzupełnione w 2596 wierszach** (wcześniej 2600 pustych); **4 wiersze nadal mają pusty `license_url`** (zob. §8),
- **plik pomocniczy duplikatów** `data/dedup/duplicates_20261128.csv` (kolumny `path, sha256, dup_group, keep, reason`; **254 grupy, 510 wierszy**, `keep=false` w **257**; powody: `diff_obs`, `same_obs`, `label_conflict`). Oba wiersze `boletus` z `label_conflict` mają `keep=false`. Grupa ma co najwyżej jeden wiersz `keep=true`; grupa `label_conflict` nie ma żadnego.

Konfiguracja ML (`hf_dataset_revision` w `configs/data.json`) przechowuje **ten pełny 40-znakowy SHA**. Nazwy gałęzi i `main` są **niedozwolone**. `prepare_data`:

1. pobiera dokładnie tę rewizję na ext4 (nigdy `/mnt/c`),
2. zapisuje w raportach rewizję i SHA-256 manifestu,
3. odmawia pracy, gdy lokalna kopia nie zgadza się z przypiętą rewizją.

Nowa wersja danych = nowy commit na HF + nowy wpis w konfiguracji ML (zmiana widoczna w review).

## 5. `prepare_data` (ML)

Kolejność kroków (każdy zapisuje licznik do raportu):

1. **Walidacja manifestu:** wymagane kolumny, typy, unikalność `path`, `width`/`height` w granicach, `recipe == jpeg_q85_max768_v1`, format `sha256`/`original_sha256` (64 hex). Ścieżki wyłącznie z kolumny `path`. **`prepare_data` czyta tylko manifest i nie pobiera zdjęć**, więc weryfikacja `sha256` plików oraz próbkowa kontrola cech JPEG (q ≈ 85, baseline, 4:2:0) przechodzi do kroku, który pobiera obrazy (`pack_shards`); raport `prepare_data` zapisuje to jako `file_verification: skipped`. Powtórzenia `original_sha256`/`sha256` nie przerywają walidacji — usuwa je krok 4 i raportuje.
2. **Polityka licencji:** surowe etykiety są normalizowane do SPDX (lub stałych projektowych `LicenseRef-*`) według wersjonowanej tabeli [`configs/license_map_v1.json`](configs/license_map_v1.json) (28 etykiet przypiętej rewizji). **Etykieta spoza tabeli albo konflikt etykiety z `license_url` (rodzina, wersja, jurysdykcja) = `FAILED`.** Przy ustalaniu **wersji** pierwszeństwo ma `license_url` (tylko adresy creativecommons.org; strony plików Commons przy `pd-self` są ignorowane). `CC0` bez wersji = `CC0-1.0`. Licencje portowane spoza listy SPDX dostają `LicenseRef-CC-…-<JUR>`. Założenie „iNaturalist bez wersji = CC 4.0” (odpowiedź agenta danych, 28.11) jest w kodzie **opcjonalne** (`assume_inaturalist_cc40` w `configs/data.json`) i dla rewizji `2168f572…` **wyłączone**: odświeżenie metadanych na HF uzupełniło `license_url`, więc założenie nie jest już potrzebne. Rodzina CC bez wersji i bez URL dostaje `LicenseRef-<rodzina>-unversioned` i flagę `license_version_unknown`. Dozwolone po normalizacji: `CC0`, `CC-BY`, `CC-BY-NC`, `CC-BY-SA` (wszystkie wersje) oraz `public-domain` i `pd-self`. Odrzucane: DF20/DF24, obrazy generowane, rysunki/ryciny, `ND`, brak licencji. Brak wersji w surowym napisie **nie** odrzuca wiersza, jeśli typ jest dozwolony — trafia do raportu jako `license_version_unknown`. Wiersz z **pustym `license_url`** jest oznaczany `license_url_missing` i nigdy nie dostaje flagi `ui_allowed`. Nie ma kolumny `tdm_optout`; brak zastrzeżenia traktuje się jako **nieznany** (nie jako „brak opt-out”). Odrzucone wiersze trafiają do raportu z powodem.
3. **Rozłączność z ood-v1:** wiersze treningowe, których `original_sha256` (a dodatkowo niepuste `observation_id`) występuje w `set == "ood-v1"`, są usuwane. Raport pokazuje liczbę usuniętych i **zero** wspólnych kluczy po filtrze.
4. **Deduplikacja dokładna.** Źródłem **rozstrzygającym** jest plik agenta danych `data/dedup/duplicates_20261128.csv` z przypiętej rewizji (`configs/data.json` → `dedup_sidecar`): wiersze z `keep=false` są usuwane, w każdej grupie zostaje co najwyżej jeden `keep=true`. `prepare_data` waliduje plik względem manifestu (ścieżki istnieją, `sha256` się zgadza, ≤ 1 `keep=true` w grupie, grupa `label_conflict` bez `keep=true`, grupa bez `label_conflict` ma gatunek jeden i ma `keep=true`, grupa nie łączy ood-v1 z treningiem); naruszenie = `FAILED`. **Zanim wiersze `keep=false` zostaną odrzucone**, składowe podziału są łączone przez grupę `dup_group` (obserwacje i autorzy, którzy współdzielą zdjęcie-duplikat, trafiają do **jednej** grupy podziału; brak wycieku między obserwacjami). Dodatkowo `prepare_data` **porównuje** plik z własną deduplikacją (`sha256` ∪ `original_sha256`, zostaje najmniejszy `path`) i raportuje różnice (`dedup.*.cross_check_own_dedup`: grupy tylko u nas / tylko w pliku, wiersze, które odrzucilibyśmy my, a plik zachowuje, i odwrotnie). Różnice **nie przerywają** pracy (plik jest rozstrzygający), ale własne klastry też łączą składowe, więc duplikat pominięty przez plik nie może trafić do dwóch splitów. Klastry z **konfliktem etykiety** są usuwane w całości. Jedyny znany przypadek: `boletus_pinophilus/567847444` (`inat:314398340`) vs `boletus_reticulatus/567846205` (`inat:314398341`) — odrzucenie obu jest poprawne. Bez pliku (np. testy) działa wyłącznie własna deduplikacja. Near-duplicates: **brak pHash i innych danych podobieństwa** po stronie datasetu; ML ich nie szuka i może tylko odnotować w raporcie, że kontrola near-dup jest niedostępna.
5. **Ograniczenie do klas docelowych (K=67).** Jedynym źródłem listy jest kolumna `class` w [`configs/pokrycie-67.csv`](configs/pokrycie-67.csv) (67 unikalnych slugów; ten sam plik, którego używa raport P0; uwaga: `scripts/validate_pokrycie-67.py` nie istnieje w tym repozytorium). Porównanie idzie po `species_slug`. **Nigdy nie filtruje się po kolumnie `set`.** Gatunki spoza tej listy to **rezerwa**: nie są klasami głowicy i na razie **nie są materiałem OOD**. Wykluczone wiersze rezerwy trafiają do raportu (sekcja `reserve` w `split_report.json`) i nie idą do podziału ani do kalibracji OOD.
6. **Podział train/val/test** zgodnie z decyzją R-01 (`docs/decisions/2026-11-28-split-and-training-decisions.md`). Puste `observation_id` grupuje się przez token zapasowy z sekcji 3, nie przez pusty string.
7. **Raporty** w `data/splits/`: `split_report.json` i `split_report.md` (liczności, zdjęcia, unikalne obserwacje i autorzy na gatunek i split, kontrola wycieku, progi 55/40 łącznie po filtrach i osobno w `train`, lista odrzuceń, `license_version_unknown`), `split_manifest.parquet` (wiersze train/val/test z kolumną `split`, flagą `ui_allowed`, znormalizowaną licencją i `group_key`, oraz wiersze ood-v1 ze `split = "ood"`), `labels.json` (kolejność klas: **alfabetycznie po `species_slug`, zamrożona** — to kontrakt z aplikacją RN). Raporty nigdy nie zawierają soli, tylko jej odcisk (`sha256(sól)[:12]`).

**Tryb zamrożonego podziału (od 15.12.2026, decyzja Wojciecha):** `assign_splits` liczy cały podział od nowa, a dopisanie 113 wierszy przeniosło 20 529 z 91 449 istniejących wierszy splitu do innego splitu. Dlatego przy `frozen_split` w `configs/data.json` podział bazowy jest brany z wyciągu poprzedniego manifestu splitu zapisanego w repozytorium: `configs/frozen_split_bf2b19c4.parquet` (91 449 wierszy, kolumny `path`, `original_sha256`, `split`; sha256 `5aa2297b…c3c1`, sprawdzany przez SHA-256). Wyciąg nie zawiera soli; powstał z `data/splits_bf2b19c4/split_manifest.parquet` (sha256 `21a0b9f6…8a74`, lokalnie, poza gitem), więc świeży klon odtwarza podział bez tego pliku. Kolumna `original_sha256` służy też do `evaluate --val-subset-manifest configs/frozen_split_bf2b19c4.parquet`. Każdy wiersz obecny w bazie zachowuje swój split (train/val/test/ood). Wiersz spoza bazy dostaje split według reguły swojego `set`: `train` (zawsze train; odmowa, gdy wiersz dzieli klaster deduplikacji z istniejącym wierszem val lub test), `observation` (split obserwacji w bazie), `author` (split grupy podziału autora w bazie). Reguły: `species-deadly-20261215` → `author` (decyzja Wojciecha 15.12.2026 13:26; pierwotne „wszystko do train” łamało zasadę, że autor nie może być w dwóch splitach: 18 z 27 wierszy należy do autorów z val lub test), `species-deadly-sameobs-20261215` → `observation` (zgodne z mapą 46/10/3). Nowy wiersz bez reguły, nieznana obserwacja lub autor, niejednoznaczność, brakujący wiersz bazy albo naruszenie niezmienników (grupa, autor, obserwacja, sha256, original_sha256 w więcej niż jednym splicie) kończy się `FAILED`. Wiersze spoza głowicy (rezerwa, np. tricholoma_pardinum) nie trafiają do manifestu splitu, tak jak dotychczas. Raport zapisuje sekcję `frozen_split`.

Uruchomienie: `python -m grzybobranie_ml.prepare_data` (opcjonalnie `--fetch`, aby pobrać manifest i listę UI z przypiętej rewizji do `data/hf_raw/<rev>/`). Kod wyjścia 0 = `OK`, 2 = `FAILED` (raport zapisany, bez `split_manifest.parquet`).

`prepare_data` kończy się kodem niezerowym i raportem `FAILED`, gdy którakolwiek kontrola jakości danych nie przechodzi. Nie ma cichych obejść.


## 5.1 Głowica K=67, rezerwa i podzbiór UI

**Decyzja Wojciecha (28.11.2026, 14:15 Europe/Warsaw): K=67 zostaje.** Lista klas to kolumna `class` w `configs/pokrycie-67.csv` (67 wierszy, 67 unikalnych slugów). Spośród 180 slugów treningowych w przypiętej rewizji pozostałe są rezerwą (nie klasami i na razie nie materiałem OOD). 91 slugów obecnych tylko w ood-v1 również nie wchodzi do głowicy.

**Podzbiór UI** (to nie jest filtr treningowy — te zdjęcia mogą zostać w train/val/test, o ile należą do 67 klas):

- wykluczone są wiersze z `data/species-65-20261117/train_only_over_3.csv` **z tej samej przypiętej rewizji HF** (**95 wierszy**, złączenie po `path`, wszystkie 95 pasują do manifestu; `usage=train_only`, powód `over_3_per_observation`). W manifeście nie ma kolumny `usage`, więc źródłem tej listy jest wyłącznie ten CSV.
- dodatkowo, z mocy licencji, UI pokazuje tylko **CC0 / CC BY**; NC, SA, public-domain i pd-self są wyłącznie treningowe (sekcja 8),
- wiersze z **pustym `license_url`** nigdy nie trafiają do UI (w rewizji `bf2b19c4…` to 1 wiersz, `morchella_esculenta/32360241`, zapisany jako `CC BY-NC`, więc i tak poza UI z mocy licencji; w `2168f572…` były 4 wiersze; reguła obowiązuje ogólnie).

Plik nie jest kopiowany do gita: `prepare_data` czyta go z przypiętej rewizji HF (ścieżka w `configs/data.json` → `ui_exclusions`), a jego SHA-256 trafia do raportu.

## 6. `pack_shards` (ML, po `prepare_data`)

Uruchomienie: `python -m grzybobranie_ml.pack_shards [--seed N] [--train-shard-mib 512] [--eval-shard-mib 128] [--overwrite]`.

Wejście: `data/splits/split_manifest.parquet` (wiersze `train`/`val`/`test`; wiersze `ood` są pomijane i tylko liczone w indeksie), `data/splits/labels.json` (lista klas, **alfabetycznie po `species_slug`, zamrożona**, sprawdzana przy starcie) oraz lokalna kopia datasetu w `data/hf_raw/<rewizja>/` (pliki wskazywane kolumną `path`). Gdy obok leży `split_report.json`, jego `status` musi być `OK`, a `hf_revision` musi zgadzać się z `configs/data.json`. Wyjście: shardy WebDataset w `data/shards/{train,val,test}/` na **ext4**; ścieżka wyjściowa pod `/mnt/*` jest odrzucana.

- **Bajty zdjęć bez zmian:** wpis `.jpg` to dokładnie plik z datasetu, bez rekompresji. **Przed zapisem** liczony jest `sha256` bajtów i porównywany z manifestem; brakujący plik albo niezgodny skrót = `FAILED` (kod 2) i **nic nie jest publikowane** (praca idzie do katalogu tymczasowego `.staging`, przenoszonego na miejsce dopiero po sukcesie).
- **Klucz próbki:** `__key__ = original_sha256` (64 znaki hex, bez kropek); powtórzony klucz = `FAILED`.
- **Pliki próbki:**
  - `<key>.cls` indeks klasy jako ASCII (np. `17`, bez nowej linii), zgodny z pozycją w `labels.json`; niezgodność `class_index` z manifestu = `FAILED`,
  - `<key>.jpg` bajty JPEG,
  - `<key>.json` UTF-8 (klucze posortowane, zwarty zapis): `species_slug`, `class_index`, `set`, `observation_id` (oryginalna wartość, także pusta), `license` (`{"raw": ..., "spdx": ...}`), `sha256`, `original_sha256`. **Celowo bez `author_key`** (dane osobowe autorów nie trafiają do shardów) i **bez tokenu zapasowego grupowania**.
- **Osobne zbiory:** `train-%06d.tar`, `val-%06d.tar`, `test-%06d.tar`. Shard train ≈ **0,5 GB** (zamykany po przekroczeniu 512 MiB), shardy val i test mniejsze (cel ≈ 128 MiB).
- **Deterministyczna kolejność i bajty:** w każdym splicie klucze są sortowane po `original_sha256`, a następnie tasowane przez `random.Random(f"{seed}:{split}")`. **Seed jest jawną stałą** (domyślnie `20261128`, parametr `--seed`) zapisaną w `shards.json`; **nie jest** wyprowadzany z tajnej soli podziału (bajty shardów nie zależą od sekretu i każdy odtworzy je z tych samych danych). Tasowanie przy czytaniu (bufor w loaderze) jest nadal zalecane. Nagłówki tara są stałe (USTAR, `mtime=0`, `uid=gid=0`, `mode=0644`, puste `uname`/`gname`, stała kolejność `.cls`, `.jpg`, `.json`), więc **te same dane + ten sam seed = te same bajty shardów**.
- **Indeks:** `shards.json` (rewizja HF i repo, SHA256 manifestu podziału i `labels.json`, seed, odcisk soli z raportu podziału, lista etykiet; dla każdego sharda: nazwa, split, liczba próbek, rozmiar w bajtach, SHA256, liczności klas jako lista zgodna z kolejnością etykiet; sumy na split) oraz `SHA256SUMS` (shardy i `shards.json`). Indeks nie zawiera znaczników czasu (powtarzalność).

## 7. Minimalna liczba zdjęć na gatunek: progi 55 / 40

Decyzja Wojciecha z 28.11.2026:

- **≥ 55** zdjęć **w całym zbiorze po filtrach** (`prepare_data`, kroki 1–5) dla gatunków `high_stakes` / toksycznych (kolumna `high_stakes` w `configs/pokrycie-67.csv`),
- **≥ 40** dla pozostałych.
- Liczba zdjęć w samym splicie `train` jest **raportowana osobno** i nie jest kryterium blokującym.

Gatunek poniżej progu (liczonego łącznie po filtrach) trafia do `uncoveredSpecies` w `model-manifest.json`, nie do głowicy. To progi liczności, nie progi bramki energii/OOD. `prepare_data` **sama nie zmienia listy klas**. **Decyzja Wojciecha (28.11.2026, 16:56 Europe/Warsaw):** gdy po filtrach któryś gatunek nie przechodzi progu, cały przebieg kończy się `FAILED` (kod 2, raport bez `split_manifest.parquet`). Wykluczenie jest wyłącznie ręczne, przez `--exclude-species`, i jest zapisywane w raporcie (`operator_excluded`).

## 8. Licencje i prawo

**Decyzja właściciela (Wojciech Bubółka, 28.11.2026):** aplikacja jest **niekomercyjna**.

- Zdjęcia z licencją **BY-NC** są używane do trenowania na podstawie **wyjątku o eksploracji tekstów i danych (TDM)**: art. 26³ ustawy o prawie autorskim i prawach pokrewnych (wdrożenie art. 4 dyrektywy 2019/790 o prawie autorskim na jednolitym rynku cyfrowym), **o ile uprawniony nie dokonał zastrzeżenia w formacie przeznaczonym do odczytu maszynowego** (art. 26³ ust. 2). Licencja NC jest ponadto spójna z niekomercyjnym charakterem aplikacji (do potwierdzenia w przeglądzie prawnym).
- **Cztery wiersze bez `license_url`** (rewizja `2168f572…`; od `bf2b19c4…` trzy z nich mają już licencję: citrina i bovinus `CC BY`, felleus `CC0`, zostaje tylko morchella): `images/amanita_citrina/746650342.jpg`, `images/morchella_esculenta/32360241.jpg`, `images/suillus_bovinus/746649347.jpg`, `images/tylopilus_felleus/235526156.jpg` (wszystkie `set=v3-20261108`, zapisane jako `CC BY-NC`). Agent danych: w źródle widać dziś luźniejszą licencję, niż zapisano. **Postępowanie:** wiersze są **wyłącznie treningowe**, nigdy w UI, SPDX `LicenseRef-CC-BY-NC-unversioned` z flagą `license_version_unknown` (bez założenia „4.0”). Zmiana klasyfikacji wymaga decyzji Wojciecha i odświeżenia metadanych.
- **Kontrola opt-out TDM nie jest dziś wykonywana** i w manifeście nie ma kolumny `tdm_optout`. Brak zastrzeżenia traktuje się jako **nieznany**, nie jako potwierdzony brak opt-out. Dodanie sprawdzania i kolumny wymaga osobnej decyzji Wojciecha (pytanie otwarte).
- **Powierzchnia aplikacji:** UI pokazuje wyłącznie zdjęcia **CC0 / CC BY**, i dodatkowo **pomija** 95 wierszy z `data/species-65-20261117/train_only_over_3.csv` (złączenie po `path`; sekcja 5.1). Licencje **NC, SA, public-domain i pd-self są wyłącznie treningowe** — te zdjęcia nie trafiają do Atlasu ani innych widoków użytkownika.
- **Prywatność i brak redystrybucji:** dataset HF `lonwi/grzybobranie-zdjecia` pozostaje **prywatny**, shardy i kopie robocze nie opuszczają maszyny treningowej i prywatnego HF, zdjęcia nie są publikowane ani udostępniane osobom trzecim. Wytrenowany model nie zawiera zdjęć. Atrybucja (autor, licencja, źródło) pozostaje w manifeście.
- **Przechowywanie (art. 26³ ust. 3, decyzja z 28.11.2026):** kopie robocze (HF, `data/`, shardy) są trzymane **przez czas rozwoju modelu** i **usuwane wraz z zamknięciem projektu**. Służą wyłącznie treningowi, kalibracji i odtwarzalności i nie są używane do żadnych innych celów.
- **Zmiana modelu użycia** (np. komercjalizacja aplikacji, publiczny dataset, udostępnienie modelu innym) wymaga ponownego przeglądu tej sekcji i licencji zdjęć, w tym wierszy BY-NC i BY-SA.

*Stan na 2026-11-28, na podstawie tekstu art. 26³ (Dz.U. 2024 poz. 1254; t.j. Dz.U. 2025 poz. 24). To nie jest porada prawna; interpretacja wymaga weryfikacji przez prawnika, a ostateczną wykładnię art. 4 dyrektywy 2019/790 ustala TSUE.*

## 9. Zmiany kontraktu

Zmiana kolumn, formatu, parametrów zdjęć lub zasad shardowania wymaga: aktualizacji tego pliku, nowej przypiętej rewizji HF (jeśli dotyczy danych) i wpisu w `docs/decisions/`.
