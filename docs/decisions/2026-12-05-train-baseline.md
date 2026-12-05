# Decyzje: baseline treningowy (GM-4)

> Data: 2026-12-05 (Europe/Warsaw). Status: **propozycja do akceptacji Wojciecha** (implementacja w `train.py`, `train_data.py`, `train_metrics.py`, `evaluate.py`, konfiguracja `configs/train_baseline.json`).
> Powiązane: `docs/decisions/2026-11-28-split-and-training-decisions.md` §3–4, `docs/prompty.md` P3–P5, `DATA_CONTRACT.md` §6.

## 1. Dane i loader

- Wejście: shardy z `pack_shards` (`data/shards/{train,val,test}/`, `shards.json`) i `data/splits/labels.json`. Start sprawdza: kolejność klas w `labels.json` = lista w `shards.json` (alfabetyczna, zamrożona), sha256 `labels.json`, **K = 67** (`data.num_classes`), rewizję HF z `configs/data.json` oraz rozmiary plików shardów.
- **Własny loader na stdlib `tarfile`** (tryb strumieniowy `r|`), bez zależności `webdataset`: `ShardStream` (`IterableDataset`). Co epokę lista shardów jest tasowana `random.Random(f"{seed}:{epoch}:{runda}")` i dzielona między workery (`shards[w::n]`); każdy worker ma **bufor tasowania** (domyślnie 1000 próbek, surowe bajty JPEG, dekodowanie dopiero przy wydaniu). Shardy są już potasowane przy pakowaniu, więc bufor tylko zmienia kolejność między epokami.
- Workery: 14 (shardów train jest 14; więcej workerów nie ma pracy). Workery nie są trwałe (nowy iterator co epokę).

## 2. Preprocessing i augmentacje

- Geometria i normalizacja = **łańcuch P1 z prototypu** (`docs/prompty.md` P3): box do szerokości 448, box do 224×224 (rozciągnięcie, bez przycinania), uint8 z zaokrągleniem połówek w górę, `/127.5 − 1` (`model.normalization = "p1_baseline"`; wagi `tf_efficientnetv2_s.in21k_ft_in1k` mają właśnie mean = std = 0,5).
- Filtr box to **wektorowa kopia** `preprocess._resize_axis` (te same wagi pokrycia), a nie filtr BOX z Pillow (ten różnił się od referencji P1 o kilka–kilkanaście poziomów szarości). Test: ewaluacyjny wariant szybki = referencja `preprocess.preprocess` z dokładnością do remisów zaokrąglenia (≤ 1 poziom, < 0,1% pikseli). W treningu filtr liczy w float32 (szybciej; różnica ≤ 1 poziom w ok. 0,07% pikseli). `evaluate --exact-p1` używa wprost implementacji referencyjnej.
- Augmentacje (tylko przed łańcuchem P1 albo z nim zgodne): losowy wycinek zdjęcia źródłowego (skala pola 0,35–1, proporcje 3/4–4/3), odbicie poziome (p = 0,5), lekka jasność/kontrast (±20%) i nasycenie (±15%), rzadkie rozmycie Gaussa (p = 0,1). **Bez** obrotu i bez rekompresji JPEG w tej wersji (do rozważenia).

## 3. Model i optymalizacja

- Backbone: **`tf_efficientnetv2_s.in21k_ft_in1k`** (timm, licencja wag Apache-2.0 sprawdzona na karcie HF 2026-12-05). Alternatywa przez konfigurację: `--set model.name="convnext_tiny.fb_in22k_ft_in1k"` (Apache-2.0; dla ConvNeXt warto rozważyć `model.normalization = "backbone"`). Inne sprawdzone tagi Apache-2.0: `tf_efficientnetv2_s.in1k`, `efficientnetv2_rw_s.ra2_in1k`, `convnext_tiny.in12k_ft_in1k`, `convnext_tiny.fb_in1k`.
- Głowica: 67 wyjść, `drop_rate` 0,2, `drop_path_rate` 0,1.
- Etapy (P3): **(a)** 1 epoka z zamrożonym backbone (trenuje się tylko głowica, statystyki BN backbone'u stałe), **(b)** pełny fine-tuning.
- AdamW (fused na CUDA), `lr` 3e-4 dla backbone'u, ×5 dla głowicy, `weight_decay` 0,05 (bez wag biasów i normalizacji), clip gradientu 1,0. Harmonogram: cosine po krokach do 1% LR; głowica ma warmup 1 epoki od startu, backbone własny warmup 1 epoki od odmrożenia.
- **Label smoothing 0,1** (zanotowane, bo wpływa na kalibrację — T dopasowujemy osobno w `evaluate`).
- **EMA wag** (`timm.utils.ModelEmaV3`, decay 0,9998 z warmupem). Co epokę walidowane są wagi surowe i EMA; lepszy wariant trafia do `best.pt` (pole `variant`).
- AMP **bf16** (RTX 5070 sm_120 wspiera bf16; GradScaler tylko przy fp16), `channels_last`, TF32.
- Batch 64, bez akumulacji gradientu (pomiar VRAM niżej).

## 4. Niezbalansowanie klas (40–2584 zdjęć train na klasę)

**Wybór: wagi w funkcji straty `w_c ∝ n_c^(-1/2)`** (odwrotność pierwiastka liczności), znormalizowane tak, by średnia waga po zbiorze train wynosiła 1. Stosunek wag najrzadszej i najczęstszej klasy ≈ √(2584/40) ≈ 8.

Dlaczego nie próbkowanie: loader jest strumieniowy (shardy + bufor), więc ważone próbkowanie wymagałoby dostępu swobodnego albo nadpróbkowania w buforze. Wagi w stracie dają ten sam efekt w oczekiwaniu, nie powtarzają zdjęć rzadkich klas (mniej przeuczenia) i nie zmieniają długości epoki. Wybór checkpointu idzie po **macro F1 na val** (remis: top-1), więc rzadkie klasy liczą się tak samo jak częste. Alternatywa (`imbalance.strategy = "none"`) jest w konfiguracji.

## 5. Checkpointy i wznawianie

- `runs/<run_id>/checkpoints/last.pt` — pełny stan (model, EMA, optymalizator, scaler, RNG, epoka, krok, historia, najlepszy wynik), zapisywany **atomowo** co 300 kroków optymalizatora i po każdej epoce. Ponowne uruchomienie z tym samym `--run-id` **wznawia** trening (konfiguracja z `runs/<run_id>/config.json` jest wiążąca; inna konfiguracja = błąd). Przerwana epoka jest dokańczana pozostałą liczbą kroków na świeżo potasowanym strumieniu (harmonogram LR liczony po krokach, więc jest dokładny).
- `best.pt` — wagi wybrane na val (macro F1, remis top-1) + konfiguracja + metadane (etykiety, preprocessing w formacie manifestu, wagi klas, odcisk soli z indeksu shardów).
- `status.json` (stan bieżący, ETA), `train_log.jsonl` (co 50 kroków: strata, LR, obrazy/s, VRAM), `history.json` (walidacja co epokę). Trackio lokalnie, jeśli pakiet `trackio` jest zainstalowany (`logging.trackio`); brak pakietu nie przerywa treningu.

## 6. Ewaluacja (`python -m grzybobranie_ml.evaluate`)

- Domyślnie tylko **val**; **test wyłącznie na wyraźne żądanie** (`--splits val,test`), zgodnie z P3 („test nietknięty”) i decyzją z 28.11 („test tylko do końcowego raportu”). Koniec treningu uruchamia automatycznie ewaluację val.
- Metryki: top-1, top-5, macro F1, macro recall, recall/precision/F1 per klasa, pełna macierz pomyłek 67×67 i 20 najczęstszych pomyłek.
- **Kalibracja**: T dopasowane na val (minimum NLL, wyszukiwanie po log T w [−3, 3]); ECE i MCE (15 równych binów) przed i po; przy teście przedział bootstrap 95% dla ECE. `calibration.json` ma kształt obiektu `calibration` schematu v1 (`measuredOn: "float"`; wartość dla `.tflite` dopiero po P6).
- **Energia** `E = −T·logsumexp(z/T)` przy T = 1 i dopasowanym T: rozkłady (średnia, odchylenie, percentyle) osobno dla poprawnych i błędnych predykcji oraz `p_top1` — materiał do bramki OOD w P5 (progu jeszcze nie ma; ood-v1 nie jest spakowany).
- **high_stakes**: lista z kolumny `high_stakes` w `configs/pokrycie-67.csv` (27 klas). Recall per klasa z liczbą zdjęć i obserwacji, macro i minimum; pomyłki A→B i B→A dla par z `configs/karty_sobowtory.json` (`proponowane_DANGEROUS_PAIRS` i `dodatkowe_pary_do_rozważenia`), wskazanie kierunku trujący → jadalny (statusy z kart, plik ma status „propozycja, niezatwierdzone”) oraz odsetek zdjęć gatunków trujących/śmiertelnych sklasyfikowanych jako dowolny gatunek jadalny. Wariant „tylko próbki przyjęte przez bramkę OOD” — TBD (P5). **Próg bramki: TBD (bramka zamknięta)**; raport podaje dla orientacji planowane cele z AGENTS.md (recall ≥ 0,85, pomyłka pary ≤ 0,05).
- Wyniki w `runs/<run_id>/eval/` (gitignore): `metrics.json`, `report.md`, `calibration.json`, `high_stakes_report.{json,md}`, `logits_<split>.npz` (logity, etykiety, klucze, `observation_id`; bez zdjęć).

## 7. Pomiar na laptopie (smoke) i plan pełnego przebiegu

Sprzęt: RTX 5070 Laptop (8 GB, sm_120), WSL2 Ubuntu, 16 wątków CPU, 26 GB RAM w WSL. `torch 2.15.0+cu132` (CUDA 13.2, `get_arch_list` zawiera `sm_120`), `timm 1.0.31`, Python 3.14. Smoke: `--max-steps 400 --set train.freeze_backbone_epochs=0` (pełny backprop), batch 64, bf16, 14 workerów (05.12.2026, 21:28–21:32 Europe/Warsaw, log `/tmp/pg_smokeC2.log`, run `runs/smoke2-effv2s-bs64-w14`):

| pomiar | wartość |
|---|---|
| przepustowość treningu (kroki 100–400) | 238–308 obrazów/s (≈ 4,0–4,8 kroku/s) |
| VRAM (PyTorch) | max alokowane 5,02 GB, zarezerwowane 5,35 GB (nvidia-smi ≈ 7,0 GB z pulpitem) |
| wykorzystanie GPU | ≈ 75%; wąskim gardłem jest CPU (dekodowanie JPEG + filtr P1 w workerach) |
| walidacja (13 082 zdjęć, float64) | 99 s (132 obrazy/s) |
| strata / val po 400 krokach | 6,60 → 2,43; top-1 0,625, macro F1 0,571 (kontrola poprawności, nie wynik) |

Pierwszy smoke z 8 workerami i wolniejszą wersją filtra dawał ≈ 140–150 obrazów/s; obecna wersja filtra jest ≈ 2× szybsza.

**Plan pełnego przebiegu:** 30 epok (1 z zamrożonym backbone + 29 pełnego fine-tuningu), batch 64, bez akumulacji. **Szacunek** (z pomiaru wyżej, do weryfikacji w logu): epoka ≈ 60 602 / ≈ 250 obr./s ≈ 4 min + walidacja dwóch wariantów (surowe + EMA) zmierzona w pełnym przebiegu: 233 s → ≈ 8 min na epokę, **≈ 4 h** całość, wyraźnie poniżej limitu 12 h. Pole `eta_run_h` w logu liczy tylko kroki treningu (bez walidacji).

Pełny przebieg `runs/baseline-effv2s-224-01` (start 05.12.2026 21:35 Europe/Warsaw): po epoce 0 (sama głowica) val top-1 0,652 / macro F1 0,610 (wagi surowe), epoka 1 (pełny fine-tuning) ≈ 245 obr./s, VRAM 5,02 GB. Większy batch nie przyspieszy treningu (ogranicza CPU).

## 8. Otwarte punkty (do decyzji Wojciecha)

1. **Test:** `evaluate` domyślnie liczy tylko val; test wyłącznie przez `--splits val,test`. P3 mówi „test nietknięty do P7”, a zlecenie GM-4 prosi o metryki test — kiedy otwieramy test?
2. **Rozmiar 256 px:** P3 wymaga obu rozmiarów (224 i 256) do akceptacji. Baseline jest 224; 256 to `--set data.image_size=256` (VRAM do sprawdzenia).
3. **Trackio:** pakiet nie jest zainstalowany w `.venv` laptopa; logi idą do `train_log.jsonl` / `history.json`. Instalować?
4. **Niezbalansowanie:** wagi `n^-1/2` w stracie zamiast próbkowania (uzasadnienie w §4).
5. **Augmentacje:** bez obrotu i rekompresji JPEG (P3 wymienia je jako realne warunki) — dodać w następnym przebiegu?
6. **Próg high_stakes:** nadal TBD (bramka zamknięta); `karty_sobowtory.json` ma status propozycji — raport używa go tylko informacyjnie.
7. **`cortinarius_orellanus`** (jedna składowa ≈ 53,5% obserwacji) — sprawdzić recall po baseline (decyzja z 28.11).
