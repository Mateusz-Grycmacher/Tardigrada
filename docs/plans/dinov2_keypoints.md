# Plan: DINOv2 ViT-S/14 + głowa heatmap do punktów kluczowych

Stan na 2026-12-08. Pomysł 1 z `POMYSŁY.md`.

## Cel i rola modelu

- Drugi etap top-down po YOLO, **konkurent HRNet** (nie zastępstwo R-CNN): dostaje wycinek każdego osobnika z ramki
  YOLO i zwraca 7 heatmap, tak jak HRNet. W aplikacji nowy wariant „YOLO26 + DINOv2” obok „YOLO26 + HRNet”.
- Główna nadzieja: lepsze uogólnianie na inne mikroskopy (zdjęcia z internetu), bo cechy DINOv2 są uczone bez etykiet
  na bardzo zróżnicowanych danych, a my mamy ok. 320 prawdziwych zdjęć.
- Wzorzec: ViTPose (zwykły ViT + prosta głowa dekonwolucyjna dorównuje HRNet).
- Warunek wejścia do aplikacji: lepszy od HRNet na zdjęciach z internetu i nie gorszy na dataset_270
  (AP punktów, błąd długości / szerokości / biomasy).

## Kolejność względem reszty prac

1. Najpierw obecny trening YOLO + HRNet na dataset_270 + web + `synthetic_v3` (punkt odniesienia i nowe ramki YOLO).
2. Potem DINOv2, na **tych samych danych i podziałach** (opcje `--web`, `--synthetic N`), żeby porównanie było uczciwe.

## Architektura

- **Backbone:** DINOv2 ViT-S/14 (ok. 22 mln parametrów, wymiar 384), wagi z `torch.hub` (`facebookresearch/dinov2`,
  Apache 2.0, zgodne z AGPL). Do sprawdzenia wariant z rejestrami (`dinov2_vits14_reg`): czystsze mapy cech.
- **Wejście:** wymiar musi być wielokrotnością 14. Start: **448×448** (siatka 32×32 tokenów); porównać z 336
  (24×24, szybciej). Interpolacja embeddingów pozycyjnych z 518 (37×37) na stały rozmiar raz przy budowie modelu,
  żeby eksport do ONNX miał stały kształt.
- **Wyjście backbone:** tokeny łatek ostatniego bloku → mapa cech (N, 384, 32, 32); token CLS pominięty
  (ewentualnie dodany do każdej łatki).
- **Głowa (wersja 1, jak ViTPose „simple”):** 2× (deconv 4×4 stride 2 → BN → ReLU), kanały 256 → conv 1×1 → 7 heatmap
  **128×128** dla wejścia 448 (krok 3.5 px, jak 64×64 dla 256 w HRNet). Alternatywa: 1 deconv → 64×64, jeśli 128
  nie pomoże.
- **Głowa (wersja 2, gdy punkty szerokości będą za mało dokładne):** cechy 4 bloków (np. 3, 6, 9, 12) łączone jak
  w DPT (reassemble + fuzja od najgrubszej skali).
- **Kodowanie / dekodowanie:** to samo co HRNet: UDP heatmap (sigma do dobrania, start 2 na siatce 128 ≈ 3 przy 64),
  flip test z zamianą par szerokości, `hrnet/topdown.py` (DARK, rozdzielanie par osi, dekodowanie strukturalne
  „Skeleton prior”) działa dla dowolnego rozmiaru heatmap.

## Implementacja (wykorzystać MMPose do treningu, bez MMPose w aplikacji)

1. `keypoints_detector/dinov2/backbone.py`: klasa `DINOv2` zarejestrowana w `mmpose.registry.MODELS`
   (ładuje model z hub, interpoluje pos. embeddingi, zwraca krotkę z mapą cech; opcja `frozen_stages` /
   `out_indices`). Wagi pobierane raz i trzymane lokalnie (Docker / brak internetu).
2. Config `hrnet/configs/td-hm_dinov2-s14_tardigrade-448x448.py` na bazie `_base_tardigrade_256.py`
   (lub nowej bazy z parametrem `input_size`): `custom_imports`, backbone `DINOv2`, `HeatmapHead`
   z `in_channels=384`, `deconv_out_channels=(256, 256)`, codec 448 → 128. Reszta (pipeline augmentacji z obrotem
   do 180°, CocoMetric, `save_best="coco/AP"`) bez zmian, więc działają `hrnet/train.py --web --synthetic N`,
   `hrnet/test.py`, `compare_models.py`.
3. Optymalizacja (AdamW, AMP, batch dobrany do 6 GB, np. 16–32):
   - **Etap A:** zamrożony backbone, trenowana tylko głowa (lr 1e-3, ok. 50 epok) — szybki test, ile są warte same
     cechy.
   - **Etap B:** odmrożony cały model z layer-wise lr decay (0.75; backbone ok. 5e-5, głowa 5e-4), drop path 0.1,
     weight decay 0.05, warm-up + cosine, ok. 150–210 epok. Gdyby pamięć nie starczała: odmrozić tylko ostatnie
     4–6 bloków albo gradient checkpointing.
   - Wybór najlepszej epoki po AP punktów na dataset_270 val.
4. Eksport: `hrnet/export_onnx.py` już eksportuje `head(extract_feat(crops))` z metadanymi `input_size` i `padding`,
   więc powinien zadziałać bez zmian (sprawdzić opset 17 dla attention i stały rozmiar wejścia). Porównać wynik ONNX
   z PyTorch na kilku wycinkach (maks. różnica heatmap).
5. Aplikacja: `TopDownKeypointDetector` czyta rozmiar wejścia z metadanych ONNX / configu, więc wystarczy wskazać
   inną ścieżkę wag. Dodać wariant „YOLO26 + DINOv2” w `gui/main_window.py` / `estimate_biomass.py`, ścieżkę
   w `config.py`, model w `setup.py` i obrazie Dockera; checkbox „Skeleton prior” także dla tego wariantu.
   Instrukcja: strona „models.md”.
6. Testy: backbone daje mapę (N, 384, 32, 32) dla wejścia 448; model daje (N, 7, 128, 128); eksport ONNX = PyTorch;
   GUI pokazuje nowy wariant.

## Ocena (to samo dla HRNet i DINOv2, te same ramki YOLO)

- dataset_270 val i test: AP punktów (ramki z YOLO i ramki prawdziwe — `hrnet/test.py --boxes gt` oddziela jakość
  punktów od detekcji), błąd długości, szerokości i biomasy, odsetek odwróconych osi (głowa ↔ ogon).
- Zdjęcia testowe z internetu (`annotate_heter` + `annotate_eutar`, podział test): te same metryki — tu ma być
  przewaga.
- Czas na CPU (ONNX) w `benchmark.py`, porównanie z HRNet-w32 (oczekiwanie: podobny rząd; 448 może być wolniejsze —
  wtedy 336).
- Wyniki do tabeli w `docs/training.md`.

## Ryzyka i co wtedy

| ryzyko | objaw | reakcja |
|---|---|---|
| za gruba siatka tokenów | słabe punkty szerokości 6–7 | wejście 448 → 518, głowa DPT, dekodowanie DARK / soft-argmax |
| przeuczenie przy ~450 osobnikach | val AP spada w etapie B | dłużej etap A, mniejsze lr backbone, odmrażać mniej bloków, więcej syntetyków |
| pamięć 6 GB | OOM w etapie B | mniejszy batch, AMP, gradient checkpointing, częściowe odmrożenie |
| wolne na CPU | wyraźnie wolniej niż HRNet | wejście 336, ewentualnie kwantyzacja ONNX |
| brak zysku na web | wyniki jak HRNet | zostać przy HRNet; cechy DINOv2 można jeszcze użyć w pomyśle 3 lub 4 |

## Powiązania

- Pomysł 3 (półautomatyczna adnotacja: rysujesz ramkę, punkty dopasowują się same) to ten sam przypadek top-down —
  działa już z HRNet, z lepszym modelem będzie lepiej.
- Pomysł 4 (rozpoznawanie gatunków): ten sam backbone DINOv2 jako ekstraktor cech wycinków osobników.

## Jak uruchomić (po treningu YOLO + HRNet)

```bash
cd src
# etap A: zamrożony backbone, ok. 50 epok
python keypoints_detector/hrnet/train.py -c td-hm_dinov2-s14-frozen_tardigrade-448x448 --web --synthetic 300
# etap B: cały model, start od etapu A
python keypoints_detector/hrnet/train.py -c td-hm_dinov2-s14_tardigrade-448x448 --web --synthetic 300 \
    --load_from keypoints_detector/hrnet/work_dirs/td-hm_dinov2-s14-frozen_tardigrade-448x448_web_synthetic/hrnet_best.pth
# ocena na tych samych zbiorach co HRNet (ramki z nowego YOLO)
python -m keypoints_detector.evaluate_sets --sets val -m dinov2=<yolo best.pt>,<work_dir>/hrnet_best.pth
```

Wagi DINOv2 pobierają się przy pierwszym treningu do `~/.cache/torch/hub/checkpoints` (już pobrane: ViT-S/14 i
ViT-S/14-reg4). Rejestry włącza `model.backbone.registers=4` w configu.

## Kroki do odhaczenia

- [ ] Trening referencyjny YOLO + HRNet na nowych danych (przed tym planem)
- [x] Backbone `DINOv2` w rejestrze MMPose + testy (`keypoints_detector/dinov2/backbone.py`, `tests/test_dinov2.py`;
      oficjalne wagi ViT-S/14 i ViT-S/14-reg4 wczytują się bez brakujących kluczy; porównanie wyjścia z oficjalnym kodem
      DINOv2 jeszcze do zrobienia)
- [x] Configi 448×448: `hrnet/configs/td-hm_dinov2-s14-frozen_tardigrade-448x448.py` (etap A),
      `td-hm_dinov2-s14_tardigrade-448x448.py` (etap B, LLRD 0.75), wspólna baza `_base_dinov2_s14_448.py`;
      `hrnet/train.py --load_from` (etap B od głowy z etapu A)
- [ ] Etap A (zamrożony backbone) na GPU: sprawdzić batch 16 na 6 GB, wyniki na val
- [ ] Etap B (fine-tuning z LLRD), wyniki na val
- [ ] Ewentualnie głowa DPT / inne wejście
- [ ] Ocena na test dataset_270 i test web, czas CPU, tabela w `docs/training.md`
- [ ] Eksport ONNX i porównanie z PyTorch
- [ ] Wariant w aplikacji, instalator, Docker, instrukcja, testy GUI
