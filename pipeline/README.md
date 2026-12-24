# The scripts in order

Every script starts with a description of what it does, what it reads and what it writes. The commands run from the project root, and the lists below leave out the beginning, which is always the same: `01_base.py PHOTOS work` stands for `python -I pipeline/01_base.py PHOTOS work`.

`PHOTOS` is the folder with the photographs and `work` the folder of the intermediate results. A photograph is named by the time it was taken, for example 213456; `N`, `N1`, `N2` and `REF` stand for such names. Options in Italian are written as the scripts expect them.

`comune`, `calibra`, `geometria`, `fusione`, `ricalco` and `forme` are modules imported by the other scripts. The same holds for `70_elementi`, the drawing library, and `70b_fusione`, which joins shapes and keeps their lines and arcs.

`project.json` holds the values of this sheet, and `comune` reads it. Keys ending in `_mm` are millimetres and keys ending in `_px` are pixels. Positions under `sheet`, `border`, `scale_bar` and `bottom_text` are measured from the top left corner of the frame, and so is `building_in_mosaic_mm`. Positions under `drawing`, `classes` and `checks`, together with `thick_line_edges_mm`, are measured from the top left corner of the border drawn on the sheet.

## Registration

```
01_base.py PHOTOS work
02_feature.py PHOTOS work
02b_feature_grosse.py PHOTOS work
03_coppie.py work
04_crescita.py PHOTOS work .014
04b_striscia.py PHOTOS work
05_globale.py PHOTOS work .015
05c_lente_rette.py PHOTOS work
05d_lente_striscia.py PHOTOS work
05e_globale_lente.py work vincolata
05_globale.py PHOTOS work .015 ripassa
05e_globale_lente.py work vincolata
05f_riaggancio.py verifica work               for a photograph in the wrong place: riaggancia work N REF
05e_globale_lente.py work vincolata           then once more with pura instead of vincolata
10_scala.py PHOTOS work N1,N2,...
11_registro.py PHOTOS work 1.005 .0015
07_squadratura.py PHOTOS work
06_mosaico.py PHOTOS work
```

## Poses and relief

`21` and `22` are repeated: the second pass starts from the relief and the cameras of the first.

```
20_pose.py work
21_denso.py PHOTOS work work/dense0.npz
22_rilievo.py work work/dense0.npz work/rilievo0.npz work/cameras0.json
21_denso.py PHOTOS work work/dense1.npz work/rilievo0.npz work/cameras0.json
22_rilievo.py work work/dense1.npz work/rilievo.npz work/cameras_corrette.json partenza=work/cameras0.json,work/rilievo0.npz max=130000 passo=12 giri=5 poche=60 soglia=2.5 rette=1 pendenza=1 lente=1
```

## Merging

```
30_campiona.py PHOTOS work
31_luce.py work
31b_allinea.py work
30_campiona.py PHOTOS work fine
31_luce.py work
31b_allinea.py work tieni
32_fondi.py work out
```

`33_zona.py` renders any area at a higher resolution, up to 20 px/mm. `48_colore20` and `71_vista` use the same merge.

## Construction lines

A first pass at 10 px/mm, then a second one at 20 px/mm in the dense areas. Between the two, the first result is copied by hand from `vector/model` to `work/prima_3a`, where `48_seppia` looks for it.

```
40_assi.py stima                              then again with applica
41_tratti.py
42_hv.py
43_oblique.py
44_giunzioni.py
48_colore20.py
48_seppia.py stima                            then again with mappa
49_dense.py tutto
50_serie.py
43_oblique.py nuovo
44_giunzioni.py
51_ombre.py
55_archi.py
56_estremi.py
```

## Elements

```
80_classi.py .
81_scheletro.py .
84_ambienti.py .
78_tavolozza.py
77_zona.py NAME                               once per zone; it calls 71_vista and 73_zona_pilota
77b_prototipi.py                              after the trial zones
74_motivo.py CATALOGUE.json OUTPUT.jpg        mean motif of a repeated ornament
85_penne.py NAME                              measured width of the strokes
60_testi.py                                   lettering, from its transcription to outlines
```

## Union and export

```
sh pipeline/82_giro.sh --versioni             the full command; runs 82a (ground), 82b (greys), 82c (colours) and 82 (union)
90_esporta.py
```

## What is missing

Two inputs are not included, so the sequence has two gaps: the transcription of the lettering, which `60_testi` turns into outlines, and the vertices of the cut walls read by hand, which `81_scheletro` imports. The scripts that only produced check sheets are left out as well.
