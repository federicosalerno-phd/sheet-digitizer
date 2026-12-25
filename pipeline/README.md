# The scripts in order

Every script starts with a description of what it does, what it reads and what it writes. The commands run from the project root, and the lists below leave out the beginning and the name of the sheet, which are always the same: `01_base.py PHOTOS work` stands for `python -I pipeline/01_base.py PHOTOS work --sheet NAME`.

`tavola.py` reads that option, or the environment variable `SHEET`, and moves to `sheets/NAME`: every relative path starts there. `scripts/` in the lists is the folder of the programs that describe one sheet only.

`PHOTOS` is the folder with the photographs and `work` the folder of the intermediate results. A photograph is named by the time it was taken, for example 213456; `N`, `N1`, `N2` and `REF` stand for such names. Options in Italian are written as the scripts expect them.

`tavola`, `comune`, `calibra`, `geometria`, `fusione`, `ricalco` and `forme` are modules imported by the other scripts. The same holds for `70_elementi`, the drawing library, and `70b_fusione`, which joins shapes and keeps their lines and arcs.

`project.json` holds the values of a sheet, and `comune` reads it. No script contains a value of one sheet: where two sheets need a different behaviour, a key decides. Keys ending in `_mm` are millimetres and keys ending in `_px` are pixels. Positions under `sheet`, `border`, `scale_bar` and `bottom_text` are measured from the top left corner of the frame, and so is `building_in_mosaic_mm`. Positions under `drawing`, `classes` and `checks`, together with `thick_line_edges_mm`, are measured from the top left corner of the border drawn on the sheet.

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
05_globale.py PHOTOS work ripassa
05e_globale_lente.py work vincolata
05f_riaggancio.py verifica work               for a photograph in the wrong place: riaggancia work N REF
05e_globale_lente.py work vincolata           then once more with pura instead of vincolata
10_scala.py PHOTOS work N1,N2,...
11_registro.py PHOTOS work 1.005 .0015
07_squadratura.py PHOTOS work
06_mosaico.py PHOTOS work
```

On the elevation, where one side of the frame lies outside the base photograph and the close-ups of the text have few features, four commands are added:

```
04c_catena.py PHOTOS work                     after 04b, for the photographs it left out; then 04b again with rifinisci
01c_cornice.py PHOTOS work OUT.jpg scrivi     after 05e; then 05e again
05_globale.py PHOTOS work ripassa 4 1.3       wider search in the second pass
13_verifica_striscia.py PHOTOS work aggancia  after 11, before 05e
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

On the elevation the border is followed in every wide photograph, and the second pass uses it:

```
07b_squadratura_foto.py PHOTOS work           before the second pass of 22, which then takes rette_foto=work/squadratura_foto.json
25b_rettangolo.py work work/rilievo.npz work/cameras_corrette.json work/rettangolo.json
```

## Merging

```
30_campiona.py PHOTOS work
31_luce.py work
31b_allinea.py work
30_campiona.py PHOTOS work fine
31_luce.py work
31b_allinea.py work tieni
31c_consenso.py work                          with mosaic.drop_shifted_views: views still shifted from the others
32_fondi.py work out
38_macchie.py work out                        stains of the paper, if any
```

`33_zona.py` renders any area at a higher resolution, up to 20 px/mm. `48_colore20` and `71_vista` use the same merge.

## Construction lines

There are two ways. The section has thousands of lines, and they are extracted: a first pass at 10 px/mm, then a second one at 20 px/mm in the dense areas. Between the two, the first result is copied by hand from `vector/model` to `work/prima_3a`, where `48_seppia` looks for it.

```
40_assi.py stima                              then again with applica
41_tratti.py
42_hv.py
43_oblique.py
44_giunzioni.py
48_colore20.py
48_seppia.py stima                            then again with mappa
49_dense.py tutto
scripts/50_serie.py
43_oblique.py nuovo
44_giunzioni.py
51_ombre.py
scripts/55_archi.py
scripts/56_estremi.py
```

The elevation has few lines, faded and symmetric. They are listed in `project.json` under `construction`, read one by one and fitted to a model with levels, mirrored axes and constant steps:

```
40_assi.py stima                              then again with applica
41_tratti.py
47_squadratura.py                             the border, as two exact rectangles
53_costruzione.py
54_modello_costruzione.py
```

## Elements

```
80_classi.py                                  section
scripts/81_scheletro.py                       section: the cut walls
scripts/84_ambienti.py                        section: the rooms
79_classi_nuove.py                            elevation: the colours that the section does not have
78_tavolozza.py
77_zona.py NAME                               once per zone; it calls 71_vista and 73_zona_pilota
77b_prototipi.py                              after the trial zones
74_motivo.py CATALOGUE.json OUTPUT.jpg        mean motif of a repeated ornament
85_penne.py NAME                              measured width of the strokes
60_testi.py                                   lettering, from its transcription to outlines
```

## Union and export

```
sh pipeline/82_giro.sh --sheet NAME --versioni     the full command; runs 82b (greys), 82c (colours) and 82 (union), and first 82a (ground) for a section
90_esporta.py
```

## What is missing

Two inputs are not included, so the sequence has two gaps: the transcription of the lettering, which `60_testi` turns into outlines, and the vertices of the cut walls read by hand, which `scripts/81_scheletro` imports. The scripts that measure and place the lettering are left out with the first. The scripts that only produced check sheets are left out as well.
