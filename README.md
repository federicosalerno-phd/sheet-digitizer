# Sheet digitizer

A method, with its scripts, for redrawing a hand drawing kept behind glass as a vector drawing, starting from phone photographs.
The photographs give one measured image of the sheet, and on that image the drawing is made again element by element.

**Example:** the longitudinal section of the Teatro Sociale in Valenza (province of Alessandria, Piedmont, Italy), drawn and coloured by hand at 1:50 in 1989-90. The animation, the figures and the numbers on this page are those of this sheet.

![The method on the example sheet, from the photographs to the vector drawing](docs/method.avif)

## Method

![The pipeline: four products, three phases and their scripts](docs/pipeline.png)

![The six steps on the example sheet, panels a to f](docs/steps.png)

- **a. Registration.** The outer edge of the frame sets the plane and the scale, and matching points place all the photographs in the same coordinates (50 photographs, median residual 0.29 mm).
- **b. Paper relief.** The height of the wavy paper and the camera poses are estimated together (on pairs kept out of the estimate, the median disagreement falls from 0.27 to 0.10 mm).
- **c. Merging.** Light and colour come from the median of all the views, detail from the sharpest views without a reflection at that point (10 px/mm, 10970 × 9350 px).
- **d. Construction lines.** Straight lines, arcs and regular series are measured on the mosaic. They guide the shapes and do not appear in the final drawing.
- **e. Elements.** Every part is a closed shape, and a repeated ornament is averaged over its copies and drawn once (1290 single shapes, 137 prototypes placed 1123 times).
- **f. Union and export.** The zones are joined and written at true size as SVG, PDF, DXF and PNG at 300 dpi (16 zones, 1100 × 938 mm).

![The finished example sheet, without the line of text below its border](docs/result.jpg)

The colours of the sheet have faded. The preview shows them slightly more saturated than they are today.

## Using it on another drawing

- **From the photographs to the mosaic** the steps are automatic, once the values of the sheet are in `pipeline/project.json`: photographs, frame, paper area, scale bar. If a key is missing, the scripts stop and name it.
- **The drawing by elements** is written by hand for each sheet: the zones in `vector/zones`, the regular series, the arcs, the cut walls and the lettering.
- **Not tried on a second drawing yet.** After the values were moved to the project file, only the union and the export were run again, and they gave the same drawing.

## Contents

```
pipeline/                    the scripts, numbered by phase; pipeline/README.md lists the commands in order
pipeline/project.json        the values of the example sheet
vector/zones/pilota_b.py     an example zone: three bays of the theatre boxes
out/zone/pilota_b.svg        the same zone, as written by the scripts
docs/                        the animation, the figures and a preview of the example sheet
```

Names and messages in the code are in Italian, comments are in English.

## Running the scripts

Python 3.11, the packages in `requirements.txt` and Google Chrome, which renders the PDF. Font and browser paths are those of Windows. Everything runs from the project root; this is the first command of each phase.

```
pip install -r requirements.txt
```

| Scripts | Phase | First command |
|---|---|---|
| 01-11 | Registration | `python -I pipeline/01_base.py data/raw work` |
| 20-22 | Poses and relief | `python -I pipeline/20_pose.py work` |
| 30-33 | Merging | `python -I pipeline/30_campiona.py data/raw work` |
| 40-56 | Construction lines | `python -I pipeline/40_assi.py stima` |
| 60-85 | Elements | `python -I pipeline/80_classi.py .` |
| 82 | Union | `sh pipeline/82_giro.sh --versioni` |
| 90 | Export | `python -I pipeline/90_esporta.py` |

## What is not included

- The photographs, the merged mosaic and the complete vector files are private, so the scripts cannot be run from this repository alone.
- The lettering uses fonts that come with Windows and Office and cannot be redistributed. In the vector files the text is stored as outlines.

## Limits

- The absolute scale of the example is known to ±0.15%. It comes from the frame and from the scale bar on the sheet, and the sheet itself was not measured.
- The DXF file has been checked by reading it back, but it has not been opened in a CAD program.

## Credits

The original drawing is a sheet of the degree thesis of Laura Barbin and Vincenzo Salerno, Politecnico di Torino, Faculty of Architecture, academic year 1989-90. It belongs to its authors.

© 2026 Federico Salerno. All rights reserved. See `LICENSE`.
