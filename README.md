# Sheet digitizer

A method, with its scripts, for redrawing a hand drawing kept behind glass as a vector drawing, from phone photographs.

**Example:** longitudinal section of the Teatro Sociale in Valenza (province of Alessandria, Piedmont, Italy), drawn and coloured by hand at 1:50 in 1989-90.

The animation, the figures and the numbers below are those of this sheet.

![The method on the example sheet, from the photographs to the vector drawing](docs/method.avif)

## Method

The photographs are merged into one measured image of the sheet.

On that image the drawing is made again, element by element.

### Pipeline

Four products, with the three phases between them and their scripts.

![The pipeline: four products, three phases and their scripts](docs/pipeline.png)

The three crops show the same 110 mm square of the sheet.

### Steps

The six steps, with the data of the example sheet.

![The six steps on the example sheet, panels a to f](docs/steps.png)

| | Step | What it does | On the example |
|---|---|---|---|
| a | Registration | Places every photograph on the plane of the frame | 50 photographs, median residual 0.29 mm |
| b | Paper relief | Estimates the height of the wavy paper together with the camera poses | Residual from 0.27 to 0.10 mm |
| c | Merging | Per-pixel median of the views, detail from the views without a reflection | Mosaic at 10 px/mm, 10970 × 9350 px |
| d | Construction lines | Measures straight lines, arcs and regular series on the mosaic | 3686 lines and arcs |
| e | Elements | Draws every part as a closed shape, a repeated ornament once | 1290 shapes, 137 prototypes placed 1123 times |
| f | Union and export | Joins the zones and writes the files at true size | 16 zones, 1100 × 938 mm |

### Result

The original sheet, merged from the 50 photographs.

![The original sheet as merged from the photographs, without the line of text below its border](docs/original.jpg)

The same sheet redrawn as vectors, 1100 × 938 mm at true size, 1290 shapes.

![The finished example sheet, without the line of text below its border](docs/result.jpg)

The two images have the same crop and the same size.

Overlay of the two images: the moving edge uncovers the original.

![The redrawn sheet laid over the original, with a moving edge that uncovers the original](docs/compare.avif)

The preview shows the colours slightly more saturated than the faded original.

## Using it on another drawing

- From the photographs to the mosaic: automatic, from the values in `pipeline/project.json`.
- Drawing by elements: written for each sheet, in `vector/zones`.
- Not tried on a second drawing yet.

## Contents

```
pipeline/                    the scripts, numbered by phase; pipeline/README.md lists the commands
pipeline/project.json        the values of the example sheet
vector/zones/pilota_b.py     an example zone: three bays of the theatre boxes
out/zone/pilota_b.svg        the same zone, as written by the scripts
docs/                        the animation, the figures and a preview of the example sheet
```

Names and messages in the code are in Italian, comments in English.

## Running the scripts

Python 3.11, the packages in `requirements.txt`, Google Chrome for the PDF.

Font and browser paths are those of Windows.

Every command runs from the project root.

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

- The photographs, the full-size mosaic and the complete vector files are private, so the scripts cannot run from this repository alone.
- The fonts of the lettering come with Windows and Office and cannot be redistributed. In the vector files the text is stored as outlines.

## Limits

- Absolute scale of the example: ±0.15%, from the frame and the scale bar on the sheet. The sheet itself was not measured.
- After the values moved to `project.json`, only the union and the export were run again. They gave the same drawing.
- The DXF file was read back by script and has not been opened in a CAD program.

## Credits

The original drawing is a sheet of the degree thesis of Laura Barbin and Vincenzo Salerno, Politecnico di Torino, Faculty of Architecture, academic year 1989-90.

It belongs to its authors.

© 2026 Federico Salerno. All rights reserved. See `LICENSE`.
