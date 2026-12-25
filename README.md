# Sheet digitizer

A method, with its scripts, for redrawing a hand drawing kept behind glass as a vector drawing, from phone photographs.

**Examples:** two sheets of the same project for the Teatro Sociale in Valenza (province of Alessandria, Piedmont, Italy), drawn and coloured by hand at 1:50 in 1989-90.

![The method on the section, from the photographs to the vector drawing](docs/method.avif)

The animation was made on the longitudinal section, one of the two examples.

## Pipeline

The photographs are merged into one measured image of the sheet. On that image the drawing is made again, element by element.

Four products, with the three phases between them and their scripts.

![The pipeline: four products, three phases and their scripts](docs/pipeline.png)

The crops come from the section. The last three show the same 110 mm square of the sheet.

### Steps

The six steps, shown on the section. The table gives the numbers of both examples.

![The six steps on the section, panels a to f](docs/steps.png)

| | Step | What it does | Section | Elevation |
|---|---|---|---|---|
| a | Registration | Places every photograph on the plane of the frame | 50 photographs, median residual 0.29 mm | 66 photographs, median residual 0.39 mm |
| b | Paper relief | Estimates the height of the wavy paper together with the camera poses | Residual from 0.27 to 0.10 mm | Residual from 0.58 to 0.13 mm |
| c | Merging | Per-pixel median of the views, detail from the views without a reflection | Mosaic at 10 px/mm, 10970 × 9350 px | Mosaic at 10 px/mm, 10970 × 9350 px |
| d | Construction lines | Measures straight lines, arcs and regular series on the mosaic | 3686 lines and arcs | 109 lines and arcs |
| e | Elements | Draws every part as a closed shape, a repeated ornament once | 1290 shapes, 137 prototypes placed 1123 times | 438 shapes, 156 prototypes placed 2520 times |
| f | Union and export | Joins the zones and writes the files at true size | 16 zones, 1100 × 938 mm | 8 zones, 1100 × 938 mm |

On step d the two sheets differ. The section has thousands of lines, extracted from the mosaic. The lines of the elevation are few, faded and symmetric: they are listed in `project.json`, read on the mosaic and fitted to a symmetric model.

## Examples

<table>
<tr>
<th width="50%">Longitudinal section</th>
<th width="50%">Elevation on Corso Garibaldi</th>
</tr>
<tr>
<td valign="top"><code>sheets/teatro-sociale-sezione</code><br>50 photographs<br>1290 shapes<br>137 prototypes, placed 1123 times<br>1100 × 938 mm at true size</td>
<td valign="top"><code>sheets/teatro-sociale-prospetto</code><br>66 of 67 photographs<br>438 shapes<br>156 prototypes, placed 2520 times<br>1100 × 938 mm at true size</td>
</tr>
<tr><td colspan="2">The original sheet, merged from the photographs</td></tr>
<tr>
<td width="50%" valign="top"><img src="sheets/teatro-sociale-sezione/docs/original.jpg" width="400" alt="The original section as merged from the photographs, without the line of text below its border"></td>
<td width="50%" valign="top"><img src="sheets/teatro-sociale-prospetto/docs/original.jpg" width="400" alt="The original elevation as merged from the photographs, without the line of text below its border"></td>
</tr>
<tr><td colspan="2">The same sheet redrawn as vectors</td></tr>
<tr>
<td width="50%" valign="top"><img src="sheets/teatro-sociale-sezione/docs/result.jpg" width="400" alt="The finished section, without the line of text below its border"></td>
<td width="50%" valign="top"><img src="sheets/teatro-sociale-prospetto/docs/result.jpg" width="400" alt="The finished elevation, without the line of text below its border"></td>
</tr>
<tr><td colspan="2">Overlay: the original first, then a moving edge uncovers the redrawn sheet from left to right, and goes back</td></tr>
<tr>
<td width="50%" valign="top"><img src="sheets/teatro-sociale-sezione/docs/compare.avif" width="400" alt="The original section, uncovered from left to right by the redrawn sheet and back"></td>
<td width="50%" valign="top"><img src="sheets/teatro-sociale-prospetto/docs/compare.avif" width="400" alt="The original elevation, uncovered from left to right by the redrawn sheet and back"></td>
</tr>
</table>

The images of a sheet have the same crop and the same size. On the section the preview shows the colours slightly more saturated than the faded original.

Pens, paper and common colours of the elevation are those of the section. Only the colours that the section does not have were measured on the elevation.

## Using it on another drawing

One set of scripts, one folder per sheet. `--sheet NAME` picks the folder.

1. Make `sheets/NAME`, with the photographs in `data/raw`.
2. Copy the `project.json` of the closer example and replace its values: size of the frame, corners in the base photograph, areas to check, colours.
3. Run the scripts in the order of `pipeline/README.md`, up to the mosaic.
4. List the construction lines in `project.json`, or extract them, as on the section.
5. Write the drawing by elements, one file per zone, in `vector/zones`.
6. Run the union and the export.

- From the photographs to the mosaic: scripts only, from the values in `project.json`. On the elevation one photograph was taken out by hand.
- Drawing by elements: written for each sheet.
- Where the two sheets need a different behaviour, a key of `project.json` decides. Examples: `frame.virtual_side`, for a side of the frame outside the base photograph, and `drawing.cut_section`, for the cut walls of a section.
- Programs that describe one sheet only are in its `scripts` folder. The elevation has none.

## Contents

```
docs/                        the figures of the method
pipeline/                    the scripts, numbered by phase; pipeline/README.md lists the commands
sheets/NAME/project.json     the values of the sheet
sheets/NAME/scripts/         programs for that sheet only
sheets/NAME/vector/zones/    one example zone of the drawing
sheets/NAME/out/zone/        the same zone, as written by the scripts
sheets/NAME/docs/            the sheet: original, redrawn and overlay
```

The example zones are three bays of the theatre boxes (section, `pilota_b`) and the ground floor (elevation, `z05`).

Names and messages in the code are in Italian, comments in English.

## Running the scripts

Python 3.11, the packages in `requirements.txt`, Google Chrome for the PDF.

Font and browser paths are those of Windows.

Every command takes the sheet as `--sheet NAME`, or from the environment variable `SHEET`. Paths such as `data/raw` and `work` are inside the folder of the sheet.

| Scripts | Phase | First command |
|---|---|---|
| 01-13 | Registration | `python -I pipeline/01_base.py data/raw work --sheet NAME` |
| 20-25b | Poses and relief | `python -I pipeline/20_pose.py work --sheet NAME` |
| 30-38 | Merging | `python -I pipeline/30_campiona.py data/raw work --sheet NAME` |
| 40-56 | Construction lines | `python -I pipeline/40_assi.py stima --sheet NAME` |
| 60-85 | Elements | `python -I pipeline/78_tavolozza.py --sheet NAME` |
| 82 | Union | `sh pipeline/82_giro.sh --sheet NAME --versioni` |
| 90 | Export | `python -I pipeline/90_esporta.py --sheet NAME` |

## What is not included

- The photographs, the full-size mosaics and the complete vector files are private, so the scripts cannot run from this repository alone.
- The fonts of the lettering come with Windows and Office and cannot be redistributed. In the vector files the text is stored as outlines.

## Limits

- Absolute scale of the section: ±0.15%, from the frame and the scale bar on the sheet. The sheet itself was not measured.
- The elevation has no scale bar: its scale is taken from the section.
- On the elevation the right side of the border has faded in its lower part, and its position there is extended from the upper part.
- The method was tried on two sheets of the same project, by the same hand and in similar frames.
- After the scripts were joined in one folder, the union and the export were run again for both sheets and gave the same SVG files. The zones, run again, gave the same files as the earlier scripts. The steps from the photographs to the mosaic were not run again.
- The DXF files were read back by script and have not been opened in a CAD program.

## Credits

The original drawings are sheets of the degree thesis of Laura Barbin and Vincenzo Salerno, Politecnico di Torino, Faculty of Architecture, academic year 1989-90.

They belong to their authors.

© 2026 Federico Salerno. All rights reserved. See `LICENSE`.
